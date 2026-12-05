"""Adversarial robustness: statistically-checked claims on paired seeds.

Each test runs strategies on the *same* seeds (common random numbers) and
checks the claim with a paired sign test rather than a single lucky run.
"""

import pytest

from helpers import make_obs, tp
from mmagent.agent.signals import SignalEngine
from mmagent.core.types import Side
from mmagent.eval.metrics import sign_test_p
from mmagent.eval.runner import run_grid
from mmagent.eval.tournament import run_tournament

SEEDS = list(range(6))
STEPS = 1500


def _pnl(rows, strat):
    return [r["pnl"] for r in sorted((r for r in rows if r["strategy"] == strat), key=lambda r: r["seed"])]


def _paired_wins(a, b):
    wins = sum(x > y for x, y in zip(a, b))
    return wins, sign_test_p(wins, len(a))


@pytest.mark.slow
@pytest.mark.parametrize("scenario", ["toxic", "stress", "volatile"])
def test_beats_naive_quoting_under_toxic_flow(scenario):
    rows = run_grid([scenario], ["adaptive", "fixed_spread", "avellaneda_stoikov"], SEEDS, STEPS, workers=2)
    ours = _pnl(rows, "adaptive")
    for base in ("fixed_spread", "avellaneda_stoikov"):
        wins, p = _paired_wins(ours, _pnl(rows, base))
        assert wins == len(SEEDS) and p < 0.05, (scenario, base, wins, p)


@pytest.mark.slow
def test_lower_adverse_selection_than_naive_quoter():
    rows = run_grid(["toxic"], ["adaptive", "fixed_spread"], SEEDS, STEPS, workers=2)
    adv = {s: [r["adverse_selection"] for r in rows if r["strategy"] == s] for s in ("adaptive", "fixed_spread")}
    assert sum(adv["adaptive"]) / len(SEEDS) < sum(adv["fixed_spread"]) / len(SEEDS)


@pytest.mark.slow
def test_bounded_losses_in_crash_versus_baselines():
    rows = run_grid(["flash_crash"], ["adaptive", "fixed_spread", "penny_jumper"], SEEDS, STEPS, workers=2)
    ours = _pnl(rows, "adaptive")
    for base in ("fixed_spread", "penny_jumper"):
        wins, p = _paired_wins(ours, _pnl(rows, base))
        assert wins >= 5 and p < 0.25, (base, wins)
    dd = [r["max_drawdown"] for r in rows if r["strategy"] == "adaptive"]
    dd_fixed = [r["max_drawdown"] for r in rows if r["strategy"] == "fixed_spread"]
    assert max(dd) < max(dd_fixed)


@pytest.mark.slow
def test_generalises_to_unseen_random_markets():
    scen = [f"random:{s}" for s in (9001, 9002, 9003, 9004)]  # never used during development
    rows = run_grid(scen, ["adaptive", "fixed_spread"], [0, 1, 2], STEPS, workers=2)
    ours = sum(r["pnl"] for r in rows if r["strategy"] == "adaptive")
    naive = sum(r["pnl"] for r in rows if r["strategy"] == "fixed_spread")
    assert ours > naive
    assert all(r["max_abs_inventory"] <= 100 for r in rows)


@pytest.mark.slow
def test_tournament_rank():
    tour = run_tournament(["regime_mix"], [0, 1, 2], STEPS, workers=2)
    board = {b["strategy"]: b for b in tour["leaderboard"]}
    assert board["adaptive"]["avg_rank"] <= 2.0
    assert board["adaptive"]["pnl"]["mean"] > board["fixed_spread"]["pnl"]["mean"]


def test_spoofed_depth_is_discounted():
    """Layering: big size appears behind the touch and vanishes without trading."""
    honest, spoofed = SignalEngine(), SignalEngine()
    for t in range(60):
        honest.update(make_obs(t=t, bids=((99, 10), (98, 10)), asks=((101, 10), (102, 10))))
        if t % 2 == 0:  # spoof on
            obs = make_obs(t=t, bids=((99, 300), (98, 300), (97, 300)), asks=((101, 10), (102, 10)))
        else:  # spoof pulled, nothing traded
            obs = make_obs(t=t, bids=((99, 10), (98, 10)), asks=((101, 10), (102, 10)), trades=[])
        s = spoofed.update(obs)
    raw = (300 - 10) / 310
    assert spoofed.state.flicker > 0.3
    # imbalance during the spoof phase is heavily discounted
    s_on = spoofed.update(make_obs(t=61, bids=((99, 300), (98, 300)), asks=((101, 10),)))
    assert s_on.book_imbalance < 0.75 * raw


def test_flow_alpha_responds_to_one_way_sweeps():
    eng = SignalEngine()
    for t in range(40):
        s = eng.update(make_obs(t=t, trades=[tp(t, 99, 8, Side.SELL)]))
    assert s.flow_imbalance < -0.9 and s.vpin > 0.9
