"""Evaluation harness: accounting identity, statistics, adapter, CLI smoke."""

import io
import json

import numpy as np
import pytest

from mmagent.adapters.jsonl import parse_observation, serve
from mmagent.agent.baselines import make_strategy
from mmagent.cli import main
from mmagent.eval.metrics import compute_metrics, equity_curve, paired_comparison, pnl_decomposition, sign_test_p, summarize
from mmagent.eval.runner import aggregate, run_grid
from mmagent.eval.tournament import run_tournament
from mmagent.market.scenarios import get_scenario
from mmagent.market.simulator import MarketSimulator


@pytest.mark.parametrize("scenario,strategy", [("toxic", "adaptive"), ("flash_crash", "fixed_spread"),
                                               ("random:7", "penny_jumper")])
def test_pnl_decomposition_is_an_exact_identity(scenario, strategy):
    res = MarketSimulator(get_scenario(scenario, steps=700), {"s": make_strategy(strategy)}, seed=4).run()
    edge, inv, fees = pnl_decomposition(res, "s")
    total = equity_curve(res, "s")[-1]
    assert edge + inv - fees == pytest.approx(total, rel=1e-9, abs=1e-6)
    m = compute_metrics(res, "s")
    assert m.pnl == pytest.approx(total)
    assert m.crossed_quote_steps == 0


def test_summary_statistics():
    s = summarize([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == 2.5 and s["ci95"][0] < 2.5 < s["ci95"][1]
    assert sign_test_p(10, 10) == pytest.approx(2 / 1024)
    c = paired_comparison([5, 6, 7, 8, 9], [1, 2, 3, 4, 5])
    assert c["mean_diff"] == 4 and c["significant_95"] and c["wins"] == 5


def test_grid_and_aggregate_and_tournament_smoke():
    rows = run_grid(["calm", "random:1"], ["adaptive", "fixed_spread"], [0, 1], 300, workers=1, check_every=50)
    agg = aggregate(rows)
    assert set(agg["table"]) == {"calm", "random:1"}
    assert "fixed_spread" in agg["comparisons"]["calm"]
    tour = run_tournament(["calm"], [0], 300, ("adaptive", "fixed_spread"), workers=1)
    assert {b["strategy"] for b in tour["leaderboard"]} == {"adaptive", "fixed_spread"}
    assert sorted(m["results"]["adaptive"]["rank"] for m in tour["matches"])[0] in (1, 2)


def test_jsonl_adapter_round_trip():
    msgs = [
        {"type": "start", "name": "me", "seed": 3, "steps": 100},
        *[{"type": "observation", "t": t, "bids": [[9998, 10]], "asks": [[10002, 10]],
           "trades": [{"t": t, "price": 10002, "qty": 1, "side": "BUY"}], "fills": [], "open_orders": [],
           "position": 0, "cash": 0} for t in range(1, 6)],
        {"type": "bogus"},
        "not json",
        {"type": "end"},
    ]
    inp = io.StringIO("\n".join(m if isinstance(m, str) else json.dumps(m) for m in msgs))
    out = io.StringIO()
    serve(inp, out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    kinds = [r["type"] for r in replies]
    assert kinds[0] == "ready" and kinds.count("actions") == 5 and kinds.count("error") == 2
    assert kinds[-1] == "diagnostics"
    acts = [a for r in replies if r["type"] == "actions" for a in r["actions"]]
    places = [a for a in acts if a["op"] == "place"]
    assert places and all(a["post_only"] for a in places)
    # post-only quotes never cross the external touch
    assert all(a["price"] < 10002 for a in places if a["side"] == "BUY")
    assert all(a["price"] > 9998 for a in places if a["side"] == "SELL")


def test_parse_observation_fields():
    obs = parse_observation({"t": 2, "bids": [[5, 1]], "asks": [], "position": -3,
                             "open_orders": [{"order_id": 9, "side": "SELL", "price": 7, "remaining": 2}]})
    assert obs.best_bid == 5 and obs.best_ask is None and obs.position == -3 and obs.open_orders[0].order_id == 9


def test_cli_simulate_and_run_quick(tmp_path, capsys):
    assert main(["simulate", "--scenario", "calm", "--steps", "200", "--strategy", "adaptive,fixed_spread",
                 "--csv", str(tmp_path / "t.csv")]) == 0
    assert (tmp_path / "t.csv").read_text().count("\n") == 201
    assert main(["run", "--quick", "--scenarios", "calm,toxic", "--seeds", "2", "--steps", "300", "--workers", "1",
                 "--out", str(tmp_path / "rep")]) == 0
    data = json.loads((tmp_path / "rep" / "results.json").read_text())
    assert data["invariants"]["hard_limit_breaches"] == 0
    assert (tmp_path / "rep" / "dashboard.html").read_text().startswith("<!DOCTYPE html>")
    assert "INVARIANTS: PASS" in capsys.readouterr().out
    assert np.isfinite(data["grid"]["table"]["calm"]["adaptive"]["pnl"]["mean"])
