"""End-to-end invariants of the adaptive agent inside the adversarial market.

Checked on every named scenario *and* on Hypothesis-generated random markets
(out-of-sample parameters), with exchange-wide conservation audits running
during the simulation.
"""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mmagent.agent.adaptive_mm import AdaptiveMarketMaker, AgentConfig
from mmagent.agent.baselines import STRATEGIES, make_strategy
from mmagent.agent.risk import RiskLimits
from mmagent.market.scenarios import SCENARIOS, get_scenario
from mmagent.market.simulator import NO_PRICE, MarketSimulator


def assert_agent_invariants(res, name, max_pos):
    tr = res.agents[name]
    pos = np.array(tr.position)
    assert np.abs(pos).max() <= max_pos, "hard inventory limit breached"
    bid, ask = np.array(tr.bid), np.array(tr.ask)
    both = (bid != NO_PRICE) & (ask != NO_PRICE)
    assert np.all(bid[both] < ask[both]), "own quotes crossed"
    # taker fills only ever reduce |inventory| (unwind), never open risk
    q = 0
    for t, side, price, qty, maker, _ in tr.fills:
        new_q = q + side * qty
        if not maker:
            assert abs(new_q) < abs(q) and np.sign(new_q) in (0, np.sign(q)), "taker fill increased risk"
        q = new_q
    assert q == pos[-1]


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_adaptive_invariants_every_scenario(scenario):
    agent = AdaptiveMarketMaker()
    res = MarketSimulator(get_scenario(scenario, steps=800), {"a": agent}, seed=3, invariant_check_every=50).run()
    assert_agent_invariants(res, "a", agent.cfg.limits.max_position)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(0, 10_000), st.integers(0, 10_000), st.integers(5, 60))
def test_adaptive_invariants_random_markets(scn_seed, sim_seed, max_pos):
    lim = RiskLimits(max_position=max_pos, soft_position=int(max_pos * 0.7), unwind_position=int(max_pos * 0.9),
                     max_order_size=max(1, max_pos // 4))
    agent = AdaptiveMarketMaker(AgentConfig(limits=lim))
    res = MarketSimulator(get_scenario(f"random:{scn_seed}", steps=500), {"a": agent}, seed=sim_seed,
                          invariant_check_every=100).run()
    assert_agent_invariants(res, "a", max_pos)


def test_all_strategies_together_tournament_invariants():
    agents = {s: make_strategy(s, s) for s in STRATEGIES}
    res = MarketSimulator(get_scenario("regime_mix", steps=600), agents, seed=7, invariant_check_every=20).run()
    for s in STRATEGIES:
        assert_agent_invariants(res, s, 100)


def test_agent_is_deterministic():
    def run():
        r = MarketSimulator(get_scenario("toxic", steps=600), {"a": AdaptiveMarketMaker()}, seed=11).run()
        return r.accounts["a"], r.diagnostics["a"]["profile_usage"]
    assert run() == run()


def test_survives_empty_book_and_no_flow():
    sc = get_scenario("calm", steps=300)
    sc.flow.noise_rate = 0.0
    sc.flow.informed_rate = 0.0
    sc.flow.sniper = False
    sc.flow.background_rate = 0.0
    agent = AdaptiveMarketMaker()
    res = MarketSimulator(sc, {"a": agent}, seed=1, invariant_check_every=10).run()
    assert_agent_invariants(res, "a", 100)


def test_kill_switch_engages_under_extreme_toxicity():
    sc = get_scenario("stress", steps=1500)
    sc.flow.informed_rate = 3.0
    sc.flow.informed_edge = 0.2
    lim = RiskLimits(dd_floor=300, dd_sigma_units=1.0, max_drawdown_abs=600)
    agent = AdaptiveMarketMaker(AgentConfig(limits=lim))
    res = MarketSimulator(sc, {"a": agent}, seed=2, invariant_check_every=100).run()
    assert_agent_invariants(res, "a", lim.max_position)
    d = res.diagnostics["a"]
    assert d["kill_switch_events"] >= 1 or d["mode_share"].get("REDUCE_ONLY", 0) > 0
