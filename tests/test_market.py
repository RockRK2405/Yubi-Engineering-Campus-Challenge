"""Market simulator: determinism, common random numbers, scenario sanity."""

import numpy as np
import pytest

from mmagent.market.fundamental import FundamentalParams, FundamentalProcess, Regime
from mmagent.market.scenarios import SCENARIOS, get_scenario, randomized
from mmagent.market.simulator import MarketSimulator, rng_for


@pytest.mark.parametrize("name", sorted(SCENARIOS) + ["random:11"])
def test_every_scenario_runs_and_conserves(name):
    sc = get_scenario(name, steps=600)
    res = MarketSimulator(sc, {}, seed=5, invariant_check_every=25).run()
    assert res.value.shape == (600,)
    assert np.all(res.value > 0)
    ok = res.mid2 > 0
    assert ok.mean() > 0.2  # background liquidity keeps a two-sided book most of the time
    assert np.all(res.best_bid[ok] < res.best_ask[ok])


def test_determinism_same_seed_identical():
    sc = get_scenario("regime_mix", steps=500)
    a = MarketSimulator(sc, {}, seed=42).run()
    b = MarketSimulator(get_scenario("regime_mix", steps=500), {}, seed=42).run()
    assert np.array_equal(a.value, b.value) and np.array_equal(a.mid2, b.mid2)
    assert a.accounts == b.accounts


def test_different_seeds_differ():
    a = MarketSimulator(get_scenario("calm", steps=300), {}, seed=1).run()
    b = MarketSimulator(get_scenario("calm", steps=300), {}, seed=2).run()
    assert not np.array_equal(a.value, b.value)


def test_streams_are_independent_of_component_set():
    # common random numbers: fundamental path does not depend on trader mix
    s1 = get_scenario("calm", steps=400)
    s2 = get_scenario("stress", steps=400)
    s2.fundamental = s1.fundamental
    a = MarketSimulator(s1, {}, seed=9).run()
    b = MarketSimulator(s2, {}, seed=9).run()
    assert np.array_equal(a.value, b.value)


def test_rng_for_is_stable():
    assert rng_for(3, "x").integers(1 << 30) == rng_for(3, "x").integers(1 << 30)
    assert rng_for(3, "x").integers(1 << 30) != rng_for(3, "y").integers(1 << 30)


def test_flash_crash_is_random_but_scheduled_inside_episode():
    starts = set()
    for seed in range(6):
        p = FundamentalParams(regimes=(Regime("c", 0.0),), flash_crash_prob=1.0, crash_size_bps=500,
                              randomize_drift_sign=False)
        f = FundamentalProcess(p, rng_for(seed, "fundamental"), 2000)
        assert f.crash_window is not None
        lo, hi = f.crash_window
        assert 0 < lo < hi <= 2000
        starts.add(lo)
        path = [f.step() for _ in range(2000)]
        assert min(path) < 10_000 * (1 - 0.02)  # it really crashes
    assert len(starts) > 3  # timing is not hard-coded


def test_randomized_scenarios_vary():
    a, b = randomized(1), randomized(2)
    assert a.fundamental.initial_price != b.fundamental.initial_price
    assert a.flow.informed_rate != b.flow.informed_rate
