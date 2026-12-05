"""Perception + pricing unit tests (numerical robustness and monotonicity)."""

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import make_obs, oo, tp
from mmagent.agent.pricing import GLFTPricer, Profile, glft_coefficients
from mmagent.agent.signals import EWMA, VPIN, SignalEngine, external_book
from mmagent.agent.toxicity import ToxicityDetector, ToxicityReport
from mmagent.core.types import OwnFill, Side

ZERO_TOX = ToxicityReport(0.0, 0.0, 0.0, 0.0, 0.0, {})


def test_ewma_ignores_nan_and_inf():
    e = EWMA(5, 1.0)
    e.update(float("nan"))
    e.update(float("inf"))
    assert e.value == 1.0


def test_vpin_balanced_vs_one_sided():
    v = VPIN(bucket_volume=10, n_buckets=5)
    for i in range(50):
        v.update(Side.BUY if i % 2 else Side.SELL, 1)
    assert v.value == pytest.approx(0.0)
    v2 = VPIN(bucket_volume=10, n_buckets=5)
    for _ in range(50):
        v2.update(Side.BUY, 1)
    assert v2.value == pytest.approx(1.0)


def test_external_book_removes_own_quantity():
    obs = make_obs(bids=((100, 5), (99, 7)), asks=((102, 3),),
                   open_orders=(oo(1, Side.BUY, 100, 5), oo(2, Side.SELL, 102, 1)))
    bids, asks = external_book(obs)
    assert bids == ((99, 7),) and asks == ((102, 2),)


def test_signals_do_not_price_off_own_quotes():
    eng = SignalEngine()
    # we are the only bid: external book is one-sided -> mid must not use our bid
    obs = make_obs(bids=((50, 5),), asks=((101, 4),), open_orders=(oo(1, Side.BUY, 50, 5),))
    s = eng.update(obs)
    assert s.mid is None or s.mid < 101
    assert s.stale_steps == 1


def test_shock_detection_on_jump():
    eng = SignalEngine()
    for t in range(200):
        eng.update(make_obs(t=t, bids=((99 + t % 2, 10),), asks=((101 + t % 2, 10),)))
    s = eng.update(make_obs(t=201, bids=((139, 10),), asks=((141, 10),)))
    assert s.shock


def test_flow_imbalance_sign():
    eng = SignalEngine()
    for t in range(30):
        s = eng.update(make_obs(t=t, trades=[tp(t, 101, 5, Side.BUY)]))
    assert s.flow_imbalance > 0.9


@given(st.floats(1e-4, 10), st.floats(1e-3, 10), st.floats(1e-3, 100))
@settings(max_examples=300, deadline=None)
def test_glft_coefficients_finite_positive(gamma, kappa, A):
    c1, c2 = glft_coefficients(gamma, kappa, A)
    assert math.isfinite(c1) and math.isfinite(c2) and c1 > 0 and c2 > 0


def test_glft_limits_match_theory():
    # gamma -> 0: c1 -> 1/kappa
    c1, _ = glft_coefficients(1e-7, 0.5, 1.0)
    assert c1 == pytest.approx(2.0, rel=1e-3)


def _state(eng=None, n=50):
    eng = eng or SignalEngine()
    for t in range(n):
        s = eng.update(make_obs(t=t, trades=[tp(t, 101 if t % 2 else 99, 2, Side.BUY if t % 2 else Side.SELL)]))
    return s


@pytest.mark.parametrize("pos", [-90, -40, -5, 0, 5, 40, 90])
def test_quotes_never_cross_and_skew_with_inventory(pos):
    s = _state()
    plan = GLFTPricer().quote(s, pos, 100, ZERO_TOX, Profile("p"))
    assert plan.bid_px < plan.ask_px
    if pos > 0:
        assert plan.reservation < s.mid + 1.0  # long -> lean lower to sell
        assert plan.ask_size >= plan.bid_size
    if pos < 0:
        assert plan.reservation > s.mid - 1.0
        assert plan.bid_size >= plan.ask_size


def test_toxicity_widens_spread_monotonically():
    s = _state()
    p = GLFTPricer()
    widths = []
    for score in (0.0, 0.3, 0.6, 0.9):
        plan = p.quote(s, 0, 100, ToxicityReport(score, 0, 0, 0, 0, {}), Profile("p"))
        widths.append(plan.ask_px - plan.bid_px)
    assert widths == sorted(widths) and widths[-1] > widths[0]


def test_markout_toxicity_detects_adverse_fills():
    det = ToxicityDetector(horizon=5)
    s = _state()
    rep = None
    # we keep buying at 100 and the mid keeps falling afterwards
    for t in range(200):
        s.mid = 100.0 - t * 0.5
        fills = (OwnFill(t, 1, Side.BUY, int(s.mid), 5, True),)
        rep = det.on_step(t, fills, s)
    assert rep.bid_side > 0.5 and rep.score > 0.3


def test_toxicity_has_no_absorbing_state():
    """Regression: one bad markout followed by no fills must not pin toxicity high."""
    det = ToxicityDetector(horizon=5)
    s = _state()
    for t in range(40):  # a burst of badly adverse fills
        s.mid = 100.0 - t
        det.on_step(t, (OwnFill(t, 1, Side.BUY, int(s.mid) + 1, 5, True),), s)
    s.mid = 60.0
    high = det.on_step(41, (), s).components["markout"]
    for t in range(42, 1500):  # quiet market, no new fills at all
        rep = det.on_step(t, (), s)
    assert high > 0.5
    assert rep.components["markout"] < 0.05 and rep.bid_side < 0.05


def test_single_jump_markout_is_winsorised():
    det = ToxicityDetector(horizon=1)
    s = _state()
    s.mid = 100.0
    det.on_step(1, (OwnFill(1, 1, Side.BUY, 100, 5, True),), s)
    s.mid = 0.0  # absurd 100-tick jump
    det.on_step(3, (), s)
    assert det.mk.markout.value > -4 * max(s.sigma, 0.5) - 1e-9
