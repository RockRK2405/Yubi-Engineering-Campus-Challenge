"""Risk gate invariants (property-based) + execution diff + meta-controller."""

from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import make_obs, oo
from mmagent.agent.execution import ExecutionManager
from mmagent.agent.meta import Exp3MetaController
from mmagent.agent.pricing import QuotePlan
from mmagent.agent.risk import PreTradeGate, RiskLimits, RiskManager, RiskMode
from mmagent.agent.signals import SignalEngine
from mmagent.core.types import CancelAll, CancelOrder, PlaceOrder, Side, TimeInForce

LIM = RiskLimits(max_position=50, max_order_size=20, max_messages_per_step=12)

action = st.one_of(
    st.builds(PlaceOrder, st.sampled_from([Side.BUY, Side.SELL]), st.integers(-5, 200), st.integers(-3, 60),
              st.sampled_from([TimeInForce.GTC, TimeInForce.IOC]), st.booleans()),
    st.builds(CancelOrder, st.integers(1, 6)),
    st.just(CancelAll()),
)
open_order = st.builds(oo, st.integers(1, 6), st.sampled_from([Side.BUY, Side.SELL]), st.integers(80, 120),
                       st.integers(1, 30))


@settings(max_examples=600, deadline=None)
@given(st.lists(action, max_size=25), st.lists(open_order, max_size=6, unique_by=lambda o: o.order_id),
       st.integers(-50, 50), st.sampled_from(list(RiskMode)))
def test_gate_enforces_all_invariants(actions, opens, pos, mode):
    obs = make_obs(position=pos, open_orders=opens)
    out, _ = PreTradeGate(LIM).filter(actions, obs, 100.0, 1.0, mode)
    assert len(out) <= LIM.max_messages_per_step  # I6
    live = {o.order_id: (o.side, o.price, o.remaining) for o in opens}
    lo = hi = pos
    for i, a in enumerate(out):
        if isinstance(a, CancelAll):
            live.clear()
            continue
        if isinstance(a, CancelOrder):
            live.pop(a.order_id)
            continue
        assert 1 <= a.qty <= LIM.max_order_size and a.price is not None and a.price > 0  # I4
        assert abs(a.price - 100.0) <= max(LIM.price_band_min_ticks, LIM.price_band_sigmas)
        if a.tif is TimeInForce.IOC:
            # I5: strictly reducing, never flips even if all IOCs fill
            if a.side is Side.BUY:
                assert hi < 0 and hi + a.qty <= 0
                hi += a.qty
            else:
                assert lo > 0 and lo - a.qty >= 0
                lo -= a.qty
        else:
            assert a.post_only  # I2
            assert mode is not RiskMode.HALTED  # I7
            live[-1 - i] = (a.side, a.price, a.qty)
        bids = [p for s, p, _ in live.values() if s is Side.BUY]
        asks = [p for s, p, _ in live.values() if s is Side.SELL]
        if a.tif is TimeInForce.GTC and a.side is Side.BUY:
            assert a.price < min(asks, default=10**9)  # I3
        if a.tif is TimeInForce.GTC and a.side is Side.SELL:
            assert a.price > max(bids, default=-1)  # I3
        # I1: after accepting an order on a side, worst-case exposure on that
        # side (all resting orders filled, all IOCs filled) is within the cap
        long_exp = hi + sum(r for s, _, r in live.values() if s is Side.BUY)
        short_exp = lo - sum(r for s, _, r in live.values() if s is Side.SELL)
        if a.side is Side.BUY:
            assert long_exp <= LIM.max_position
        else:
            assert short_exp >= -LIM.max_position


def test_gate_blocks_new_exposure_beyond_limit():
    obs = make_obs(position=45, open_orders=[oo(1, Side.BUY, 99, 3)])
    out, _ = PreTradeGate(LIM).filter([PlaceOrder(Side.BUY, 98, 10, post_only=True)], obs, 100.0, 1.0,
                                      RiskMode.NORMAL)
    assert out[0].qty == 2  # 45 + 3 + 2 == 50


def test_gate_rejects_fat_finger():
    obs = make_obs()
    out, v = PreTradeGate(LIM).filter([PlaceOrder(Side.BUY, 10_000, 1)], obs, 100.0, 1.0, RiskMode.NORMAL)
    assert out == [] and v == 1


def test_kill_switch_halts_then_resumes():
    rm = RiskManager(RiskLimits(dd_floor=100, dd_sigma_units=0.0, halt_cooldown=10, max_kills=2))
    eng = SignalEngine()
    st0 = eng.update(make_obs())
    assert rm.assess(make_obs(t=1, cash=1000), st0) is RiskMode.NORMAL
    assert rm.assess(make_obs(t=2, cash=850), st0) is RiskMode.HALTED
    assert rm.assess(make_obs(t=5, cash=850), st0) is RiskMode.HALTED  # cooldown
    assert rm.assess(make_obs(t=13, cash=850), st0) is RiskMode.NORMAL
    assert rm.assess(make_obs(t=14, cash=700), st0) is RiskMode.HALTED
    assert rm.s.permanently_halted
    assert rm.assess(make_obs(t=1000, cash=700), st0) is RiskMode.HALTED


def test_unwind_orders_reduce_only():
    rm = RiskManager(LIM)
    rm.s.mode = RiskMode.HALTED
    st0 = SignalEngine().update(make_obs())
    orders = rm.unwind_orders(make_obs(position=30), st0)
    assert orders and orders[0].side is Side.SELL and orders[0].tif is TimeInForce.IOC and orders[0].qty <= 20
    assert rm.unwind_orders(make_obs(position=0), st0) == []


def test_execution_keeps_queue_priority_and_cancels_risky():
    ex = ExecutionManager(tolerance=1)
    plan = QuotePlan(100, 100, 2, 98, 102, 5, 5)
    obs = make_obs(bids=((97, 10),), asks=((104, 10),),
                   open_orders=[oo(1, Side.BUY, 98, 5), oo(2, Side.SELL, 101, 5)])
    acts = ex.reconcile(plan, obs)
    # bid kept (same price); ask at 101 is MORE aggressive than target 102 -> replaced
    assert CancelOrder(2) in acts and CancelOrder(1) not in acts
    assert any(isinstance(a, PlaceOrder) and a.side is Side.SELL and a.price == 102 for a in acts)
    assert isinstance(acts[0], CancelOrder)  # cancels first


def test_execution_pins_inside_external_touch():
    ex = ExecutionManager()
    plan = QuotePlan(100, 100, 1, 103, 104, 5, 5)  # bid would cross external ask 102
    acts = ex.reconcile(plan, make_obs(bids=((99, 5),), asks=((102, 5),)))
    bid = next(a for a in acts if a.side is Side.BUY)
    assert bid.price == 101


def test_exp3_learns_best_arm_and_is_deterministic():
    def run(seed):
        m = Exp3MetaController(epoch=1, seed=seed)
        eq = 0.0
        for t in range(1, 3000):
            eq += 1.0 if m.profile.name == "defensive" else -1.0
            m.step(t, eq, 0, 1.0)
        return m.usage()
    u = run(1)
    assert max(u, key=u.get) == "defensive"
    assert run(1) == u
