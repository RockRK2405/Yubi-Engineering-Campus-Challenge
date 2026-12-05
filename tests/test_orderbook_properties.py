"""Property-based (Hypothesis) invariants for the exchange under random flow.

For *any* interleaving of limit/IOC/market/post-only orders and cancels by
several owners, after every single operation:
  * the book is never crossed, FIFO queues and level aggregates are intact
  * positions, cash and fees are exactly conserved (zero-sum)
  * no order is ever over-filled (no double fills) and filled+remaining=qty
  * no participant ever trades with itself
  * cancelled orders never fill afterwards
"""

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mmagent.core.exchange import Exchange
from mmagent.core.types import ExchangeConfig, PlaceOrder, Side, TimeInForce

op = st.one_of(
    st.tuples(
        st.just("place"),
        st.integers(1, 4),  # owner
        st.sampled_from([Side.BUY, Side.SELL]),
        st.one_of(st.none(), st.integers(95, 105)),
        st.integers(1, 20),
        st.sampled_from([TimeInForce.GTC, TimeInForce.IOC]),
        st.booleans(),
    ),
    st.tuples(st.just("cancel"), st.integers(1, 4), st.integers(1, 200)),
)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(op, min_size=1, max_size=120))
def test_random_flow_preserves_all_invariants(ops):
    ex = Exchange(ExchangeConfig(taker_fee_mticks=250, maker_rebate_mticks=100))
    for i in range(4):
        ex.register(f"p{i}", "x")
    submitted: dict[int, int] = {}
    cancelled: set[int] = set()
    for o in ops:
        if o[0] == "place":
            _, owner, side, price, qty, tif, post = o
            post = post and price is not None
            oid = ex.submit(owner, PlaceOrder(side, price, qty, tif, post))
            if oid is not None:
                submitted[oid] = qty
        else:
            _, owner, oid = o
            if ex.cancel(owner, oid):
                cancelled.add(oid)
        ex.check_invariants()

    filled: dict[int, int] = {}
    for f in ex.fills:
        assert f.taker_owner != f.maker_owner, "self-trade"
        assert f.qty > 0
        filled[f.taker_order_id] = filled.get(f.taker_order_id, 0) + f.qty
        filled[f.maker_order_id] = filled.get(f.maker_order_id, 0) + f.qty
    for oid, q in filled.items():
        assert q <= submitted[oid], f"order {oid} over-filled: {q}>{submitted[oid]}"
    for o in ex.book.live_orders():
        assert o.filled + o.remaining == o.qty
        assert filled.get(o.order_id, 0) == o.filled


@settings(max_examples=100, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 3), st.integers(90, 110), st.integers(1, 10)), max_size=60))
def test_cancelled_orders_never_fill(orders):
    ex = Exchange()
    for i in range(3):
        ex.register(f"p{i}", "x")
    victims = []
    for owner, price, qty in orders:
        oid = ex.submit(owner, PlaceOrder(Side.SELL, price, qty))
        if oid is not None and ex.book.get(oid) is not None:
            ex.cancel(owner, oid)
            victims.append(oid)
    n0 = len(ex.fills)
    ex.submit(1, PlaceOrder(Side.BUY, None, 10_000))
    assert all(f.maker_order_id not in victims for f in ex.fills[n0:])
