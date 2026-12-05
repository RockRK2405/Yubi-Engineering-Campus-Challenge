"""Exchange-level accounting, fees, feeds and venue controls."""

from mmagent.core.exchange import Exchange
from mmagent.core.types import (
    CancelAll,
    CancelOrder,
    ExchangeConfig,
    PlaceOrder,
    RejectReason,
    Side,
    TimeInForce,
)


def setup(**kw):
    ex = Exchange(ExchangeConfig(**kw))
    a = ex.register("a", "mm")
    b = ex.register("b", "taker")
    return ex, a, b


def test_settlement_is_exact_and_zero_sum():
    ex, a, b = setup(taker_fee_mticks=300, maker_rebate_mticks=100)
    ex.submit(a, PlaceOrder(Side.SELL, 10_001, 7, post_only=True))
    ex.submit(b, PlaceOrder(Side.BUY, None, 5))
    A, B = ex.accounts[a], ex.accounts[b]
    assert (A.position, B.position) == (-5, 5)
    assert (A.cash, B.cash) == (50_005, -50_005)
    assert B.fees_mticks == 1500 and A.fees_mticks == -500
    ex.check_invariants()


def test_private_and_public_feeds_are_drained_once():
    ex, a, b = setup()
    ex.submit(a, PlaceOrder(Side.BUY, 99, 3))
    ex.submit(b, PlaceOrder(Side.SELL, 99, 2, TimeInForce.IOC))
    oa = ex.observation(a)
    assert len(oa.fills) == 1 and oa.fills[0].is_maker and oa.fills[0].side is Side.BUY
    assert len(oa.trades) == 1 and oa.trades[0].aggressor_side is Side.SELL
    assert oa.open_orders[0].remaining == 1
    oa2 = ex.observation(a)
    assert oa2.fills == () and oa2.trades == ()


def test_observation_has_no_hidden_fields():
    ex, a, _ = setup()
    obs = ex.observation(a)
    fields = set(obs.__dataclass_fields__)
    for leak in ("fundamental", "value", "owner", "counterparty", "trader_type"):
        assert not any(leak in f for f in fields), leak
    # trade prints are anonymous
    assert not {"taker_owner", "maker_owner"} & set(obs.trades.__class__.__dict__)


def test_rate_limit_rejects_excess_messages():
    ex, a, _ = setup(max_messages_per_step=3)
    ex.begin_step(1)
    for i in range(5):
        ex.submit(a, PlaceOrder(Side.BUY, 90 + i, 1))
    obs = ex.observation(a)
    assert sum(r.reason is RejectReason.RATE_LIMIT for r in obs.rejects) == 2
    assert len(obs.open_orders) == 3
    ex.begin_step(2)
    assert ex.submit(a, PlaceOrder(Side.BUY, 80, 1)) is not None


def test_validation_rejects():
    ex, a, b = setup(max_order_size=10)
    assert ex.submit(a, PlaceOrder(Side.BUY, 0, 1)) is None
    assert ex.submit(a, PlaceOrder(Side.BUY, 10, 0)) is None
    assert ex.submit(a, PlaceOrder(Side.BUY, 10, 11)) is None
    assert ex.submit(a, PlaceOrder(Side.BUY, None, 1, post_only=True)) is None
    oid = ex.submit(b, PlaceOrder(Side.BUY, 10, 1))
    assert not ex.cancel(a, oid)  # cannot cancel someone else's order
    reasons = [r.reason for r in ex.observation(a).rejects]
    assert reasons == [
        RejectReason.INVALID_PRICE,
        RejectReason.INVALID_QTY,
        RejectReason.MAX_ORDER_SIZE,
        RejectReason.INVALID_PRICE,
        RejectReason.NOT_OWNER,
    ]


def test_cancel_all_and_apply_batch():
    ex, a, _ = setup()
    ids = ex.apply(a, [PlaceOrder(Side.BUY, 90, 1), PlaceOrder(Side.SELL, 110, 1)])
    ex.apply(a, [CancelOrder(ids[0])])
    assert len(ex.observation(a).open_orders) == 1
    ex.apply(a, [CancelAll()])
    assert ex.observation(a).open_orders == ()
    ex.check_invariants()


def test_market_order_on_empty_book_does_nothing():
    ex, a, _ = setup()
    assert ex.submit(a, PlaceOrder(Side.BUY, None, 5)) is not None
    assert ex.accounts[a].position == 0
    ex.check_invariants()
