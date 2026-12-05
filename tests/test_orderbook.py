"""Unit + edge-case tests for the matching engine."""

import pytest

from mmagent.core.orderbook import BookInvariantError, OrderBook
from mmagent.core.types import Order, OrderStatus, Side, TimeInForce

_seq = iter(range(1, 10**9))


def mk(oid, owner, side, price, qty, tif=TimeInForce.GTC, post_only=False):
    return Order(oid, owner, side, price, qty, qty, next(_seq), 0, tif, post_only)


def test_resting_and_best_prices():
    b = OrderBook()
    b.submit(mk(1, 1, Side.BUY, 99, 5), 0)
    b.submit(mk(2, 1, Side.SELL, 101, 5), 0)
    assert b.best_bid() == 99 and b.best_ask() == 101
    b.check_invariants()


def test_price_time_priority_fifo():
    b = OrderBook()
    b.submit(mk(1, 1, Side.SELL, 100, 3), 0)
    b.submit(mk(2, 2, Side.SELL, 100, 3), 0)
    b.submit(mk(3, 3, Side.SELL, 99, 1), 0)  # better price first
    res = b.submit(mk(4, 9, Side.BUY, 100, 5), 0)
    assert [(f.maker_order_id, f.qty, f.price) for f in res.fills] == [(3, 1, 99), (1, 3, 100), (2, 1, 100)]
    assert b.get(2).remaining == 2
    b.check_invariants()


def test_partial_fill_then_rest():
    b = OrderBook()
    b.submit(mk(1, 1, Side.SELL, 100, 2), 0)
    res = b.submit(mk(2, 2, Side.BUY, 100, 5), 0)
    assert res.rested and b.best_bid() == 100 and b.get(2).remaining == 3
    assert b.get(2).status is OrderStatus.PARTIALLY_FILLED
    b.check_invariants()


def test_ioc_never_rests():
    b = OrderBook()
    b.submit(mk(1, 1, Side.SELL, 100, 2), 0)
    res = b.submit(mk(2, 2, Side.BUY, 100, 5, TimeInForce.IOC), 0)
    assert not res.rested and sum(f.qty for f in res.fills) == 2
    assert b.best_bid() is None and len(b) == 0


def test_post_only_rejected_when_crossing():
    b = OrderBook()
    b.submit(mk(1, 1, Side.SELL, 100, 2), 0)
    res = b.submit(mk(2, 2, Side.BUY, 100, 1, post_only=True), 0)
    assert res.rejected_post_only and not res.fills
    res = b.submit(mk(3, 2, Side.BUY, 99, 1, post_only=True), 0)
    assert res.rested and not res.fills


def test_self_trade_prevention_cancels_resting():
    b = OrderBook()
    b.submit(mk(1, 7, Side.SELL, 100, 2), 0)
    b.submit(mk(2, 8, Side.SELL, 100, 2), 0)
    res = b.submit(mk(3, 7, Side.BUY, 100, 2), 0)
    assert [o.order_id for o in res.stp_cancelled] == [1]
    assert all(f.maker_owner != f.taker_owner for f in res.fills)
    assert sum(f.qty for f in res.fills) == 2
    b.check_invariants()


def test_cancel_unknown_and_double_cancel():
    b = OrderBook()
    assert b.cancel(42) is None
    b.submit(mk(1, 1, Side.BUY, 50, 1), 0)
    assert b.cancel(1) is not None
    assert b.cancel(1) is None  # idempotent, no double-cancel side effects
    assert b.best_bid() is None
    b.check_invariants()


def test_cancelled_order_can_never_fill():
    b = OrderBook()
    b.submit(mk(1, 1, Side.SELL, 100, 5), 0)
    b.cancel(1)
    res = b.submit(mk(2, 2, Side.BUY, 200, 5), 0)
    assert res.fills == []


def test_sweep_multiple_levels_and_depth():
    b = OrderBook()
    for i, p in enumerate([101, 102, 103]):
        b.submit(mk(10 + i, 1, Side.SELL, p, 2), 0)
    assert b.depth(Side.SELL, 2) == ((101, 2), (102, 2))
    res = b.submit(mk(20, 2, Side.BUY, 102, 10, TimeInForce.IOC), 0)
    assert sum(f.qty for f in res.fills) == 4
    assert b.best_ask() == 103
    b.check_invariants()


def test_invariant_checker_detects_corruption():
    b = OrderBook()
    b.submit(mk(1, 1, Side.BUY, 99, 5), 0)
    b._level_qty[(Side.BUY, 99)] = 4  # corrupt
    with pytest.raises(BookInvariantError):
        b.check_invariants()
