"""Central limit order book with strict price-time priority.

Data-structure choice
---------------------
* ``_bid_prices`` / ``_ask_prices``: ascending ``list[int]`` maintained with
  :mod:`bisect`. The number of *active* price levels in a simulated book is
  small (tens to low hundreds) so ``list.insert`` (a memmove) beats a
  balanced tree in CPython and gives O(1) best-price lookup and O(k) top-k
  depth snapshots without extra dependencies.
* ``_levels``: ``dict[price] -> deque[Order]`` FIFO queues => time priority.
* ``_level_qty``: aggregated remaining quantity per level, kept incrementally
  so depth snapshots never walk individual orders.
* ``_orders``: ``dict[order_id] -> Order`` for O(1) cancel lookup.

The book knows nothing about cash or owners' risk: it only matches. The
:class:`~mmagent.core.exchange.Exchange` wraps it with accounting, fees,
rate-limits and the public/private data feeds.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator

from .types import Fill, Order, OrderStatus, Side, TimeInForce

MARKET_BUY_PRICE = 2**62  # sentinel limit price for market buys
MARKET_SELL_PRICE = -(2**62)  # sentinel limit price for market sells


class BookInvariantError(AssertionError):
    """Raised by :meth:`OrderBook.check_invariants` when the book is corrupt."""


@dataclass(slots=True)
class MatchResult:
    fills: list[Fill] = field(default_factory=list)
    rested: bool = False
    stp_cancelled: list[Order] = field(default_factory=list)
    rejected_post_only: bool = False


class OrderBook:
    def __init__(self) -> None:
        self._bid_prices: list[int] = []  # ascending; best bid = last
        self._ask_prices: list[int] = []  # ascending; best ask = first
        self._levels: dict[tuple[Side, int], deque[Order]] = {}
        self._level_qty: dict[tuple[Side, int], int] = {}
        self._orders: dict[int, Order] = {}
        self._fill_seq = 0

    # ------------------------------------------------------------------ query
    def best_bid(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask(self) -> int | None:
        return self._ask_prices[0] if self._ask_prices else None

    def get(self, order_id: int) -> Order | None:
        return self._orders.get(order_id)

    def __len__(self) -> int:
        return len(self._orders)

    def live_orders(self) -> Iterator[Order]:
        return iter(self._orders.values())

    def depth(self, side: Side, n: int) -> tuple[tuple[int, int], ...]:
        """Top ``n`` aggregated levels for ``side`` ordered best-first."""
        if side is Side.BUY:
            prices = self._bid_prices[-1 : -n - 1 : -1] if n > 0 else []
        else:
            prices = self._ask_prices[:n]
        lq = self._level_qty
        return tuple((p, lq[(side, p)]) for p in prices)

    def level_qty(self, side: Side, price: int) -> int:
        return self._level_qty.get((side, price), 0)

    def queue_at(self, side: Side, price: int) -> tuple[Order, ...]:
        return tuple(self._levels.get((side, price), ()))

    # --------------------------------------------------------------- mutation
    def _add_resting(self, order: Order) -> None:
        key = (order.side, order.price)
        q = self._levels.get(key)
        if q is None:
            q = deque()
            self._levels[key] = q
            self._level_qty[key] = 0
            insort(self._bid_prices if order.side is Side.BUY else self._ask_prices, order.price)
        q.append(order)
        self._level_qty[key] += order.remaining
        self._orders[order.order_id] = order

    def _remove_level_if_empty(self, side: Side, price: int) -> None:
        key = (side, price)
        if self._levels[key]:
            return
        del self._levels[key]
        del self._level_qty[key]
        prices = self._bid_prices if side is Side.BUY else self._ask_prices
        i = bisect_left(prices, price)
        del prices[i]

    def cancel(self, order_id: int) -> Order | None:
        """Cancel a resting order. Returns the order or ``None`` if not live."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return None
        key = (order.side, order.price)
        self._levels[key].remove(order)  # identity eq; level queues are short
        self._level_qty[key] -= order.remaining
        self._remove_level_if_empty(order.side, order.price)
        order.status = OrderStatus.CANCELLED
        return order

    def would_cross(self, side: Side, price: int) -> bool:
        if side is Side.BUY:
            ba = self.best_ask()
            return ba is not None and price >= ba
        bb = self.best_bid()
        return bb is not None and price <= bb

    def submit(self, order: Order, t: int, self_trade_prevention: bool = True) -> MatchResult:
        """Match ``order`` against the opposite side; rest any GTC remainder.

        Self-trade prevention policy is *cancel-resting*: when the aggressor
        would trade with its own resting order, the resting order is cancelled
        and matching continues. This guarantees zero wash trades.
        """
        res = MatchResult()
        if order.post_only and self.would_cross(order.side, order.price):
            order.status = OrderStatus.REJECTED
            res.rejected_post_only = True
            return res

        opp = order.side.opposite
        opp_prices = self._ask_prices if order.side is Side.BUY else self._bid_prices
        is_buy = order.side is Side.BUY

        while order.remaining > 0 and opp_prices:
            best = opp_prices[0] if is_buy else opp_prices[-1]
            if (is_buy and best > order.price) or (not is_buy and best < order.price):
                break
            key = (opp, best)
            queue = self._levels[key]
            while order.remaining > 0 and queue:
                maker = queue[0]
                if self_trade_prevention and maker.owner == order.owner:
                    queue.popleft()
                    self._level_qty[key] -= maker.remaining
                    del self._orders[maker.order_id]
                    maker.status = OrderStatus.CANCELLED
                    res.stp_cancelled.append(maker)
                    continue
                qty = order.remaining if order.remaining < maker.remaining else maker.remaining
                order.remaining -= qty
                maker.remaining -= qty
                self._level_qty[key] -= qty
                self._fill_seq += 1
                res.fills.append(
                    Fill(
                        fill_id=self._fill_seq,
                        t=t,
                        price=best,  # trades print at the resting (maker) price
                        qty=qty,
                        aggressor_side=order.side,
                        taker_owner=order.owner,
                        taker_order_id=order.order_id,
                        maker_owner=maker.owner,
                        maker_order_id=maker.order_id,
                    )
                )
                if maker.remaining == 0:
                    queue.popleft()
                    del self._orders[maker.order_id]
                    maker.status = OrderStatus.FILLED
                else:
                    maker.status = OrderStatus.PARTIALLY_FILLED
            self._remove_level_if_empty(opp, best)

        if order.remaining == 0:
            order.status = OrderStatus.FILLED
        elif order.tif is TimeInForce.GTC and order.price not in (MARKET_BUY_PRICE, MARKET_SELL_PRICE):
            order.status = OrderStatus.PARTIALLY_FILLED if order.remaining < order.qty else OrderStatus.NEW
            self._add_resting(order)
            res.rested = True
        else:
            # IOC / market remainder is cancelled and never rests (terminal).
            order.status = OrderStatus.CANCELLED
        return res

    # ------------------------------------------------------------- invariants
    def check_invariants(self) -> None:
        """Exhaustive structural audit used by the test-suite (O(n))."""
        bb, ba = self.best_bid(), self.best_ask()
        if bb is not None and ba is not None and bb >= ba:
            raise BookInvariantError(f"crossed/locked book: bid {bb} >= ask {ba}")
        if self._bid_prices != sorted(set(self._bid_prices)):
            raise BookInvariantError("bid price index not strictly sorted")
        if self._ask_prices != sorted(set(self._ask_prices)):
            raise BookInvariantError("ask price index not strictly sorted")
        seen: set[int] = set()
        for (side, price), queue in self._levels.items():
            prices = self._bid_prices if side is Side.BUY else self._ask_prices
            if price not in prices:
                raise BookInvariantError(f"level {side.name}@{price} missing from index")
            if not queue:
                raise BookInvariantError(f"empty level {side.name}@{price} retained")
            total = 0
            last_seq = -1
            for o in queue:
                if o.side is not side or o.price != price:
                    raise BookInvariantError(f"order {o.order_id} on wrong level")
                if o.remaining <= 0 or o.remaining > o.qty:
                    raise BookInvariantError(f"order {o.order_id} bad remaining {o.remaining}/{o.qty}")
                if o.seq <= last_seq:
                    raise BookInvariantError(f"FIFO violated at {side.name}@{price}")
                if not o.is_live:
                    raise BookInvariantError(f"dead order {o.order_id} resting")
                if self._orders.get(o.order_id) is not o:
                    raise BookInvariantError(f"order {o.order_id} not indexed")
                last_seq = o.seq
                total += o.remaining
                seen.add(o.order_id)
            if total != self._level_qty[(side, price)]:
                raise BookInvariantError(f"level qty mismatch {side.name}@{price}")
        if seen != set(self._orders):
            raise BookInvariantError("order index contains orders not on any level")
        if len(self._levels) != len(self._bid_prices) + len(self._ask_prices):
            raise BookInvariantError("level/index cardinality mismatch")
