"""Exchange: order book + accounts + fees + data feeds + venue-level controls.

Responsibilities
* order entry validation (qty/price/size limits, per-step message rate limit)
* exact integer accounting per participant (position, cash, fees)
* public anonymous trade tape and private fill/reject feeds
* building :class:`~mmagent.core.types.Observation` objects that never leak
  hidden state (no counterparty ids, no fundamental value)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from .orderbook import MARKET_BUY_PRICE, MARKET_SELL_PRICE, OrderBook
from .types import (
    Action,
    CancelAll,
    CancelOrder,
    ExchangeConfig,
    Fill,
    Observation,
    OpenOrderView,
    Order,
    OrderStatus,
    OwnFill,
    PlaceOrder,
    Reject,
    RejectReason,
    Side,
    TimeInForce,
    TradePrint,
)


@dataclass(slots=True)
class Account:
    pid: int
    name: str
    kind: str
    position: int = 0
    cash: int = 0  # ticks*units, exact
    fees_mticks: int = 0  # +paid / -received, milli-ticks
    volume: int = 0
    maker_volume: int = 0
    n_fills: int = 0
    n_messages: int = 0
    n_orders: int = 0
    n_cancels: int = 0
    n_rejects: int = 0
    open_orders: set[int] = field(default_factory=set)
    # private feeds drained by observation()
    pending_fills: list[OwnFill] = field(default_factory=list)
    pending_rejects: list[Reject] = field(default_factory=list)
    tape_cursor: int = 0
    step_messages: int = 0

    def equity_mticks(self, mark2: int) -> int:
        """Mark-to-market equity in milli-ticks given twice the mark price."""
        return self.cash * 1000 + (self.position * mark2 * 1000) // 2 - self.fees_mticks


FillListener = Callable[[Fill], None]


class Exchange:
    EXCHANGE_PID = 0  # fee collector account

    def __init__(self, config: ExchangeConfig | None = None) -> None:
        self.cfg = config or ExchangeConfig()
        self.book = OrderBook()
        self.t = 0
        self._next_oid = 1
        self._seq = 0
        self.accounts: dict[int, Account] = {}
        self.tape: list[TradePrint] = []
        self.fills: list[Fill] = []
        self._fill_listeners: list[FillListener] = []
        self.register("exchange", "venue")

    # ---------------------------------------------------------------- setup
    def register(self, name: str, kind: str) -> int:
        pid = len(self.accounts)
        self.accounts[pid] = Account(pid=pid, name=name, kind=kind)
        return pid

    def add_fill_listener(self, fn: FillListener) -> None:
        self._fill_listeners.append(fn)

    def begin_step(self, t: int) -> None:
        self.t = t
        for acc in self.accounts.values():
            acc.step_messages = 0

    # ------------------------------------------------------------ order entry
    def _reject(self, acc: Account, reason: RejectReason, order_id: int | None = None, detail: str = "") -> None:
        acc.n_rejects += 1
        acc.pending_rejects.append(Reject(self.t, reason, order_id, detail))

    def _count_message(self, acc: Account) -> bool:
        acc.n_messages += 1
        acc.step_messages += 1
        if acc.step_messages > self.cfg.max_messages_per_step:
            self._reject(acc, RejectReason.RATE_LIMIT, detail="max messages per step exceeded")
            return False
        return True

    def submit(self, owner: int, action: PlaceOrder) -> int | None:
        acc = self.accounts[owner]
        if not self._count_message(acc):
            return None
        if action.qty <= 0:
            self._reject(acc, RejectReason.INVALID_QTY, detail=f"qty={action.qty}")
            return None
        if action.qty > self.cfg.max_order_size:
            self._reject(acc, RejectReason.MAX_ORDER_SIZE, detail=f"qty={action.qty}")
            return None
        if action.price is None:
            if action.post_only:
                self._reject(acc, RejectReason.INVALID_PRICE, detail="post-only market order")
                return None
            price = self._protected_market_price(action.side)
            tif = TimeInForce.IOC
        else:
            if action.price <= 0:
                self._reject(acc, RejectReason.INVALID_PRICE, detail=f"price={action.price}")
                return None
            price, tif = action.price, action.tif

        oid = self._next_oid
        self._next_oid += 1
        self._seq += 1
        order = Order(
            order_id=oid,
            owner=owner,
            side=action.side,
            price=price,
            qty=action.qty,
            remaining=action.qty,
            seq=self._seq,
            t=self.t,
            tif=tif,
            post_only=action.post_only,
        )
        acc.n_orders += 1
        res = self.book.submit(order, self.t, self.cfg.self_trade_prevention)
        if res.rejected_post_only:
            self._reject(acc, RejectReason.POST_ONLY_WOULD_CROSS, oid)
            return None
        for victim in res.stp_cancelled:
            self.accounts[victim.owner].open_orders.discard(victim.order_id)
        for f in res.fills:
            self._settle(f)
        if res.rested:
            acc.open_orders.add(oid)
        return oid

    def _protected_market_price(self, side: Side) -> int:
        bps = self.cfg.market_protection_bps
        if bps is None:
            return MARKET_BUY_PRICE if side is Side.BUY else MARKET_SELL_PRICE
        if self.tape:
            ref = float(self.tape[-1].price)
        else:
            m2 = self.mid2()
            if m2 is None:
                return MARKET_BUY_PRICE if side is Side.BUY else MARKET_SELL_PRICE
            ref = m2 / 2
        band = max(1.0, ref * bps / 1e4)
        if side is Side.BUY:
            return int(ref + band)
        return max(1, int(ref - band + 0.999999))

    def cancel(self, owner: int, order_id: int) -> bool:
        acc = self.accounts[owner]
        if not self._count_message(acc):
            return False
        order = self.book.get(order_id)
        if order is None:
            self._reject(acc, RejectReason.UNKNOWN_ORDER, order_id)
            return False
        if order.owner != owner:
            self._reject(acc, RejectReason.NOT_OWNER, order_id)
            return False
        self.book.cancel(order_id)
        acc.open_orders.discard(order_id)
        acc.n_cancels += 1
        return True

    def cancel_all(self, owner: int) -> int:
        acc = self.accounts[owner]
        if not self._count_message(acc):
            return 0
        n = 0
        for oid in sorted(acc.open_orders):
            if self.book.cancel(oid) is not None:
                n += 1
        acc.open_orders.clear()
        acc.n_cancels += n
        return n

    def apply(self, owner: int, actions: Iterable[Action]) -> list[int | None]:
        """Apply a batch of actions atomically in the given order."""
        out: list[int | None] = []
        for a in actions:
            if isinstance(a, PlaceOrder):
                out.append(self.submit(owner, a))
            elif isinstance(a, CancelOrder):
                self.cancel(owner, a.order_id)
                out.append(None)
            elif isinstance(a, CancelAll):
                self.cancel_all(owner)
                out.append(None)
            else:  # pragma: no cover - defensive
                raise TypeError(f"unknown action {a!r}")
        return out

    # ------------------------------------------------------------- settlement
    def _settle(self, f: Fill) -> None:
        taker = self.accounts[f.taker_owner]
        maker = self.accounts[f.maker_owner]
        notional = f.price * f.qty
        sgn = int(f.aggressor_side)  # +1 taker buys
        taker.position += sgn * f.qty
        taker.cash -= sgn * notional
        maker.position -= sgn * f.qty
        maker.cash += sgn * notional
        tfee = self.cfg.taker_fee_mticks * f.qty
        mreb = self.cfg.maker_rebate_mticks * f.qty
        taker.fees_mticks += tfee
        maker.fees_mticks -= mreb
        self.accounts[self.EXCHANGE_PID].fees_mticks -= tfee - mreb  # venue revenue
        for acc in (taker, maker):
            acc.volume += f.qty
            acc.n_fills += 1
        maker.maker_volume += f.qty
        maker_order = self.book.get(f.maker_order_id)
        if maker_order is None:  # fully filled
            maker.open_orders.discard(f.maker_order_id)
        taker.pending_fills.append(OwnFill(f.t, f.taker_order_id, f.aggressor_side, f.price, f.qty, False))
        maker.pending_fills.append(
            OwnFill(f.t, f.maker_order_id, f.aggressor_side.opposite, f.price, f.qty, True)
        )
        self.tape.append(TradePrint(f.t, f.price, f.qty, f.aggressor_side))
        self.fills.append(f)
        for fn in self._fill_listeners:
            fn(f)

    # --------------------------------------------------------------- feeds
    def mid2(self) -> int | None:
        bb, ba = self.book.best_bid(), self.book.best_ask()
        if bb is None or ba is None:
            return None
        return bb + ba

    def open_order_views(self, owner: int) -> tuple[OpenOrderView, ...]:
        views = []
        for oid in sorted(self.accounts[owner].open_orders):
            o = self.book.get(oid)
            if o is not None and o.status in (OrderStatus.NEW, OrderStatus.PARTIALLY_FILLED):
                views.append(OpenOrderView(o.order_id, o.side, o.price, o.remaining))
        return tuple(views)

    def observation(self, owner: int) -> Observation:
        acc = self.accounts[owner]
        trades = tuple(self.tape[acc.tape_cursor :])
        acc.tape_cursor = len(self.tape)
        fills, acc.pending_fills = tuple(acc.pending_fills), []
        rejects, acc.pending_rejects = tuple(acc.pending_rejects), []
        d = self.cfg.book_depth
        return Observation(
            t=self.t,
            best_bid=self.book.best_bid(),
            best_ask=self.book.best_ask(),
            bids=self.book.depth(Side.BUY, d),
            asks=self.book.depth(Side.SELL, d),
            trades=trades,
            fills=fills,
            rejects=rejects,
            open_orders=self.open_order_views(owner),
            position=acc.position,
            cash=acc.cash,
            fees_mticks=acc.fees_mticks,
            tick_size=self.cfg.tick_size,
            max_order_size=self.cfg.max_order_size,
            max_messages_per_step=self.cfg.max_messages_per_step,
        )

    # ------------------------------------------------------------ invariants
    def check_invariants(self) -> None:
        """Venue-wide conservation laws (exact integer arithmetic)."""
        self.book.check_invariants()
        accs = self.accounts.values()
        if sum(a.position for a in accs) != 0:
            raise AssertionError("position conservation violated (sum != 0)")
        if sum(a.cash for a in accs) != 0:
            raise AssertionError("cash conservation violated (sum != 0)")
        if sum(a.fees_mticks for a in accs) != 0:
            raise AssertionError("fee conservation violated (sum != 0)")
        for a in accs:
            for oid in a.open_orders:
                o = self.book.get(oid)
                if o is None or o.owner != a.pid:
                    raise AssertionError(f"stale open order {oid} for {a.name}")
        live_by_owner: dict[int, set[int]] = {}
        for o in self.book.live_orders():
            live_by_owner.setdefault(o.owner, set()).add(o.order_id)
        for pid, oids in live_by_owner.items():
            if oids != self.accounts[pid].open_orders:
                raise AssertionError(f"open-order index mismatch for pid {pid}")
