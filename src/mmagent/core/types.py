"""Core value types shared by the exchange, the market simulator and agents.

Design rule: **all prices are integer ticks and all quantities are integer
units**. Cash is therefore tracked exactly in ``tick*unit`` integers, which
makes the accounting identities in the test-suite hold *exactly* (no float
drift), the same way production venues avoid binary floating point for money.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Side(IntEnum):
    """Order side. The integer value is the sign of the position change."""

    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class TimeInForce(Enum):
    GTC = "GTC"  # rests on the book until filled or cancelled
    IOC = "IOC"  # immediate-or-cancel: never rests


class OrderStatus(Enum):
    NEW = "NEW"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class RejectReason(Enum):
    INVALID_QTY = "INVALID_QTY"
    INVALID_PRICE = "INVALID_PRICE"
    POST_ONLY_WOULD_CROSS = "POST_ONLY_WOULD_CROSS"
    RATE_LIMIT = "RATE_LIMIT"
    UNKNOWN_ORDER = "UNKNOWN_ORDER"
    NOT_OWNER = "NOT_OWNER"
    MAX_ORDER_SIZE = "MAX_ORDER_SIZE"


@dataclass(slots=True, eq=False)  # identity equality: order_id is the key
class Order:
    """A live or historical order inside the matching engine (mutable)."""

    order_id: int
    owner: int
    side: Side
    price: int  # ticks; for market orders the engine uses an extreme limit
    qty: int
    remaining: int
    seq: int  # global arrival sequence => time priority
    t: int
    tif: TimeInForce = TimeInForce.GTC
    post_only: bool = False
    status: OrderStatus = OrderStatus.NEW

    @property
    def filled(self) -> int:
        return self.qty - self.remaining

    @property
    def is_live(self) -> bool:
        return self.status in (OrderStatus.NEW, OrderStatus.PARTIALLY_FILLED)


@dataclass(frozen=True, slots=True)
class Fill:
    """One execution between an aggressor (taker) and a resting order (maker)."""

    fill_id: int
    t: int
    price: int
    qty: int
    aggressor_side: Side
    taker_owner: int
    taker_order_id: int
    maker_owner: int
    maker_order_id: int


@dataclass(frozen=True, slots=True)
class TradePrint:
    """Anonymous public trade (what every participant sees on the tape)."""

    t: int
    price: int
    qty: int
    aggressor_side: Side


@dataclass(frozen=True, slots=True)
class OwnFill:
    """A fill from the perspective of one participant (private feed)."""

    t: int
    order_id: int
    side: Side
    price: int
    qty: int
    is_maker: bool


@dataclass(frozen=True, slots=True)
class OpenOrderView:
    order_id: int
    side: Side
    price: int
    remaining: int


@dataclass(frozen=True, slots=True)
class Reject:
    t: int
    reason: RejectReason
    order_id: int | None = None
    detail: str = ""


# --------------------------------------------------------------------------
# Actions an agent may send to the exchange
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlaceOrder:
    side: Side
    price: int | None  # None => market order (IOC sweeping)
    qty: int
    tif: TimeInForce = TimeInForce.GTC
    post_only: bool = False
    client_tag: str = ""


@dataclass(frozen=True, slots=True)
class CancelOrder:
    order_id: int


@dataclass(frozen=True, slots=True)
class CancelAll:
    pass


Action = PlaceOrder | CancelOrder | CancelAll


# --------------------------------------------------------------------------
# Observation: the ONLY thing an agent receives. It deliberately contains no
# hidden state (fundamental value, counterparty identities, trader types).
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Observation:
    t: int
    best_bid: int | None
    best_ask: int | None
    bids: tuple[tuple[int, int], ...]  # (price, aggregated qty), best first
    asks: tuple[tuple[int, int], ...]
    trades: tuple[TradePrint, ...]  # public tape since the last observation
    fills: tuple[OwnFill, ...]  # own executions since the last observation
    rejects: tuple[Reject, ...]
    open_orders: tuple[OpenOrderView, ...]
    position: int
    cash: int  # ticks * units (exact)
    fees_mticks: int  # cumulative fees paid (+) / rebates (-) in milli-ticks
    tick_size: float = 0.01
    max_order_size: int = 10_000
    max_messages_per_step: int = 1_000

    @property
    def mid2(self) -> int | None:
        """Twice the mid price (integer, exact)."""
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_bid + self.best_ask

    @property
    def mid(self) -> float | None:
        m2 = self.mid2
        return None if m2 is None else m2 / 2.0


@dataclass(slots=True)
class ExchangeConfig:
    tick_size: float = 0.01
    taker_fee_mticks: int = 0  # per unit, milli-ticks charged to takers
    maker_rebate_mticks: int = 0  # per unit, milli-ticks paid to makers
    max_order_size: int = 10_000
    max_messages_per_step: int = 1_000
    book_depth: int = 5  # levels published in observations
    self_trade_prevention: bool = True
    # Market-order protection (like CME protection points / LULD bands): a
    # market order becomes an IOC limit at reference +/- this many bps, where
    # reference = last trade price (else mid). None disables protection.
    market_protection_bps: float | None = 100.0
    extra: dict = field(default_factory=dict)
