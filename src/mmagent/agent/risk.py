"""Risk layer: stateful risk modes + an independent pre-trade gate.

Defence in depth: the pricing model *tries* to keep inventory small, but the
guarantees below hold **regardless of what pricing/meta-control decide**:

Invariants enforced by :class:`PreTradeGate` (last code to touch an order):
  I1  worst-case |position| <= max_position: for every order sent,
      position + all live bids (+ new bid) <= max_position, and symmetric for
      asks, assuming every resting order fills.
  I2  passive quotes are post-only (we never accidentally take liquidity).
  I3  own bid < own ask at all times (no self-crossing / wash risk).
  I4  every price is within a volatility band of the reference mid (fat-finger
      guard) and > 0; every size is in [1, max_order_size].
  I5  taker (IOC) orders may only *reduce* |position| and never flip its sign.
  I6  per-step message budget respected (never trip the venue rate limit).
  I7  in HALTED mode no risk-increasing order is ever sent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from ..core.types import Action, CancelAll, CancelOrder, Observation, PlaceOrder, Side, TimeInForce
from .pricing import QuotePlan
from .signals import MarketState


class RiskMode(Enum):
    NORMAL = "NORMAL"
    REDUCE_ONLY = "REDUCE_ONLY"
    HALTED = "HALTED"


@dataclass(slots=True)
class RiskLimits:
    max_position: int = 100
    soft_position: int = 70  # beyond this, stop adding on the increasing side
    unwind_position: int = 90  # beyond this, actively unwind with IOC orders
    max_order_size: int = 25
    price_band_sigmas: float = 40.0
    price_band_min_ticks: int = 25
    price_band_max_frac: float = 0.03  # band never wider than 3% of the reference price
    dd_sigma_units: float = 30.0  # drawdown limit = this * sigma_slow * max_position
    dd_floor: float = 1500.0  # ...but never below this (ticks*units)
    max_drawdown_abs: float | None = None  # optional hard $-style ceiling (ticks*units)
    reduce_only_frac: float = 0.6  # REDUCE_ONLY beyond this fraction of the limit
    halt_cooldown: int = 250
    max_kills: int = 3
    max_messages_per_step: int = 40


def price_band(lim: RiskLimits, ref_mid: float | None, sigma: float) -> float:
    """Max allowed |price - ref_mid| (shared by planner and gate)."""
    band = max(lim.price_band_min_ticks, lim.price_band_sigmas * max(sigma, 0.5))
    if ref_mid is not None:
        band = min(band, max(lim.price_band_min_ticks, lim.price_band_max_frac * ref_mid))
    return band


@dataclass(slots=True)
class RiskState:
    mode: RiskMode = RiskMode.NORMAL
    peak_equity: float = 0.0
    equity: float = 0.0
    drawdown: float = 0.0
    dd_limit: float = 0.0
    halted_until: int = -1
    kills: int = 0
    permanently_halted: bool = False
    gate_violations: int = 0
    events: list[tuple[int, str]] = field(default_factory=list)


class RiskManager:
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.lim = limits or RiskLimits()
        self.s = RiskState()
        self._peak_sigma = 1.0

    def equity(self, obs: Observation, mid: float | None) -> float:
        mark = mid if mid is not None else 0.0
        return obs.cash + obs.position * mark - obs.fees_mticks / 1000.0

    def assess(self, obs: Observation, st: MarketState) -> RiskMode:
        s, lim = self.s, self.lim
        if st.mid is None:
            return s.mode
        eq = self.equity(obs, st.mid)
        s.equity = eq
        if eq > s.peak_equity:
            s.peak_equity = eq
            self._peak_sigma = max(st.sigma_slow, 0.25)
        s.drawdown = s.peak_equity - eq
        limit = max(lim.dd_floor, lim.dd_sigma_units * self._peak_sigma * lim.max_position)
        if lim.max_drawdown_abs is not None:
            limit = min(limit, lim.max_drawdown_abs)
        s.dd_limit = limit

        if s.permanently_halted:
            s.mode = RiskMode.HALTED
            return s.mode
        if s.mode is RiskMode.HALTED:
            if obs.t >= s.halted_until and obs.position == 0:
                s.mode = RiskMode.NORMAL
                s.peak_equity = eq  # re-anchor the drawdown clock after cooldown
                s.events.append((obs.t, "resume"))
            return s.mode
        if s.drawdown >= limit:
            s.kills += 1
            s.mode = RiskMode.HALTED
            s.halted_until = obs.t + lim.halt_cooldown
            s.events.append((obs.t, f"KILL drawdown={s.drawdown:.0f} limit={limit:.0f}"))
            if s.kills >= lim.max_kills:
                s.permanently_halted = True
                s.events.append((obs.t, "permanent halt"))
            return s.mode
        new = RiskMode.REDUCE_ONLY if s.drawdown >= lim.reduce_only_frac * limit else RiskMode.NORMAL
        if new is not s.mode:
            s.events.append((obs.t, new.value))
        s.mode = new
        return s.mode

    def shape(self, plan: QuotePlan | None, position: int) -> QuotePlan | None:
        """Apply mode and soft inventory limits to the desired quotes."""
        if plan is None:
            return None
        mode, lim = self.s.mode, self.lim
        if mode is RiskMode.HALTED:
            plan.bid_size = plan.ask_size = 0
            plan.reason = "halted"
            return plan
        if mode is RiskMode.REDUCE_ONLY:
            if position >= 0:
                plan.bid_size = 0
            if position <= 0:
                plan.ask_size = 0
            plan.reason = "reduce-only"
        if position >= lim.soft_position:
            plan.bid_size = 0
        if position <= -lim.soft_position:
            plan.ask_size = 0
        return plan

    def unwind_orders(self, obs: Observation, st: MarketState) -> list[PlaceOrder]:
        """IOC orders that reduce inventory when halted or beyond unwind level."""
        q = obs.position
        if q == 0 or st.mid is None:
            return []
        lim = self.lim
        target = 0 if self.s.mode is RiskMode.HALTED else (lim.soft_position if abs(q) > lim.unwind_position else None)
        if target is None:
            return []
        qty = min(abs(q) - target, lim.max_order_size)
        if qty <= 0:
            return []
        # pay at most a few sigma through the mid: never sweep an empty book
        slip = max(2.0, 3.0 * st.sigma) + (st.spread or 2.0) / 2
        slip = min(slip, 0.95 * price_band(lim, st.mid, st.sigma))  # stay inside the gate's band
        if q > 0:
            return [PlaceOrder(Side.SELL, max(1, math.floor(st.mid - slip)), qty, TimeInForce.IOC, False, "unwind")]
        return [PlaceOrder(Side.BUY, math.ceil(st.mid + slip), qty, TimeInForce.IOC, False, "unwind")]


class PreTradeGate:
    """Stateless final filter over an action batch. See module invariants."""

    def __init__(self, limits: RiskLimits) -> None:
        self.lim = limits

    def filter(self, actions: list[Action], obs: Observation, ref_mid: float | None, sigma: float,
               mode: RiskMode) -> tuple[list[Action], int]:
        lim = self.lim
        live: dict[int, tuple[Side, int, int]] = {o.order_id: (o.side, o.price, o.remaining) for o in obs.open_orders}
        out: list[Action] = []
        violations = 0
        budget = min(lim.max_messages_per_step, obs.max_messages_per_step)
        max_size = min(lim.max_order_size, obs.max_order_size)
        band = price_band(lim, ref_mid, sigma)
        # IOC orders may or may not fill, so track the position *interval* the
        # batch can produce and check each later order against its worst end.
        pos_lo = pos_hi = obs.position
        for a in actions:
            if len(out) >= budget:
                violations += 1
                break
            if isinstance(a, CancelAll):
                live.clear()
                out.append(a)
                continue
            if isinstance(a, CancelOrder):
                if a.order_id in live:
                    live.pop(a.order_id)
                    out.append(a)
                continue
            assert isinstance(a, PlaceOrder)
            qty = min(a.qty, max_size)
            if qty <= 0 or a.price is None or a.price <= 0:
                violations += 1
                continue
            if ref_mid is not None and abs(a.price - ref_mid) > band:
                violations += 1  # I4 fat-finger
                continue
            long_exp = pos_hi + sum(r for s, _, r in live.values() if s is Side.BUY)
            short_exp = pos_lo - sum(r for s, _, r in live.values() if s is Side.SELL)
            if a.tif is TimeInForce.IOC:
                # I5: taker orders must strictly reduce |position| without flipping,
                # even if every earlier IOC in this batch fills completely.
                if a.side is Side.BUY and pos_hi < 0:
                    qty = min(qty, -pos_hi, lim.max_position - long_exp)
                elif a.side is Side.SELL and pos_lo > 0:
                    qty = min(qty, pos_lo, lim.max_position + short_exp)
                else:
                    violations += 1
                    continue
                if qty <= 0:
                    violations += 1
                    continue
                out.append(PlaceOrder(a.side, a.price, qty, TimeInForce.IOC, False, a.client_tag))
                if a.side is Side.BUY:
                    pos_hi += qty
                else:
                    pos_lo -= qty
                continue
            if mode is RiskMode.HALTED:
                violations += 1  # I7
                continue
            # passive quote: I1 worst-case exposure clipping
            if a.side is Side.BUY:
                qty = min(qty, lim.max_position - long_exp)
                own_asks = [p for s, p, _ in live.values() if s is Side.SELL]
                if own_asks and a.price >= min(own_asks):
                    violations += 1  # I3
                    continue
            else:
                qty = min(qty, lim.max_position + short_exp)
                own_bids = [p for s, p, _ in live.values() if s is Side.BUY]
                if own_bids and a.price <= max(own_bids):
                    violations += 1
                    continue
            if qty <= 0:
                continue
            order = PlaceOrder(a.side, a.price, qty, TimeInForce.GTC, True, a.client_tag)  # I2
            out.append(order)
            live[-len(out)] = (a.side, a.price, qty)  # pseudo-id for subsequent checks
        return out, violations
