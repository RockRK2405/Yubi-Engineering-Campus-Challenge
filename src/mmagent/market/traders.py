"""Exogenous (environment) order-flow generators, benign and adversarial.

Every trader is a regular exchange participant: it sends orders through the
same validated entry point as the agents, so all venue invariants (no
self-trade, conservation, rate limits) apply to it as well.

Benign / uninformed
* :class:`NoiseTrader`          - liquidity-motivated Poisson market orders
* :class:`BackgroundLiquidity`  - slow passive liquidity around a *lagged,
  noisy* belief of value (gives the book depth; is itself adversely selected)

Adversarial / toxic
* :class:`InformedTrader`       - knows the hidden value; trades only when a
  quote is mispriced by more than its edge (classic Glosten-Milgrom toxicity)
* :class:`LatencyArbitrageur`   - acts *before* market makers each step and
  picks off quotes left stale by jumps (stale-quote sniping)
* :class:`MomentumTrader`       - herding flow; creates autocorrelated signs
* :class:`Spoofer`              - posts large non-bona-fide depth to fake book
  imbalance, sells into anyone who leaned on it, then cancels
* :class:`PublicPredator`       - HFT-style taker using only public data,
  sweeps quotes that lag its microprice/flow forecast (tournament adversary)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.exchange import Exchange
from ..core.types import PlaceOrder, Side, TimeInForce


@dataclass(slots=True)
class MarketContext:
    """Full (privileged) state handed to *environment* traders only."""

    t: int
    value: float  # hidden fundamental V_t
    prev_value: float
    value_history: list[float]


class Trader:
    kind = "trader"
    fast = False  # fast traders act before market makers within a step

    def __init__(self, name: str, ex: Exchange, rng: np.random.Generator) -> None:
        self.name = name
        self.ex = ex
        self.rng = rng
        self.pid = ex.register(name, self.kind)

    def act(self, ctx: MarketContext) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    # helpers -------------------------------------------------------------
    def _geom_size(self, mean: float, cap: int) -> int:
        p = 1.0 / max(mean, 1.0)
        return int(min(cap, self.rng.geometric(p)))

    def _send(self, side: Side, price: int | None, qty: int, tif=TimeInForce.IOC, post_only=False) -> int | None:
        if qty <= 0:
            return None
        if price is not None and price <= 0:
            return None
        return self.ex.submit(self.pid, PlaceOrder(side, price, qty, tif, post_only))


class NoiseTrader(Trader):
    kind = "noise"

    def __init__(self, name, ex, rng, rate: float = 0.6, mean_size: float = 3.0, max_size: int = 25) -> None:
        super().__init__(name, ex, rng)
        self.rate, self.mean_size, self.max_size = rate, mean_size, max_size

    def act(self, ctx: MarketContext) -> None:
        n = self.rng.poisson(self.rate)
        for _ in range(n):
            side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            self._send(side, None, self._geom_size(self.mean_size, self.max_size))


class InformedTrader(Trader):
    kind = "informed"

    def __init__(self, name, ex, rng, rate=0.15, edge_ticks=1.5, mean_size=6.0, max_size=40, signal_noise=0.5):
        super().__init__(name, ex, rng)
        self.rate, self.edge, self.mean_size, self.max_size = rate, edge_ticks, mean_size, max_size
        self.signal_noise = signal_noise

    def act(self, ctx: MarketContext) -> None:
        n = self.rng.poisson(self.rate)
        for _ in range(n):
            signal = ctx.value + self.signal_noise * self.rng.standard_normal()
            ba, bb = self.ex.book.best_ask(), self.ex.book.best_bid()
            size = self._geom_size(self.mean_size, self.max_size)
            if ba is not None and ba < signal - self.edge:
                self._send(Side.BUY, int(math.floor(signal - self.edge)), size)
            elif bb is not None and bb > signal + self.edge:
                self._send(Side.SELL, int(math.ceil(signal + self.edge)), size)


class LatencyArbitrageur(Trader):
    kind = "sniper"
    fast = True

    def __init__(self, name, ex, rng, threshold_ticks=2.0, max_qty=30, prob=0.9):
        super().__init__(name, ex, rng)
        self.threshold, self.max_qty, self.prob = threshold_ticks, max_qty, prob

    def act(self, ctx: MarketContext) -> None:
        if self.rng.random() > self.prob:
            return
        v = ctx.value
        ba, bb = self.ex.book.best_ask(), self.ex.book.best_bid()
        if ba is not None and ba < v - self.threshold:
            self._send(Side.BUY, int(math.floor(v - self.threshold)), self.max_qty)
        if bb is not None and bb > v + self.threshold:
            self._send(Side.SELL, int(math.ceil(v + self.threshold)), self.max_qty)


class MomentumTrader(Trader):
    kind = "momentum"

    def __init__(self, name, ex, rng, rate=0.3, lookback=20, threshold_ticks=3.0, mean_size=4.0, max_size=30):
        super().__init__(name, ex, rng)
        self.rate, self.lookback, self.threshold = rate, lookback, threshold_ticks
        self.mean_size, self.max_size = mean_size, max_size
        self.mids: list[float] = []

    def act(self, ctx: MarketContext) -> None:
        m2 = self.ex.mid2()
        if m2 is not None:
            self.mids.append(m2 / 2)
        if len(self.mids) <= self.lookback:
            return
        self.mids = self.mids[-(self.lookback + 1) :]
        move = self.mids[-1] - self.mids[0]
        if abs(move) < self.threshold:
            return
        for _ in range(self.rng.poisson(self.rate)):
            side = Side.BUY if move > 0 else Side.SELL
            self._send(side, None, self._geom_size(self.mean_size, self.max_size))


class Spoofer(Trader):
    """Fake-imbalance manipulator.

    Cycle: (1) post ``spoof_qty`` several ticks behind the touch on side d,
    (2) next step trade *against* side d at market into anyone who skewed
    toward the fake pressure, (3) cancel the spoof. Repeats with random gaps.
    """

    kind = "spoofer"

    def __init__(self, name, ex, rng, period=25, spoof_qty=300, levels=3, attack_qty=15):
        super().__init__(name, ex, rng)
        self.period, self.spoof_qty, self.levels, self.attack_qty = period, spoof_qty, levels, attack_qty
        self.state = "idle"
        self.wait = int(rng.integers(1, period + 1))
        self.dir: Side = Side.BUY
        self.spoof_ids: list[int] = []

    def act(self, ctx: MarketContext) -> None:
        if self.state == "idle":
            self.wait -= 1
            if self.wait > 0:
                return
            bb, ba = self.ex.book.best_bid(), self.ex.book.best_ask()
            if bb is None or ba is None:
                self.wait = 1
                return
            self.dir = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            per = max(1, self.spoof_qty // self.levels)
            for k in range(1, self.levels + 1):
                px = bb - k if self.dir is Side.BUY else ba + k
                oid = self._send(self.dir, px, per, TimeInForce.GTC, post_only=True)
                if oid is not None:
                    self.spoof_ids.append(oid)
            self.state = "armed"
        elif self.state == "armed":
            # sell into bids lifted by the fake buy pressure (or vice-versa)
            self._send(self.dir.opposite, None, self.attack_qty)
            for oid in self.spoof_ids:
                if self.ex.book.get(oid) is not None:
                    self.ex.cancel(self.pid, oid)
            self.spoof_ids.clear()
            self.state = "idle"
            self.wait = int(self.rng.integers(self.period // 2 + 1, self.period + 1))


class BackgroundLiquidity(Trader):
    """Slow passive liquidity around a lagged, noisy belief of value."""

    kind = "background"

    def __init__(self, name, ex, rng, lag=15, belief_noise=1.0, orders_per_step=1.2, mean_offset=4.0,
                 mean_size=6.0, max_size=40, lifetime=60, max_live=120):
        super().__init__(name, ex, rng)
        self.lag, self.belief_noise = lag, belief_noise
        self.orders_per_step, self.mean_offset = orders_per_step, mean_offset
        self.mean_size, self.max_size = mean_size, max_size
        self.lifetime, self.max_live = lifetime, max_live
        self.live: list[tuple[int, int]] = []  # (expiry_t, order_id)

    def seed_book(self, ctx: MarketContext, n: int = 40) -> None:
        for _ in range(n):
            self._place(ctx)

    def _belief(self, ctx: MarketContext) -> float:
        hist = ctx.value_history
        idx = max(0, len(hist) - 1 - self.lag)
        return hist[idx] + self.belief_noise * self.rng.standard_normal()

    def _place(self, ctx: MarketContext) -> None:
        b = self._belief(ctx)
        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        off = 1 + self.rng.geometric(1.0 / self.mean_offset)
        px = int(math.floor(b - off)) if side is Side.BUY else int(math.ceil(b + off))
        if self.ex.book.would_cross(side, px):
            return
        oid = self._send(side, px, self._geom_size(self.mean_size, self.max_size), TimeInForce.GTC, post_only=True)
        if oid is not None:
            life = int(self.lifetime * (0.5 + self.rng.random()))
            self.live.append((ctx.t + life, oid))

    def act(self, ctx: MarketContext) -> None:
        keep = []
        for exp, oid in self.live:
            if self.ex.book.get(oid) is None:
                continue
            if exp <= ctx.t:
                self.ex.cancel(self.pid, oid)
            else:
                keep.append((exp, oid))
        self.live = keep
        for _ in range(self.rng.poisson(self.orders_per_step)):
            if len(self.live) < self.max_live:
                self._place(ctx)


class PublicPredator(Trader):
    """Public-information HFT taker (no access to the hidden value).

    Forecast = microprice + k * signed-trade-flow EMA. When a resting quote is
    beyond the forecast by more than ``edge`` ticks it sweeps it. This is the
    adversary that punishes market makers who move their quotes too slowly.
    """

    kind = "predator"
    fast = False

    def __init__(self, name, ex, rng, edge_ticks=1.0, flow_k=1.5, max_qty=20, alpha=0.3):
        super().__init__(name, ex, rng)
        self.edge, self.flow_k, self.max_qty, self.alpha = edge_ticks, flow_k, max_qty, alpha
        self.flow = 0.0
        self.cursor = 0

    def act(self, ctx: MarketContext) -> None:
        tape = self.ex.tape
        signed = sum(int(tp.aggressor_side) * tp.qty for tp in tape[self.cursor :])
        self.cursor = len(tape)
        self.flow = (1 - self.alpha) * self.flow + self.alpha * math.tanh(signed / 20.0)
        bids = self.ex.book.depth(Side.BUY, 1)
        asks = self.ex.book.depth(Side.SELL, 1)
        if not bids or not asks:
            return
        (bb, bq), (ba, aq) = bids[0], asks[0]
        micro = (bb * aq + ba * bq) / (aq + bq)
        fcst = micro + self.flow_k * self.flow
        if ba < fcst - self.edge:
            self._send(Side.BUY, ba, self.max_qty)
        elif bb > fcst + self.edge:
            self._send(Side.SELL, bb, self.max_qty)
