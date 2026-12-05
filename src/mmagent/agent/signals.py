"""Perception layer: online, O(1)-per-update market state estimators.

Everything here consumes only public data (book + anonymous tape) and the
agent's own fills. All estimators are numerically guarded (no NaN/inf can
propagate into pricing) and bounded in memory.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from ..core.types import Observation, Side


def external_book(obs: Observation) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Book levels with our own resting quantity removed.

    Pricing off a book that contains our own quotes is a feedback loop: in a
    thin market we become the mid, our quote changes look like volatility,
    which widens our quotes, which moves "the mid" further. Every signal is
    therefore computed on the *external* book only.
    """
    own: dict[tuple[Side, int], int] = {}
    for o in obs.open_orders:
        own[(o.side, o.price)] = own.get((o.side, o.price), 0) + o.remaining
    bids = tuple((p, q - own.get((Side.BUY, p), 0)) for p, q in obs.bids if q - own.get((Side.BUY, p), 0) > 0)
    asks = tuple((p, q - own.get((Side.SELL, p), 0)) for p, q in obs.asks if q - own.get((Side.SELL, p), 0) > 0)
    return bids, asks


def clamp(x: float, lo: float, hi: float) -> float:
    if x != x:  # NaN guard
        return lo
    return lo if x < lo else hi if x > hi else x


class EWMA:
    __slots__ = ("alpha", "value", "n")

    def __init__(self, halflife: float, init: float = 0.0) -> None:
        self.alpha = 1.0 - math.exp(math.log(0.5) / max(halflife, 1e-9))
        self.value = init
        self.n = 0

    def update(self, x: float) -> float:
        if x == x and abs(x) != math.inf:
            self.value += self.alpha * (x - self.value)
            self.n += 1
        return self.value


@dataclass(slots=True)
class MarketState:
    """Snapshot produced by the perception layer for the pricing layer."""

    t: int
    mid: float | None  # last valid mid (held through one-sided books)
    microprice: float | None
    spread: float | None
    sigma: float  # per-step vol in ticks (blend of fast/slow)
    sigma_fast: float
    sigma_slow: float
    shock: bool  # jump detected this step
    trade_rate: float  # A: market-order arrivals per step
    kappa: float  # order-book depth decay of fills (1/ticks)
    flow_imbalance: float  # signed aggressor volume imbalance in [-1, 1]
    book_imbalance: float  # level-1 imbalance in [-1, 1], spoof-discounted
    flicker: float  # fraction of touch depth that vanished without trading
    vpin: float  # volume-synchronised probability of informed trading [0, 1]
    stale_steps: int  # steps since a two-sided book was seen
    vol_ratio: float  # sigma_fast / sigma_slow (regime-change indicator)


class VPIN:
    """Easley-Lopez de Prado-O'Hara VPIN on fixed-volume buckets using the
    exchange's exact aggressor flags (no bulk-classification needed)."""

    def __init__(self, bucket_volume: int = 50, n_buckets: int = 20) -> None:
        self.bucket_volume = bucket_volume
        self.buckets: deque[float] = deque(maxlen=n_buckets)
        self.buy = 0
        self.sell = 0

    def update(self, side: Side, qty: int) -> None:
        while qty > 0:
            room = self.bucket_volume - self.buy - self.sell
            q = min(room, qty)
            if side is Side.BUY:
                self.buy += q
            else:
                self.sell += q
            qty -= q
            if self.buy + self.sell >= self.bucket_volume:
                self.buckets.append(abs(self.buy - self.sell) / self.bucket_volume)
                self.buy = self.sell = 0

    @property
    def value(self) -> float:
        if not self.buckets:
            return 0.0
        return sum(self.buckets) / len(self.buckets)


class SignalEngine:
    def __init__(self, vol_fast_hl: float = 10, vol_slow_hl: float = 150, flow_hl: float = 8,
                 intensity_hl: float = 100, init_sigma: float = 1.0, shock_z: float = 5.0) -> None:
        self.var_fast = EWMA(vol_fast_hl, init_sigma**2)
        self.var_slow = EWMA(vol_slow_hl, init_sigma**2)
        self.flow_signed = EWMA(flow_hl)
        self.flow_total = EWMA(flow_hl)
        self.trade_rate = EWMA(intensity_hl, 0.5)
        self.depth_mean = EWMA(intensity_hl, 2.0)  # mean execution depth (ticks)
        self.flicker = EWMA(flow_hl, 0.0)
        self.vpin = VPIN()
        self.shock_z = shock_z
        self.last_mid: float | None = None
        self.prev_mid_for_vol: float | None = None
        self.stale = 0
        self.prev_touch: tuple[int, int, int, int] | None = None  # bb,bq,ba,aq
        self.state: MarketState | None = None

    @staticmethod
    def _imbalance(bids, asks) -> float:
        if not bids or not asks:
            return 0.0
        bq, aq = bids[0][1], asks[0][1]
        return (bq - aq) / (bq + aq)

    def _update_flicker(self, obs: Observation, bids, asks) -> None:
        """Share of touch liquidity that disappeared *without* trading.

        Spoofers and quote-stuffers add then cancel large size; a high
        flicker rate means book imbalance is not credible.
        """
        if not bids or not asks:
            return
        cur = (bids[0][0], bids[0][1], asks[0][0], asks[0][1])
        if self.prev_touch is not None:
            pbb, pbq, pba, paq = self.prev_touch
            traded = sum(tp.qty for tp in obs.trades)
            vanished = 0
            if cur[0] == pbb and cur[1] < pbq:
                vanished += pbq - cur[1]
            if cur[2] == pba and cur[3] < paq:
                vanished += paq - cur[3]
            # deep (non-touch) depth swings are the classic layering footprint
            deep = sum(q for _, q in bids[1:]) + sum(q for _, q in asks[1:])
            unexplained = max(0, vanished - traded)
            denom = max(1, pbq + paq)
            self.flicker.update(min(1.0, unexplained / denom + (0.0 if deep < 4 * denom else 0.25)))
        self.prev_touch = cur

    def update(self, obs: Observation) -> MarketState:
        bids, asks = external_book(obs)
        micro = None
        spread = None
        two_sided = bool(bids) and bool(asks)
        if two_sided:
            self.stale = 0
            (bb, bq), (ba, aq) = bids[0], asks[0]
            mid = (bb + ba) / 2.0
            micro = (bb * aq + ba * bq) / (aq + bq)
            spread = float(ba - bb)
        else:
            self.stale += 1
            mid = self.last_mid
            if obs.trades:  # one-sided/empty book: last print is the best anchor
                mid = float(obs.trades[-1].price)
            if mid is not None:  # stay consistent with whichever side exists
                if asks:
                    mid = min(mid, asks[0][0] - 0.5)
                if bids:
                    mid = max(mid, bids[0][0] + 0.5)

        # --- volatility (fast/slow EWMA of squared mid changes, winsorised);
        # only genuine two-sided external mids feed the estimator.
        shock = False
        if two_sided and self.prev_mid_for_vol is not None:
            d = mid - self.prev_mid_for_vol
            slow_sd = math.sqrt(max(self.var_slow.value, 1e-6))
            if abs(d) > self.shock_z * max(slow_sd, 0.5):
                shock = True
            self.var_fast.update(d * d)
            # winsorise for the slow estimator so one jump cannot dominate it
            w = clamp(d, -self.shock_z * slow_sd, self.shock_z * slow_sd)
            self.var_slow.update(w * w)
        if two_sided:
            self.prev_mid_for_vol = mid

        # --- trade intensity, execution depth (kappa), flow imbalance, VPIN
        n_trades = 0
        signed = 0
        total = 0
        ref = self.last_mid if self.last_mid is not None else mid
        for tp in obs.trades:
            n_trades += 1
            s = int(tp.aggressor_side)
            signed += s * tp.qty
            total += tp.qty
            self.vpin.update(tp.aggressor_side, tp.qty)
            if ref is not None:
                depth = max(0.0, s * (tp.price - ref))
                self.depth_mean.update(depth + 0.5)
        self.trade_rate.update(float(n_trades))
        self.flow_signed.update(float(signed))
        self.flow_total.update(float(total))
        self._update_flicker(obs, bids, asks)

        if mid is not None:
            self.last_mid = mid
        sf = math.sqrt(max(self.var_fast.value, 1e-8))
        ss = math.sqrt(max(self.var_slow.value, 1e-8))
        sigma = max(ss, 0.5 * (sf + ss))
        if mid is not None:  # a per-step sigma above 2% of price is a data error, not a regime
            sigma = min(sigma, 0.02 * abs(mid))
        flow_imb = clamp(self.flow_signed.value / max(self.flow_total.value, 1e-9), -1.0, 1.0)
        credibility = 1.0 - clamp(self.flicker.value, 0.0, 1.0)
        self.state = MarketState(
            t=obs.t,
            mid=mid,
            microprice=micro,
            spread=spread,
            sigma=clamp(sigma, 0.05, 1e6),
            sigma_fast=sf,
            sigma_slow=ss,
            shock=shock,
            trade_rate=clamp(self.trade_rate.value, 0.01, 1e4),
            kappa=clamp(1.0 / max(self.depth_mean.value, 1e-6), 0.02, 5.0),
            flow_imbalance=flow_imb,
            book_imbalance=self._imbalance(bids, asks) * credibility,
            flicker=self.flicker.value,
            vpin=self.vpin.value,
            stale_steps=self.stale,
            vol_ratio=clamp(sf / max(ss, 1e-9), 0.0, 100.0),
        )
        return self.state
