"""Adverse-selection / toxic-flow detection.

Two complementary views:

* **Ex-post (markouts)** - for every own fill we measure, ``h`` steps later,
  ``m_h = side * (mid_{t+h} - fill_price)``. The instantaneous edge ``m_0``
  is the half-spread we captured; ``m_0 - m_h`` is the part the market took
  back: *realised adverse selection*. Tracked per side so we can widen
  asymmetrically (e.g. only our bids are being picked off in a sell-off).
* **Ex-ante (flow)** - VPIN, persistent signed flow imbalance and volatility
  regime ratio flag toxicity *before* we pay for it.

The components are fused with a noisy-OR, ``1 - prod(1 - w_i c_i)``, which is
monotone in every input and stays in ``[0, 1]`` - a bounded, explainable
score rather than an opaque model that could be gamed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..core.types import OwnFill
from .signals import EWMA, MarketState, clamp


@dataclass(slots=True)
class ToxicityReport:
    score: float  # overall [0, 1]
    bid_side: float  # extra toxicity of our bid fills (sellers informed) [0,1]
    ask_side: float  # extra toxicity of our ask fills (buyers informed) [0,1]
    adverse_ratio: float  # fraction of captured spread given back
    markout_ticks: float  # avg per-unit markout at horizon (ticks)
    components: dict[str, float]


class MarkoutTracker:
    """Per-unit markouts of own fills with *forgetting*.

    Evidence decays toward a neutral prior when no new fills are scored
    (half-life ``forget_hl`` steps). Without this the detector has an
    absorbing state: one bad markout -> wide quotes -> no fills -> the bad
    estimate is never refreshed -> quotes stay wide forever. Individual
    markouts are also winsorised at +/- ``clip_sigmas`` sigma so a single
    jump (handled separately by the circuit breaker) cannot dominate.
    """

    PRIOR_EDGE = 0.5

    def __init__(self, horizon: int = 20, halflife: float = 40.0, max_pending: int = 5000,
                 forget_hl: float = 150.0, clip_sigmas: float = 4.0) -> None:
        self.h = horizon
        self.pending: deque[tuple[int, int, int, int, float]] = deque(maxlen=max_pending)
        self.edge0 = EWMA(halflife, self.PRIOR_EDGE)  # captured edge per unit
        self.markout = EWMA(halflife, self.PRIOR_EDGE)  # edge after h steps per unit
        self.side_markout = {1: EWMA(halflife, 0.0), -1: EWMA(halflife, 0.0)}
        self.n_scored = 0
        self.n_eff = 0.0  # decaying effective sample size (confidence)
        self.forget = 0.5 ** (1.0 / forget_hl)
        self.clip = clip_sigmas

    def on_fills(self, fills: tuple[OwnFill, ...], mid: float | None) -> None:
        for f in fills:
            m0 = mid if mid is not None else float(f.price)
            self.pending.append((f.t, int(f.side), f.price, f.qty, m0))

    def _decay(self) -> None:
        k = self.forget
        self.n_eff *= k
        self.edge0.value = self.PRIOR_EDGE + (self.edge0.value - self.PRIOR_EDGE) * k
        self.markout.value = self.PRIOR_EDGE + (self.markout.value - self.PRIOR_EDGE) * k
        for e in self.side_markout.values():
            e.value *= k

    def update(self, t: int, mid: float | None, sigma: float = 1.0) -> None:
        self._decay()
        if mid is None:
            return
        lim = self.clip * max(sigma, 0.5)
        while self.pending and self.pending[0][0] + self.h <= t:
            ft, side, price, qty, m0 = self.pending.popleft()
            e0 = clamp(side * (m0 - price), -lim, lim)
            eh = clamp(side * (mid - price), -lim, lim)
            # qty-weighted: apply the update once per unit-chunk (bounded)
            for _ in range(min(qty, 5)):
                self.edge0.update(e0)
                self.markout.update(eh)
                self.side_markout[side].update(eh)
            self.n_scored += 1
            self.n_eff += 1.0


class ToxicityDetector:
    def __init__(self, horizon: int = 20) -> None:
        self.mk = MarkoutTracker(horizon=horizon)
        self.vpin_base = EWMA(500, 0.35)

    def on_step(self, t: int, fills: tuple[OwnFill, ...], st: MarketState) -> ToxicityReport:
        self.mk.on_fills(fills, st.mid)
        self.mk.update(t, st.mid, st.sigma)
        warm = min(1.0, self.mk.n_eff / 20.0)  # trust markouts only with recent evidence
        e0 = max(self.mk.edge0.value, 0.25)
        mko = self.mk.markout.value
        adverse_ratio = clamp((e0 - mko) / e0, 0.0, 5.0)
        sig = max(st.sigma, 0.25)

        c_markout = warm * clamp((adverse_ratio - 0.6) / 1.4, 0.0, 1.0)
        base = self.vpin_base.update(st.vpin)
        c_vpin = clamp((st.vpin - base) / 0.35, 0.0, 1.0)
        c_flow = clamp((abs(st.flow_imbalance) - 0.35) / 0.55, 0.0, 1.0)
        c_vol = clamp((st.vol_ratio - 1.3) / 1.7, 0.0, 1.0)
        c_shock = 1.0 if st.shock else 0.0
        comps = {"markout": c_markout, "vpin": c_vpin, "flow": c_flow, "vol": c_vol, "shock": c_shock}
        weights = {"markout": 0.8, "vpin": 0.5, "flow": 0.5, "vol": 0.6, "shock": 1.0}
        keep = 1.0
        for k, c in comps.items():
            keep *= 1.0 - weights[k] * c
        score = clamp(1.0 - keep, 0.0, 1.0)

        # per-side: negative markouts on our buys => bid side is toxic
        bid_tox = warm * clamp(-self.mk.side_markout[1].value / (2 * sig), 0.0, 1.0)
        ask_tox = warm * clamp(-self.mk.side_markout[-1].value / (2 * sig), 0.0, 1.0)
        # directional pressure makes the side being hit toxic ex-ante
        if st.flow_imbalance < 0:
            bid_tox = max(bid_tox, c_flow)
        elif st.flow_imbalance > 0:
            ask_tox = max(ask_tox, c_flow)
        return ToxicityReport(score, bid_tox, ask_tox, adverse_ratio, mko, comps)
