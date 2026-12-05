"""Quote model: Gueant-Lehalle-Fernandez-Tapia (GLFT) closed form + overlays.

Base model (GLFT 2013, infinite-horizon asymptotics of the Avellaneda-Stoikov
HJB with fills arriving at intensity ``A exp(-kappa * delta)``):

    c1 = (1/gamma) ln(1 + gamma/kappa)
    c2 = sqrt( gamma / (2 A kappa) * (1 + gamma/kappa)^(1 + kappa/gamma) )
    delta_bid = c1 + sigma * c2 * (q + 1/2)
    delta_ask = c1 + sigma * c2 * (1/2 - q)

i.e. half-spread ``c1 + sigma*c2/2`` and a linear inventory skew
``-q * sigma * c2`` of the reservation price. Unlike textbook A-S there is no
terminal time, so quoting does not degenerate near an arbitrary horizon.
``A``, ``kappa`` and ``sigma`` are *estimated online* (see signals.py).

Adversarial overlays (each bounded, so no overlay can produce absurd quotes):
* toxicity widening:    h *= 1 + tox_mult * tox
* side-specific widening for the side being picked off
* short-term alpha:     centre shifted by flow/book imbalance (spoof-discounted)
  capped at a fraction of the half-spread
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .signals import MarketState, clamp
from .toxicity import ToxicityReport


@dataclass(frozen=True, slots=True)
class Profile:
    """Parameter set selected by the meta-controller."""

    name: str
    gamma: float = 0.05
    spread_mult: float = 1.0
    tox_mult: float = 2.0
    size_mult: float = 1.0


@dataclass(slots=True)
class QuotePlan:
    fair: float
    reservation: float
    half_spread: float
    bid_px: int | None
    ask_px: int | None
    bid_size: int
    ask_size: int
    reason: str = ""


def glft_coefficients(gamma: float, kappa: float, A: float) -> tuple[float, float]:
    gamma = max(gamma, 1e-6)
    kappa = max(kappa, 1e-6)
    A = max(A, 1e-6)
    ratio = gamma / kappa
    c1 = math.log1p(ratio) / gamma
    # (1+g/k)^(1+k/g) computed in log space: stable for k/g -> inf (-> e*(1+g/k))
    log_term = (1.0 + 1.0 / ratio) * math.log1p(ratio)
    c2 = math.sqrt(gamma / (2.0 * A * kappa) * math.exp(min(log_term, 50.0)))
    return c1, c2


class GLFTPricer:
    def __init__(self, base_size: int = 5, min_half_spread: float = 0.5, max_half_spread_sigmas: float = 25.0,
                 alpha_flow: float = 0.6, alpha_book: float = 0.4, alpha_cap: float = 0.6,
                 max_skew_mult: float = 3.0, tox_deadzone: float = 0.15,
                 side_pull: float = 0.8) -> None:
        self.tox_deadzone = tox_deadzone
        self.side_pull = side_pull
        self.base_size = base_size
        self.min_hs = min_half_spread
        self.max_hs_sig = max_half_spread_sigmas
        self.alpha_flow = alpha_flow
        self.alpha_book = alpha_book
        self.alpha_cap = alpha_cap
        self.max_skew_mult = max_skew_mult

    def quote(self, st: MarketState, position: int, max_position: int, tox: ToxicityReport,
              profile: Profile) -> QuotePlan | None:
        if st.mid is None:
            return None
        sigma = st.sigma
        q_lots = position / self.base_size
        c1, c2 = glft_coefficients(profile.gamma, st.kappa, st.trade_rate)
        half = (c1 + 0.5 * sigma * c2) * profile.spread_mult
        # dead-zone: baseline noise in the toxicity score (~0.1 in benign
        # markets) must not cost us queue position; only excess toxicity widens
        tox_eff = max(0.0, (tox.score - self.tox_deadzone) / (1.0 - self.tox_deadzone))
        half *= 1.0 + profile.tox_mult * tox_eff
        if st.stale_steps > 0:
            half *= 1.0 + min(st.stale_steps, 10) * 0.2
        half = clamp(half, self.min_hs, max(self.min_hs, self.max_hs_sig * max(sigma, 1.0)))

        # inventory skew (bounded so extreme q cannot push quotes through mid by miles)
        skew = clamp(q_lots * sigma * c2, -self.max_skew_mult * half, self.max_skew_mult * half)

        # short-term alpha: trade-flow imbalance + spoof-discounted book imbalance
        alpha = sigma * (self.alpha_flow * st.flow_imbalance + self.alpha_book * st.book_imbalance)
        alpha = clamp(alpha, -self.alpha_cap * half, self.alpha_cap * half)

        fair = st.mid + alpha
        r = fair - skew
        bid_extra = tox.bid_side * sigma * profile.tox_mult * 0.5
        ask_extra = tox.ask_side * sigma * profile.tox_mult * 0.5
        bid_px = math.floor(r - half - bid_extra)
        ask_px = math.ceil(r + half + ask_extra)
        if bid_px >= ask_px:  # cannot happen with half>0, kept as hard guarantee
            bid_px = ask_px - 1

        size = max(1, round(self.base_size * profile.size_mult * (1.0 - 0.6 * tox_eff)))
        # shrink the side that increases |inventory|; grow the reducing side a bit
        util = clamp(abs(position) / max(max_position, 1), 0.0, 1.0)
        inc = max(0, round(size * (1.0 - util) ** 1.5))
        dec = max(1, round(size * (1.0 + 0.5 * util)))
        bid_size, ask_size = (inc, dec) if position >= 0 else (dec, inc)
        if position == 0:
            bid_size = ask_size = size
        # fade the toxic side: when one side is being swept by informed flow,
        # stop providing liquidity to it rather than just repricing it
        if tox.bid_side >= self.side_pull and position >= 0:
            bid_size = 0
        if tox.ask_side >= self.side_pull and position <= 0:
            ask_size = 0
        return QuotePlan(fair, r, half, bid_px, ask_px, bid_size, ask_size)
