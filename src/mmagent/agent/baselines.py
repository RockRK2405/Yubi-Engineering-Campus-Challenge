"""Reference strategies used as benchmarks and tournament opponents.

They share the same hard inventory cap as the adaptive agent (via the same
:class:`PreTradeGate`) so comparisons isolate *quoting intelligence*, not
risk limits.
"""

from __future__ import annotations

import math

from ..core.types import Action, Observation, Side
from .base import AgentContext, BaseStrategy
from .execution import ExecutionManager, external_touch
from .pricing import QuotePlan
from .risk import PreTradeGate, RiskLimits, RiskMode
from .signals import EWMA


class _GatedBase(BaseStrategy):
    def __init__(self, size: int = 5, limits: RiskLimits | None = None) -> None:
        self.size = size
        self.limits = limits or RiskLimits()
        self.gate = PreTradeGate(self.limits)
        self.exec = ExecutionManager(tolerance=0)
        self.last_mid: float | None = None

    def _mid(self, obs: Observation) -> float | None:
        bb, ba = external_touch(obs)  # never price off our own quotes
        if bb is not None and ba is not None:
            self.last_mid = (bb + ba) / 2.0
        return self.last_mid

    def _sizes(self, position: int) -> tuple[int, int]:
        lim = self.limits.soft_position
        return (0 if position >= lim else self.size), (0 if position <= -lim else self.size)

    def _emit(self, plan: QuotePlan | None, obs: Observation, mid: float | None, sigma: float = 1.0) -> list[Action]:
        actions = self.exec.reconcile(plan, obs)
        safe, _ = self.gate.filter(actions, obs, mid, sigma, RiskMode.NORMAL)
        return safe


class FixedSpreadMM(_GatedBase):
    """Symmetric quotes at mid +/- k ticks; no skew, no toxicity awareness."""

    name = "fixed_spread"

    def __init__(self, half_spread: int = 2, size: int = 5, limits: RiskLimits | None = None) -> None:
        super().__init__(size, limits)
        self.h = half_spread

    def on_step(self, obs: Observation) -> list[Action]:
        mid = self._mid(obs)
        if mid is None:
            return []
        bs, as_ = self._sizes(obs.position)
        plan = QuotePlan(mid, mid, self.h, math.floor(mid - self.h), math.ceil(mid + self.h), bs, as_)
        return self._emit(plan, obs, mid)


class AvellanedaStoikovMM(_GatedBase):
    """Textbook finite-horizon Avellaneda-Stoikov (2008) with online sigma.

        r = s - q * gamma * sigma^2 * (T - t)
        spread = gamma * sigma^2 * (T - t) + (2/gamma) ln(1 + gamma/kappa)
    """

    name = "avellaneda_stoikov"

    def __init__(self, gamma: float = 0.0004, kappa: float = 0.8, size: int = 5,
                 limits: RiskLimits | None = None) -> None:
        super().__init__(size, limits)
        self.gamma, self.kappa = gamma, kappa
        self.var = EWMA(100, 1.0)
        self.prev: float | None = None
        self.T = 1

    def on_start(self, ctx: AgentContext) -> None:
        super().on_start(ctx)
        self.T = ctx.steps

    def on_step(self, obs: Observation) -> list[Action]:
        mid = self._mid(obs)
        if mid is None:
            return []
        if self.prev is not None:
            self.var.update((mid - self.prev) ** 2)
        self.prev = mid
        s2 = max(self.var.value, 0.01)
        tau = max(self.T - obs.t, 1)
        q = obs.position / self.size
        g = self.gamma
        r = mid - q * g * s2 * tau
        spread = g * s2 * tau + (2.0 / g) * math.log1p(g / self.kappa)
        half = max(0.5, min(spread / 2.0, 50.0))
        bs, as_ = self._sizes(obs.position)
        plan = QuotePlan(mid, r, half, math.floor(r - half), math.ceil(r + half), bs, as_)
        return self._emit(plan, obs, mid, math.sqrt(s2))


class PennyJumperMM(_GatedBase):
    """Queue-jumper: improves the touch by one tick whenever spread >= 3."""

    name = "penny_jumper"

    def on_step(self, obs: Observation) -> list[Action]:
        mid = self._mid(obs)
        bb, ba = external_touch(obs)
        if bb is None or ba is None or mid is None:
            return []
        if ba - bb >= 3:
            bid, ask = bb + 1, ba - 1
        else:
            bid, ask = bb, ba
        if bid >= ask:
            bid, ask = math.floor(mid - 0.5), math.ceil(mid + 0.5)
        bs, as_ = self._sizes(obs.position)
        # crude inventory control: stop the increasing side beyond half the cap
        if obs.position > self.limits.max_position // 2:
            bs = 0
        if obs.position < -self.limits.max_position // 2:
            as_ = 0
        return self._emit(QuotePlan(mid, mid, (ask - bid) / 2, bid, ask, bs, as_), obs, mid)


class NullAgent(BaseStrategy):
    """Does nothing; useful for testing the environment."""

    name = "null"

    def on_step(self, obs: Observation) -> list[Action]:
        return []


def make_strategy(kind: str, name: str | None = None):
    from .adaptive_mm import AdaptiveMarketMaker, AgentConfig

    kind = kind.lower()
    if kind == "adaptive":
        return AdaptiveMarketMaker(name=name or "adaptive")
    if kind == "adaptive_no_meta":
        return AdaptiveMarketMaker(AgentConfig(use_meta=False), name=name or kind)
    if kind == "adaptive_no_tox":
        return AdaptiveMarketMaker(AgentConfig(use_toxicity=False, use_circuit_breaker=False), name=name or kind)
    if kind == "glft_plain":
        return AdaptiveMarketMaker(AgentConfig(use_meta=False, use_toxicity=False, use_alpha=False,
                                               use_circuit_breaker=False), name=name or kind)
    if kind == "fixed_spread":
        return FixedSpreadMM()
    if kind == "avellaneda_stoikov":
        return AvellanedaStoikovMM()
    if kind == "penny_jumper":
        return PennyJumperMM()
    if kind == "null":
        return NullAgent()
    raise KeyError(f"unknown strategy {kind!r}")


STRATEGIES = ("adaptive", "adaptive_no_meta", "adaptive_no_tox", "glft_plain", "fixed_spread",
              "avellaneda_stoikov", "penny_jumper")

