"""Strategy interface shared by the adaptive agent, baselines and adapters.

A strategy is a pure *observation -> actions* policy with private state. It
never touches the exchange directly, which keeps it transport-agnostic: the
same object runs in the simulator, in the tournament arena, or behind the
JSON-lines adapter connected to an external venue/gateway.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..core.types import Action, Observation


@dataclass(frozen=True, slots=True)
class AgentContext:
    """Static session information given once before trading starts."""

    name: str
    seed: int
    steps: int  # episode horizon (may be an estimate in live trading)
    tick_size: float = 0.01


@runtime_checkable
class Strategy(Protocol):
    name: str

    def on_start(self, ctx: AgentContext) -> None: ...

    def on_step(self, obs: Observation) -> list[Action]: ...

    def diagnostics(self) -> dict: ...


class BaseStrategy:
    """Convenience base with no-op hooks."""

    name = "base"

    def on_start(self, ctx: AgentContext) -> None:
        self.ctx = ctx

    def on_step(self, obs: Observation) -> list[Action]:  # pragma: no cover - interface
        raise NotImplementedError

    def diagnostics(self) -> dict:
        return {}
