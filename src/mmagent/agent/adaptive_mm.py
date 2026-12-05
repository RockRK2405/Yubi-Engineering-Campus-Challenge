"""AdaptiveMarketMaker: the agentic perceive -> decide -> guard -> act loop.

    Observation
        |
    [1 Perception]   SignalEngine (vol, A, kappa, OFI, spoof-discounted imbalance, VPIN)
        |            ToxicityDetector (markouts per side + ex-ante flow toxicity)
    [2 Meta-control] EXP3 bandit picks a quoting profile per epoch
        |
    [3 Planning]     GLFT pricer -> two-sided QuotePlan (+ circuit breaker on shocks)
        |
    [4 Risk]         RiskManager modes (NORMAL / REDUCE_ONLY / HALTED, kill switch)
        |            + inventory unwind IOCs
    [5 Execution]    ExecutionManager diff (queue-priority preserving)
        |
    [6 Guard]        PreTradeGate - final, independent invariant enforcement
        |
    Actions          (+ bounded decision journal for explainability)

Each stage is a separately unit-tested component with a narrow interface,
so any one can be swapped (e.g. an ML toxicity model) without touching the
safety guarantees of the gate.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from ..core.types import Action, CancelAll, Observation
from .base import AgentContext, BaseStrategy
from .execution import ExecutionManager
from .meta import DEFAULT_PROFILES, Exp3MetaController
from .pricing import GLFTPricer, Profile
from .risk import PreTradeGate, RiskLimits, RiskManager, RiskMode, price_band
from .signals import SignalEngine
from .toxicity import ToxicityDetector


@dataclass(slots=True)
class AgentConfig:
    base_size: int = 5
    limits: RiskLimits = field(default_factory=RiskLimits)
    use_meta: bool = True
    use_toxicity: bool = True
    use_alpha: bool = True
    use_circuit_breaker: bool = True
    shock_cooldown: int = 3
    markout_horizon: int = 20
    meta_epoch: int = 50
    profiles: tuple[Profile, ...] = DEFAULT_PROFILES
    default_profile: int = 1
    journal_size: int = 200
    telemetry: bool = False  # record per-step internals for dashboards


class AdaptiveMarketMaker(BaseStrategy):
    name = "adaptive"

    def __init__(self, config: AgentConfig | None = None, name: str = "adaptive") -> None:
        self.cfg = config or AgentConfig()
        self.name = name
        self._build(seed=0)

    def _build(self, seed: int) -> None:
        c = self.cfg
        self.signals = SignalEngine()
        self.tox = ToxicityDetector(horizon=c.markout_horizon)
        self.pricer = GLFTPricer(base_size=c.base_size,
                                 alpha_flow=0.6 if c.use_alpha else 0.0,
                                 alpha_book=0.4 if c.use_alpha else 0.0)
        self.risk = RiskManager(c.limits)
        self.gate = PreTradeGate(c.limits)
        self.exec = ExecutionManager()
        self.meta = Exp3MetaController(c.profiles, epoch=c.meta_epoch, seed=seed, enabled=c.use_meta,
                                       default=c.default_profile)
        self.cooldown_until = -1
        self.journal: deque[tuple[int, str]] = deque(maxlen=c.journal_size)
        self.mode_counts: Counter[str] = Counter()
        self.tox_sum = 0.0
        self.steps = 0
        self.quoting_steps = 0
        self.gate_violations = 0
        self.last_profile = ""
        self.last_tox = None
        self.telemetry: dict[str, list] = {"t": [], "tox": [], "half_spread": [], "profile": [], "mode": [],
                                           "sigma": []}

    def on_start(self, ctx: AgentContext) -> None:
        super().on_start(ctx)
        self._build(seed=ctx.seed)

    # ------------------------------------------------------------------ loop
    def on_step(self, obs: Observation) -> list[Action]:
        self.steps += 1
        # 1. perception
        st = self.signals.update(obs)
        tox = self.tox.on_step(obs.t, obs.fills, st)
        if not self.cfg.use_toxicity:
            tox.score = tox.bid_side = tox.ask_side = 0.0
        self.last_tox = tox
        self.tox_sum += tox.score

        # 2. risk assessment (mode transitions, kill switch)
        mode = self.risk.assess(obs, st)
        self.mode_counts[mode.value] += 1
        if mode is RiskMode.HALTED and obs.open_orders:
            if not self.journal or self.journal[-1][1] != "halted: pull all quotes":
                self.journal.append((obs.t, "halted: pull all quotes"))

        # 3. meta-control
        profile = self.meta.step(obs.t, self.risk.s.equity, obs.position, st.sigma)
        if profile.name != self.last_profile:
            self.journal.append((obs.t, f"profile -> {profile.name}"))
            self.last_profile = profile.name

        # 4. planning (with circuit breaker on detected jumps)
        if self.cfg.use_circuit_breaker and st.shock:
            self.cooldown_until = obs.t + self.cfg.shock_cooldown
            self.journal.append((obs.t, f"shock: mid jump > {self.signals.shock_z} sigma, pull quotes"))
        plan = None
        if obs.t > self.cooldown_until:
            plan = self.pricer.quote(st, obs.position, self.cfg.limits.max_position, tox, profile)
        plan = self.risk.shape(plan, obs.position)
        if plan is not None and st.mid is not None:
            # a side the model wants beyond the fat-finger band is withdrawn here,
            # so any order the independent gate still blocks signals a real bug
            band = price_band(self.cfg.limits, st.mid, st.sigma)
            if plan.bid_px is not None and st.mid - plan.bid_px > band:
                plan.bid_size = 0
            if plan.ask_px is not None and plan.ask_px - st.mid > band:
                plan.ask_size = 0

        # 5. execution diff (+ unwind IOCs)
        if plan is None and mode is not RiskMode.HALTED and obs.open_orders and obs.t <= self.cooldown_until:
            actions: list[Action] = [CancelAll()]
        else:
            actions = self.exec.reconcile(plan, obs)
        actions += self.risk.unwind_orders(obs, st)

        # 6. independent pre-trade gate
        safe, viol = self.gate.filter(actions, obs, st.mid, st.sigma, mode)
        self.gate_violations += viol
        if plan is not None and (plan.bid_size > 0 or plan.ask_size > 0):
            self.quoting_steps += 1
        if self.cfg.telemetry:
            tel = self.telemetry
            tel["t"].append(obs.t)
            tel["tox"].append(round(tox.score, 4))
            tel["half_spread"].append(round(plan.half_spread, 3) if plan is not None else None)
            tel["profile"].append(self.meta.arm)
            tel["mode"].append(mode.value)
            tel["sigma"].append(round(st.sigma, 4))
        return safe

    # ----------------------------------------------------------- reporting
    def diagnostics(self) -> dict:
        n = max(self.steps, 1)
        return {
            "profile_usage": self.meta.usage(),
            "mode_share": {k: v / n for k, v in self.mode_counts.items()},
            "avg_toxicity": self.tox_sum / n,
            "quote_uptime": self.quoting_steps / n,
            "kill_switch_events": self.risk.s.kills,
            "risk_events": list(self.risk.s.events[-20:]),
            "gate_violations_blocked": self.gate_violations,
            "journal": list(self.journal)[-40:],
            "final_sigma": self.signals.state.sigma if self.signals.state else None,
            "final_kappa": self.signals.state.kappa if self.signals.state else None,
            "final_trade_rate": self.signals.state.trade_rate if self.signals.state else None,
            "telemetry": self.telemetry if self.cfg.telemetry else None,
        }
