"""Scenario library + a randomized out-of-sample scenario generator.

Named scenarios cover the regimes we must survive. ``randomized(seed)``
samples every parameter from wide ranges so that evaluation also runs on
market conditions the agent was never tuned on (anti-overfitting control).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..core.types import ExchangeConfig
from .fundamental import FundamentalParams, Regime


@dataclass(slots=True)
class FlowParams:
    noise_rate: float = 0.7
    noise_mean_size: float = 3.0
    informed_rate: float = 0.10
    informed_edge: float = 1.5
    informed_mean_size: float = 6.0
    sniper: bool = True
    sniper_threshold: float = 3.0
    sniper_max_qty: int = 25
    momentum_rate: float = 0.0
    spoofer: bool = False
    spoof_period: int = 25
    spoof_qty: int = 300
    predator: bool = False
    background_rate: float = 1.2
    background_lag: int = 15
    background_offset: float = 4.0


@dataclass(slots=True)
class Scenario:
    name: str
    description: str
    steps: int = 3000
    fundamental: FundamentalParams = field(default_factory=FundamentalParams)
    flow: FlowParams = field(default_factory=FlowParams)
    exchange: ExchangeConfig = field(
        default_factory=lambda: ExchangeConfig(taker_fee_mticks=200, maker_rebate_mticks=100)
    )

    def with_steps(self, steps: int) -> "Scenario":
        return replace(self, steps=steps)


CALM = Regime("calm", 0.8)
VOLATILE = Regime("volatile", 2.5)
TREND = Regime("trend", 1.0, drift_bps=0.35)

_SWITCH = (
    (0.990, 0.006, 0.004),
    (0.015, 0.980, 0.005),
    (0.010, 0.005, 0.985),
)


def _build() -> dict[str, Scenario]:
    s: dict[str, Scenario] = {}
    s["calm"] = Scenario(
        "calm", "Low volatility, mostly uninformed flow.",
        fundamental=FundamentalParams(regimes=(CALM,)),
        flow=FlowParams(informed_rate=0.04, sniper_threshold=4.0),
    )
    s["volatile"] = Scenario(
        "volatile", "High diffusion volatility and occasional jumps.",
        fundamental=FundamentalParams(regimes=(VOLATILE,), jump_rate=0.004, jump_sigma_bps=25),
    )
    s["trending"] = Scenario(
        "trending", "Persistent drift with momentum herding (inventory trap).",
        fundamental=FundamentalParams(regimes=(TREND,)),
        flow=FlowParams(momentum_rate=0.35),
    )
    s["toxic"] = Scenario(
        "toxic", "Heavy informed flow and aggressive latency snipers.",
        fundamental=FundamentalParams(regimes=(Regime("v", 1.5),), jump_rate=0.006, jump_sigma_bps=15),
        flow=FlowParams(informed_rate=0.45, informed_edge=1.0, informed_mean_size=8, sniper_threshold=1.5,
                        sniper_max_qty=40),
    )
    s["flash_crash"] = Scenario(
        "flash_crash", "Randomly-timed flash crash with partial rebound plus jumps.",
        fundamental=FundamentalParams(regimes=(CALM,), flash_crash_prob=1.0, crash_size_bps=600,
                                      jump_rate=0.003, jump_sigma_bps=20),
    )
    s["spoofing"] = Scenario(
        "spoofing", "Layering/spoofing manipulator targeting imbalance-following quoters.",
        fundamental=FundamentalParams(regimes=(CALM,)),
        flow=FlowParams(spoofer=True, spoof_period=20, spoof_qty=400),
    )
    s["regime_mix"] = Scenario(
        "regime_mix", "Markov switching calm/volatile/trend with every flow type active.",
        fundamental=FundamentalParams(regimes=(CALM, VOLATILE, TREND), transition=_SWITCH,
                                      jump_rate=0.002, jump_sigma_bps=20),
        flow=FlowParams(momentum_rate=0.2, spoofer=True, predator=True),
    )
    s["stress"] = Scenario(
        "stress", "Extreme: high vol, frequent jumps, crash, heavy toxicity, predator HFT.",
        fundamental=FundamentalParams(regimes=(Regime("x", 3.5),), jump_rate=0.02, jump_sigma_bps=40,
                                      flash_crash_prob=1.0, crash_size_bps=1200),
        flow=FlowParams(noise_rate=1.0, informed_rate=0.6, informed_edge=1.0, sniper_threshold=1.5,
                        sniper_max_qty=50, momentum_rate=0.4, spoofer=True, predator=True),
    )
    return s


SCENARIOS: dict[str, Scenario] = _build()


def get_scenario(name: str, steps: int | None = None) -> Scenario:
    if name.startswith("random"):
        seed = int(name.split(":", 1)[1]) if ":" in name else 0
        sc = randomized(seed)
    else:
        if name not in SCENARIOS:
            raise KeyError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)} or random:<seed>")
        sc = _build()[name]  # fresh copy: scenarios are mutable dataclasses
    return sc.with_steps(steps) if steps else sc


def randomized(seed: int) -> Scenario:
    """Out-of-sample scenario with every parameter drawn from wide ranges."""
    r = np.random.default_rng([seed, 0xA11CE])
    u = lambda a, b: float(r.uniform(a, b))  # noqa: E731
    regimes = (Regime("r_calm", u(0.4, 1.5)), Regime("r_vol", u(1.5, 4.0)), Regime("r_trend", u(0.5, 1.5), u(0.1, 0.6)))
    stay = [u(0.97, 0.995) for _ in range(3)]
    trans = tuple(
        tuple(stay[i] if j == i else (1 - stay[i]) / 2 for j in range(3)) for i in range(3)
    )
    return Scenario(
        f"random:{seed}",
        "Randomised out-of-sample market (all parameters sampled).",
        fundamental=FundamentalParams(
            initial_price=int(r.integers(2_000, 50_000)),
            regimes=regimes, transition=trans,
            jump_rate=u(0, 0.01), jump_sigma_bps=u(5, 40),
            flash_crash_prob=u(0, 0.6), crash_size_bps=u(300, 1500),
        ),
        flow=FlowParams(
            noise_rate=u(0.3, 1.2), noise_mean_size=u(1.5, 6),
            informed_rate=u(0.02, 0.6), informed_edge=u(0.5, 3), informed_mean_size=u(3, 12),
            sniper=bool(r.random() < 0.8), sniper_threshold=u(1, 5), sniper_max_qty=int(r.integers(10, 60)),
            momentum_rate=u(0, 0.5), spoofer=bool(r.random() < 0.5), spoof_qty=int(r.integers(100, 600)),
            predator=bool(r.random() < 0.5),
            background_rate=u(0.6, 2.0), background_lag=int(r.integers(3, 40)), background_offset=u(2, 8),
        ),
        exchange=ExchangeConfig(taker_fee_mticks=int(r.integers(0, 400)), maker_rebate_mticks=int(r.integers(0, 150))),
    )
