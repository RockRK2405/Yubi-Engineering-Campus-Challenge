"""Hidden fundamental value process (never observed by market makers).

Regime-switching jump-diffusion in log space:

    log V_{t+1} = log V_t + mu_k + sigma_k * eps_t + J_t * N_t
    k_{t+1} ~ Markov(P[k_t, :])
    N_t ~ Bernoulli(lambda_jump),  J_t ~ N(0, jump_sigma)

plus an optional randomly-timed *flash crash*: a fall of ``crash_size``
spread over ``crash_len`` steps followed by a partial rebound. All event
times/sizes are drawn from the seed, so nothing is hard-coded; the agent
sees none of this directly.

Units: with the default initial price of 10_000 ticks, 1 tick == 1 bp, so
``sigma`` expressed in bps/step is also ~ticks/step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class Regime:
    name: str
    sigma_bps: float  # per-step diffusion volatility
    drift_bps: float = 0.0  # per-step drift (sign may be randomised)


@dataclass(slots=True)
class FundamentalParams:
    initial_price: int = 10_000
    regimes: tuple[Regime, ...] = (Regime("calm", 0.8),)
    # row-stochastic transition matrix; None => stay in regime 0 forever
    transition: tuple[tuple[float, ...], ...] | None = None
    jump_rate: float = 0.0  # probability of a jump each step
    jump_sigma_bps: float = 0.0
    flash_crash_prob: float = 0.0  # probability that one crash occurs in the episode
    crash_size_bps: float = 800.0
    crash_len: int = 20
    crash_rebound: float = 0.5  # fraction recovered after the crash
    randomize_drift_sign: bool = True
    extra: dict = field(default_factory=dict)


class FundamentalProcess:
    def __init__(self, params: FundamentalParams, rng: np.random.Generator, steps: int) -> None:
        self.p = params
        self.rng = rng
        self.log_v = math.log(params.initial_price)
        self.regime = 0
        self.t = 0
        self.steps = steps
        self.drift_sign = 1.0
        if params.randomize_drift_sign and rng.random() < 0.5:
            self.drift_sign = -1.0
        # schedule (or not) the flash crash from the seed
        self._crash: dict[int, float] = {}
        if params.flash_crash_prob > 0 and rng.random() < params.flash_crash_prob and steps > 4 * params.crash_len:
            start = int(rng.integers(steps // 4, max(steps // 4 + 1, 3 * steps // 4)))
            size = params.crash_size_bps * (0.6 + 0.8 * rng.random()) / 1e4
            fall = size / params.crash_len
            for i in range(params.crash_len):
                self._crash[start + i] = -fall
            rise = size * params.crash_rebound / (2 * params.crash_len)
            for i in range(2 * params.crash_len):
                self._crash[start + params.crash_len + i] = rise
        self.crash_window = (min(self._crash), max(self._crash)) if self._crash else None

    @property
    def value(self) -> float:
        return math.exp(self.log_v)

    @property
    def regime_name(self) -> str:
        return self.p.regimes[self.regime].name

    def step(self) -> float:
        p, rng = self.p, self.rng
        self.t += 1
        if p.transition is not None:
            row = p.transition[self.regime]
            self.regime = int(rng.choice(len(row), p=row))
        reg = p.regimes[self.regime]
        dx = (self.drift_sign * reg.drift_bps + reg.sigma_bps * rng.standard_normal()) / 1e4
        if p.jump_rate > 0 and rng.random() < p.jump_rate:
            dx += p.jump_sigma_bps * rng.standard_normal() / 1e4
        dx += self._crash.get(self.t, 0.0)
        self.log_v += dx
        # keep the hidden value strictly positive and well inside int range
        self.log_v = min(max(self.log_v, math.log(50.0)), math.log(1e9))
        return self.value
