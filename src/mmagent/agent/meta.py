"""Meta-controller: EXP3 adversarial bandit over quoting profiles.

Why EXP3 and not UCB/Thompson? Stochastic bandits assume i.i.d. rewards;
here the reward process is shaped by *adaptive opponents* (snipers, spoofers,
other market makers reacting to us). EXP3 makes no stochastic assumption and
has expected regret O(sqrt(T K log K)) against an *adaptive adversary's*
best fixed arm in hindsight, which is exactly the threat model.

Reward per epoch = risk-adjusted P&L change (equity delta minus an inventory
risk charge), squashed into [0, 1] with a running scale so the bandit is
invariant to price level / tick value (works on out-of-sample markets).
"""

from __future__ import annotations

import math

import numpy as np

from .pricing import Profile
from .signals import EWMA

DEFAULT_PROFILES: tuple[Profile, ...] = (
    Profile("tight", gamma=0.03, spread_mult=0.8, tox_mult=1.5, size_mult=1.2),
    Profile("balanced", gamma=0.05, spread_mult=1.0, tox_mult=2.0, size_mult=1.0),
    Profile("defensive", gamma=0.10, spread_mult=1.35, tox_mult=3.0, size_mult=0.8),
    Profile("fortress", gamma=0.20, spread_mult=1.8, tox_mult=4.0, size_mult=0.6),
)


class Exp3MetaController:
    def __init__(self, profiles: tuple[Profile, ...] = DEFAULT_PROFILES, epoch: int = 50, eta: float = 0.12,
                 inventory_penalty: float = 0.5, seed: int = 0, enabled: bool = True, default: int = 1) -> None:
        self.profiles = profiles
        self.K = len(profiles)
        self.epoch = epoch
        self.eta = eta
        self.inv_pen = inventory_penalty
        self.rng = np.random.default_rng([seed & 0xFFFFFFFF, 0xE3])
        self.logw = np.zeros(self.K)
        self.enabled = enabled
        self.arm = default
        self.prob = np.full(self.K, 1.0 / self.K)
        self.epoch_start_equity: float | None = None
        self.scale = EWMA(10, 0.0)
        self.counts = np.zeros(self.K, dtype=int)
        self.history: list[tuple[int, str, float]] = []

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng([seed & 0xFFFFFFFF, 0xE3])

    @property
    def profile(self) -> Profile:
        return self.profiles[self.arm]

    def _probs(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return (1 - self.eta) * w / w.sum() + self.eta / self.K

    def step(self, t: int, equity: float, position: int, sigma: float) -> Profile:
        if not self.enabled:
            return self.profile
        if self.epoch_start_equity is None:
            self.epoch_start_equity = equity
            self.counts[self.arm] += 1
            return self.profile
        if t % self.epoch != 0:
            return self.profile
        pnl = equity - self.epoch_start_equity - self.inv_pen * abs(position) * sigma
        self.scale.update(abs(pnl))
        s = max(self.scale.value, 1e-6)
        reward = 0.5 + 0.5 * math.tanh(pnl / (2.0 * s))
        p = self.prob[self.arm]
        self.logw[self.arm] += self.eta * (reward / p) / self.K
        self.history.append((t, self.profile.name, reward))
        self.prob = self._probs()
        self.arm = int(self.rng.choice(self.K, p=self.prob))
        self.counts[self.arm] += 1
        self.epoch_start_equity = equity
        return self.profile

    def usage(self) -> dict[str, int]:
        return {p.name: int(c) for p, c in zip(self.profiles, self.counts)}
