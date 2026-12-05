"""Discrete-time event loop that wires the hidden market to the agents.

Per step ``t`` (ordering is what *creates* adverse selection):

1. hidden fundamental ``V_t`` moves (jump/crash/regime switch possible)
2. *fast* adversaries (latency arbitrageurs) act on ``V_t`` immediately,
   picking off quotes that market makers set using information up to t-1
3. all other environment traders act, in a per-step random order
4. market-making agents receive an :class:`Observation` (public book, tape,
   own fills) and respond; their order of service is randomised per step so
   no agent has a structural queue advantage in tournaments
5. the recorder snapshots state for metrics

Randomness: every component draws from its own stream derived from
``(seed, crc32(component_name))``. Streams therefore do not depend on how
many other components exist or how agents behave => *common random numbers*
across strategy comparisons (paired evaluation with far lower variance).
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from ..agent.base import AgentContext, Strategy
from ..core.exchange import Exchange
from ..core.types import Fill, Side
from .fundamental import FundamentalProcess
from .scenarios import Scenario
from .traders import (
    BackgroundLiquidity,
    InformedTrader,
    LatencyArbitrageur,
    MarketContext,
    MomentumTrader,
    NoiseTrader,
    PublicPredator,
    Spoofer,
    Trader,
)

NO_PRICE = -1


def rng_for(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed & 0xFFFFFFFF, zlib.crc32(name.encode())])


@dataclass(slots=True)
class AgentTrace:
    name: str
    pid: int
    position: list[int] = field(default_factory=list)
    cash: list[int] = field(default_factory=list)
    fees_mticks: list[int] = field(default_factory=list)
    bid: list[int] = field(default_factory=list)
    ask: list[int] = field(default_factory=list)
    latency_ns: list[int] = field(default_factory=list)
    n_actions: list[int] = field(default_factory=list)
    # (t, side(+1/-1), price, qty, is_maker, value_at_fill)
    fills: list[tuple[int, int, int, int, bool, float]] = field(default_factory=list)


@dataclass(slots=True)
class SimulationResult:
    scenario: str
    seed: int
    steps: int
    value: np.ndarray  # hidden fundamental per step (float ticks)
    mid2: np.ndarray  # 2*mid per step (int, NO_PRICE when one-sided)
    best_bid: np.ndarray
    best_ask: np.ndarray
    regime: np.ndarray
    agents: dict[str, AgentTrace]
    diagnostics: dict[str, dict]
    accounts: dict[str, dict]
    wall_time_s: float
    n_fills_total: int
    crash_window: tuple[int, int] | None


class MarketSimulator:
    def __init__(
        self,
        scenario: Scenario,
        agents: dict[str, Strategy],
        seed: int = 0,
        invariant_check_every: int = 0,
    ) -> None:
        self.sc = scenario
        self.seed = seed
        self.check_every = invariant_check_every
        self.ex = Exchange(scenario.exchange)
        self.fund = FundamentalProcess(scenario.fundamental, rng_for(seed, "fundamental"), scenario.steps)
        self.sched_rng = rng_for(seed, "scheduler")
        self.traders: list[Trader] = self._build_traders()
        self.agents = agents
        self.agent_pid: dict[str, int] = {}
        self.traces: dict[str, AgentTrace] = {}
        for name in agents:
            pid = self.ex.register(name, "agent")
            self.agent_pid[name] = pid
            self.traces[name] = AgentTrace(name, pid)
        self._pid_to_trace = {t.pid: t for t in self.traces.values()}
        self.ex.add_fill_listener(self._on_fill)
        self.value_history: list[float] = [self.fund.value]

    # ------------------------------------------------------------------ build
    def _build_traders(self) -> list[Trader]:
        f, ex, s = self.sc.flow, self.ex, self.seed
        tr: list[Trader] = [
            BackgroundLiquidity("background", ex, rng_for(s, "background"), lag=f.background_lag,
                                orders_per_step=f.background_rate, mean_offset=f.background_offset),
            NoiseTrader("noise", ex, rng_for(s, "noise"), rate=f.noise_rate, mean_size=f.noise_mean_size),
        ]
        if f.informed_rate > 0:
            tr.append(InformedTrader("informed", ex, rng_for(s, "informed"), rate=f.informed_rate,
                                     edge_ticks=f.informed_edge, mean_size=f.informed_mean_size))
        if f.sniper:
            tr.append(LatencyArbitrageur("sniper", ex, rng_for(s, "sniper"), threshold_ticks=f.sniper_threshold,
                                         max_qty=f.sniper_max_qty))
        if f.momentum_rate > 0:
            tr.append(MomentumTrader("momentum", ex, rng_for(s, "momentum"), rate=f.momentum_rate))
        if f.spoofer:
            tr.append(Spoofer("spoofer", ex, rng_for(s, "spoofer"), period=f.spoof_period, spoof_qty=f.spoof_qty))
        if f.predator:
            tr.append(PublicPredator("predator", ex, rng_for(s, "predator")))
        return tr

    def _on_fill(self, f: Fill) -> None:
        v = self.value_history[-1]
        for pid, side, maker in ((f.taker_owner, int(f.aggressor_side), False),
                                 (f.maker_owner, -int(f.aggressor_side), True)):
            tr = self._pid_to_trace.get(pid)
            if tr is not None:
                tr.fills.append((f.t, side, f.price, f.qty, maker, v))

    def _ctx(self, t: int) -> MarketContext:
        return MarketContext(t, self.value_history[-1], self.value_history[-2] if len(self.value_history) > 1
                             else self.value_history[-1], self.value_history)

    # -------------------------------------------------------------------- run
    def run(self) -> SimulationResult:
        T = self.sc.steps
        ex = self.ex
        value = np.empty(T, dtype=np.float64)
        mid2 = np.empty(T, dtype=np.int64)
        bbid = np.empty(T, dtype=np.int64)
        bask = np.empty(T, dtype=np.int64)
        regime = np.empty(T, dtype=np.int8)

        t0 = time.perf_counter()
        ex.begin_step(0)
        bg = self.traders[0]
        assert isinstance(bg, BackgroundLiquidity)
        bg.seed_book(self._ctx(0))
        for name, agent in self.agents.items():
            agent.on_start(AgentContext(name=name, seed=self.seed, steps=T, tick_size=ex.cfg.tick_size))

        fast = [tr for tr in self.traders if tr.fast]
        slow = [tr for tr in self.traders if not tr.fast]
        names = list(self.agents)
        for t in range(T):
            ex.begin_step(t + 1)
            v = self.fund.step()
            self.value_history.append(v)
            ctx = self._ctx(t + 1)
            for tr in fast:
                tr.act(ctx)
            for i in self.sched_rng.permutation(len(slow)):
                slow[i].act(ctx)
            for i in self.sched_rng.permutation(len(names)):
                name = names[i]
                pid = self.agent_pid[name]
                obs = ex.observation(pid)
                c0 = time.perf_counter_ns()
                actions = self.agents[name].on_step(obs)
                lat = time.perf_counter_ns() - c0
                ex.apply(pid, actions)
                trc = self.traces[name]
                trc.latency_ns.append(lat)
                trc.n_actions.append(len(actions))
            # ---- record
            bb, ba = ex.book.best_bid(), ex.book.best_ask()
            value[t] = v
            bbid[t] = NO_PRICE if bb is None else bb
            bask[t] = NO_PRICE if ba is None else ba
            mid2[t] = NO_PRICE if (bb is None or ba is None) else bb + ba
            regime[t] = self.fund.regime
            for name, trc in self.traces.items():
                acc = ex.accounts[trc.pid]
                trc.position.append(acc.position)
                trc.cash.append(acc.cash)
                trc.fees_mticks.append(acc.fees_mticks)
                ob, oa = NO_PRICE, NO_PRICE
                for oid in acc.open_orders:
                    o = ex.book.get(oid)
                    if o is None:
                        continue
                    if o.side is Side.BUY:
                        ob = o.price if o.price > ob else ob
                    else:
                        oa = o.price if (oa == NO_PRICE or o.price < oa) else oa
                trc.bid.append(ob)
                trc.ask.append(oa)
            if self.check_every and (t + 1) % self.check_every == 0:
                ex.check_invariants()
        wall = time.perf_counter() - t0
        if self.check_every:
            ex.check_invariants()

        accounts = {
            a.name: {
                "kind": a.kind, "position": a.position, "cash": a.cash, "fees_mticks": a.fees_mticks,
                "volume": a.volume, "maker_volume": a.maker_volume, "n_fills": a.n_fills,
                "n_messages": a.n_messages, "n_orders": a.n_orders, "n_cancels": a.n_cancels,
                "n_rejects": a.n_rejects,
            }
            for a in ex.accounts.values()
        }
        diags = {name: ag.diagnostics() for name, ag in self.agents.items()}
        return SimulationResult(
            scenario=self.sc.name, seed=self.seed, steps=T, value=value, mid2=mid2, best_bid=bbid,
            best_ask=bask, regime=regime, agents=self.traces, diagnostics=diags, accounts=accounts,
            wall_time_s=wall, n_fills_total=len(ex.fills), crash_window=self.fund.crash_window,
        )
