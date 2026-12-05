"""Latency / throughput micro-benchmarks.

* matching engine: random limit/IOC/cancel workload, ops/sec + per-op latency
* agent: per-decision latency percentiles inside a live simulation
* simulator: end-to-end steps/sec with the full adversarial environment
"""

from __future__ import annotations

import platform
import time

import numpy as np

from ..agent.adaptive_mm import AdaptiveMarketMaker
from ..core.exchange import Exchange
from ..core.types import ExchangeConfig, PlaceOrder, Side, TimeInForce
from ..market.scenarios import get_scenario
from ..market.simulator import MarketSimulator


def _pct(a: np.ndarray) -> dict:
    return {f"p{p}": float(np.percentile(a, p)) for p in (50, 90, 99, 99.9)} | {"max": float(a.max())}


def bench_matching_engine(n_ops: int = 100_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ex = Exchange(ExchangeConfig(max_messages_per_step=10**9, market_protection_bps=None))
    pids = [ex.register(f"p{i}", "bench") for i in range(8)]
    kinds = rng.random(n_ops)
    sides = rng.random(n_ops) < 0.5
    offs = rng.integers(-8, 9, n_ops)
    qtys = rng.integers(1, 20, n_ops)
    owners = rng.integers(0, len(pids), n_ops)
    live: list[tuple[int, int]] = []
    lat = np.empty(n_ops, dtype=np.int64)
    t0 = time.perf_counter()
    for i in range(n_ops):
        c0 = time.perf_counter_ns()
        k = kinds[i]
        owner = pids[owners[i]]
        if k < 0.30 and live:
            j = int(rng.integers(len(live)))
            pid, oid = live[j]
            live[j] = live[-1]
            live.pop()
            if ex.book.get(oid) is not None:
                ex.cancel(pid, oid)
        else:
            side = Side.BUY if sides[i] else Side.SELL
            px = 10_000 + int(offs[i]) * (-1 if side is Side.BUY else 1)
            tif = TimeInForce.IOC if k > 0.9 else TimeInForce.GTC
            oid = ex.submit(owner, PlaceOrder(side, px, int(qtys[i]), tif))
            if oid is not None and tif is TimeInForce.GTC and ex.book.get(oid) is not None:
                live.append((owner, oid))
        lat[i] = time.perf_counter_ns() - c0
    wall = time.perf_counter() - t0
    ex.check_invariants()
    return {"ops": n_ops, "wall_s": wall, "ops_per_sec": n_ops / wall, "fills": len(ex.fills),
            "latency_us": _pct(lat / 1000.0)}


def bench_agent(steps: int = 3000, seed: int = 0, scenario: str = "regime_mix") -> dict:
    agent = AdaptiveMarketMaker()
    res = MarketSimulator(get_scenario(scenario, steps=steps), {"a": agent}, seed=seed).run()
    lat = np.asarray(res.agents["a"].latency_ns, dtype=np.float64) / 1000.0
    return {"scenario": scenario, "steps": steps, "decision_latency_us": _pct(lat),
            "sim_steps_per_sec": steps / res.wall_time_s, "sim_wall_s": res.wall_time_s}


def run_benchmarks(quick: bool = False) -> dict:
    return {
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "processor": platform.processor() or "unknown", "system": platform.system()},
        "matching_engine": bench_matching_engine(30_000 if quick else 100_000),
        "agent": bench_agent(1500 if quick else 3000),
    }
