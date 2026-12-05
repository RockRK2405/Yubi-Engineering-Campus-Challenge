"""Parallel multi-seed evaluation of strategies across scenarios.

Each (scenario, strategy, seed) job runs the strategy *alone* against the
environment. Because every environment component draws from its own seeded
stream, the hidden value path and exogenous arrivals are identical across
strategies for a given seed, so strategy differences are evaluated as
*paired* samples (common random numbers).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from ..agent.baselines import make_strategy
from ..market.scenarios import get_scenario
from ..market.simulator import MarketSimulator
from .metrics import compute_metrics, paired_comparison, summarize


def effective_cpus() -> int:
    """CPUs actually usable: honours affinity masks and cgroup v2/v1 CPU quotas
    (``docker run --cpus=N`` does not change ``os.cpu_count()``)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux
        n = os.cpu_count() or 1
    quota = None
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            q, period = fh.read().split()[:2]
            if q != "max":
                quota = int(q) / int(period)
    except (OSError, ValueError):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fq, open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fp:
                q = int(fq.read())
                if q > 0:
                    quota = q / int(fp.read())
        except (OSError, ValueError):
            pass
    if quota is not None:
        n = min(n, max(1, int(quota + 0.5)))
    return max(1, n)


@dataclass(frozen=True, slots=True)
class Job:
    scenario: str
    strategy: str
    seed: int
    steps: int
    check_every: int = 0


def run_job(job: Job) -> dict:
    sc = get_scenario(job.scenario, steps=job.steps)
    strat = make_strategy(job.strategy, job.strategy)
    res = MarketSimulator(sc, {job.strategy: strat}, seed=job.seed, invariant_check_every=job.check_every).run()
    m = compute_metrics(res, job.strategy).to_dict()
    m["strategy"] = job.strategy
    m["wall_time_s"] = res.wall_time_s
    m["steps"] = res.steps
    d = res.diagnostics.get(job.strategy, {})
    m["kill_switch_events"] = d.get("kill_switch_events", 0)
    m["gate_violations_blocked"] = d.get("gate_violations_blocked", 0)
    m["profile_usage"] = d.get("profile_usage", {})
    return m


def run_grid(scenarios: list[str], strategies: list[str], seeds: list[int], steps: int, workers: int | None = None,
             check_every: int = 0) -> list[dict]:
    jobs = [Job(sc, st, sd, steps, check_every) for sc in scenarios for st in strategies for sd in seeds]
    workers = workers or effective_cpus()
    if workers == 1:
        return [run_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_job, jobs, chunksize=1))


def aggregate(rows: list[dict], reference: str = "adaptive") -> dict:
    by: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by.setdefault((r["scenario"], r["strategy"]), []).append(r)
    scenarios = sorted({r["scenario"] for r in rows}, key=lambda s: (s.startswith("random"), s))
    strategies = list(dict.fromkeys(r["strategy"] for r in rows))
    table: dict = {}
    for sc in scenarios:
        table[sc] = {}
        for st in strategies:
            rs = sorted(by.get((sc, st), []), key=lambda r: r["seed"])
            if not rs:
                continue
            table[sc][st] = {
                "pnl": summarize([r["pnl"] for r in rs]),
                "sharpe": summarize([r["sharpe"] for r in rs]),
                "max_drawdown": summarize([r["max_drawdown"] for r in rs]),
                "adverse_selection": summarize([r["adverse_selection"] for r in rs]),
                "volume": summarize([r["volume"] for r in rs]),
                "max_abs_inventory": max(r["max_abs_inventory"] for r in rs),
                "quote_uptime": summarize([r["quote_uptime"] for r in rs]),
                "edge_pnl": summarize([r["edge_pnl"] for r in rs]),
                "inventory_pnl": summarize([r["inventory_pnl"] for r in rs]),
                "crossed_quote_steps": sum(r["crossed_quote_steps"] for r in rs),
                "kill_switch_events": sum(r["kill_switch_events"] for r in rs),
            }
    comparisons: dict = {}
    if reference in strategies:
        for sc in scenarios:
            ref = sorted(by.get((sc, reference), []), key=lambda r: r["seed"])
            comparisons[sc] = {}
            for st in strategies:
                if st == reference:
                    continue
                other = sorted(by.get((sc, st), []), key=lambda r: r["seed"])
                if len(other) == len(ref) and ref:
                    comparisons[sc][st] = paired_comparison([r["pnl"] for r in ref], [r["pnl"] for r in other])
    # overall: per-strategy rank by mean pnl within each scenario
    ranks: dict[str, list[int]] = {s: [] for s in strategies}
    for sc in scenarios:
        order = sorted(table[sc], key=lambda s: -table[sc][s]["pnl"]["mean"])
        for i, s in enumerate(order):
            ranks[s].append(i + 1)
    overall = {
        s: {
            "avg_rank": sum(v) / len(v) if v else None,
            "scenarios_won": sum(1 for x in v if x == 1),
            "scenarios_profitable": sum(1 for sc in scenarios if s in table[sc] and table[sc][s]["pnl"]["mean"] > 0),
            "worst_scenario_mean_pnl": min((table[sc][s]["pnl"]["mean"] for sc in scenarios if s in table[sc]),
                                           default=0.0),
        }
        for s, v in ranks.items()
    }
    return {"table": table, "comparisons": comparisons, "overall": overall, "scenarios": scenarios,
            "strategies": strategies, "reference": reference}
