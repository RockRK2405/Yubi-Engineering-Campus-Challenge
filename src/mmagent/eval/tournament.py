"""Head-to-head arena: every strategy quotes in the *same* book at once.

This mirrors the live final round: agents compete for the same uninformed
flow, can be picked off by each other's quote updates, and face the shared
adversarial environment (snipers, spoofers, public-data predator). Service
order inside each step is randomised to remove structural queue advantages.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..agent.baselines import make_strategy
from ..market.scenarios import get_scenario
from ..market.simulator import MarketSimulator
from .metrics import compute_metrics, equity_curve, summarize
from .runner import effective_cpus

TOURNAMENT_FIELD = ("adaptive", "glft_plain", "fixed_spread", "avellaneda_stoikov", "penny_jumper")


def _match(args: tuple[str, int, int, tuple[str, ...]]) -> dict:
    scenario, seed, steps, field = args
    sc = get_scenario(scenario, steps=steps)
    sc.flow.predator = True  # an extra adversary in every tournament match
    agents = {name: make_strategy(name, name) for name in field}
    res = MarketSimulator(sc, agents, seed=seed).run()
    out = {"scenario": scenario, "seed": seed, "results": {}}
    pnls = {}
    for name in field:
        m = compute_metrics(res, name)
        pnls[name] = m.pnl
        out["results"][name] = m.to_dict()
    order = sorted(field, key=lambda n: -pnls[n])
    for i, n in enumerate(order):
        out["results"][n]["rank"] = i + 1
    out["curves"] = {n: equity_curve(res, n)[:: max(1, steps // 300)].tolist() for n in field}
    return out


def run_tournament(scenarios: list[str], seeds: list[int], steps: int, field: tuple[str, ...] = TOURNAMENT_FIELD,
                   workers: int | None = None) -> dict:
    jobs = [(sc, sd, steps, field) for sc in scenarios for sd in seeds]
    workers = workers or effective_cpus()
    if workers == 1:
        matches = [_match(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            matches = list(pool.map(_match, jobs))
    board = []
    for name in field:
        rs = [m["results"][name] for m in matches]
        board.append({
            "strategy": name,
            "avg_rank": float(np.mean([r["rank"] for r in rs])),
            "wins": sum(1 for r in rs if r["rank"] == 1),
            "matches": len(rs),
            "pnl": summarize([r["pnl"] for r in rs]),
            "sharpe": summarize([r["sharpe"] for r in rs]),
            "max_drawdown": summarize([r["max_drawdown"] for r in rs]),
            "volume": summarize([r["volume"] for r in rs]),
            "adverse_selection": summarize([r["adverse_selection"] for r in rs]),
            "max_abs_inventory": max(r["max_abs_inventory"] for r in rs),
        })
    board.sort(key=lambda b: (b["avg_rank"], -b["pnl"]["mean"]))
    showcase = matches[0] if matches else None
    return {"leaderboard": board, "matches": [{k: v for k, v in m.items() if k != "curves"} for m in matches],
            "showcase_curves": showcase["curves"] if showcase else {},
            "showcase": {"scenario": showcase["scenario"], "seed": showcase["seed"]} if showcase else None}
