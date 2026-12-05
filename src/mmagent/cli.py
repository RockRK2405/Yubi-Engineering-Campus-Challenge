"""Command-line entry point.

    mmagent run          full evaluation suite -> reports/ (the one-command run)
    mmagent simulate     one scenario/strategy/seed with a metrics printout
    mmagent tournament   head-to-head arena only
    mmagent benchmark    latency/throughput only
    mmagent scenarios    list scenarios
    mmagent serve        JSON-lines stdio adapter for external gateways
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .agent.adaptive_mm import AdaptiveMarketMaker, AgentConfig
from .agent.baselines import STRATEGIES, make_strategy
from .market.scenarios import SCENARIOS, get_scenario
from .market.simulator import MarketSimulator

DEFAULT_SCENARIOS = ["calm", "volatile", "trending", "toxic", "flash_crash", "spoofing", "regime_mix", "stress",
                     "random:101", "random:202", "random:303", "random:404"]
DEFAULT_STRATEGIES = ["adaptive", "adaptive_no_meta", "glft_plain", "fixed_spread", "avellaneda_stoikov",
                      "penny_jumper"]
AUDIT_EVERY = 100


def _print_table(agg: dict) -> None:
    strategies = agg["strategies"]
    w = 15
    print("\nMean P&L (ticks*units, marked to hidden fundamental) ± s.e. across seeds")
    print(f"{'scenario':<12}" + "".join(f"{s[:w - 1]:>{w}}" for s in strategies))
    for sc in agg["scenarios"]:
        row = agg["table"][sc]
        best = max(row, key=lambda s: row[s]["pnl"]["mean"])
        cells = []
        for s in strategies:
            m = row[s]["pnl"]
            txt = f"{m['mean']:,.0f}{'*' if s == best else ''}"
            cells.append(f"{txt:>{w}}")
        print(f"{sc:<12}" + "".join(cells))
    print("(* = best in scenario)")
    print("\nOverall:")
    for s in sorted(agg["overall"], key=lambda s: agg["overall"][s]["avg_rank"]):
        o = agg["overall"][s]
        print(f"  {s:<20} avg rank {o['avg_rank']:.2f}   won {o['scenarios_won']:>2}   profitable "
              f"{o['scenarios_profitable']:>2}/{len(agg['scenarios'])}   worst mean {o['worst_scenario_mean_pnl']:,.0f}")


def cmd_run(args: argparse.Namespace) -> int:
    from .eval.benchmark import run_benchmarks
    from .eval.metrics import compute_metrics
    from .eval.report import anatomy_payload, write_reports
    from .eval.runner import aggregate, run_grid
    from .eval.tournament import run_tournament

    t0 = time.perf_counter()
    quick = args.quick
    scenarios = args.scenarios.split(",") if args.scenarios else (DEFAULT_SCENARIOS[:6] if quick else DEFAULT_SCENARIOS)
    strategies = args.strategies.split(",") if args.strategies else DEFAULT_STRATEGIES
    seeds = list(range(args.seeds if args.seeds else (3 if quick else 4)))
    steps = args.steps or (1500 if quick else 3000)
    print(f"[1/4] evaluation grid: {len(scenarios)} scenarios x {len(strategies)} strategies x {len(seeds)} seeds "
          f"x {steps} steps (exchange invariant audit every {AUDIT_EVERY} steps)", flush=True)
    rows = run_grid(scenarios, strategies, seeds, steps, workers=args.workers, check_every=AUDIT_EVERY)
    agg = aggregate(rows, reference="adaptive")
    _print_table(agg)

    t_sc = ["regime_mix", "toxic", "stress"] if not quick else ["regime_mix"]
    t_seeds = list(range(4 if not quick else 2))
    print(f"\n[2/4] tournament: {t_sc} x {len(t_seeds)} seeds, all agents in one book", flush=True)
    tour = run_tournament(t_sc, t_seeds, steps, workers=args.workers)
    for i, b in enumerate(tour["leaderboard"]):
        print(f"  {i + 1}. {b['strategy']:<20} avg rank {b['avg_rank']:.2f}  wins {b['wins']}/{b['matches']}  "
              f"mean P&L {b['pnl']['mean']:,.0f}  Sharpe {b['sharpe']['mean']:.2f}")

    print("\n[3/4] agent anatomy run + latency/throughput benchmarks", flush=True)
    anat_agent = AdaptiveMarketMaker(AgentConfig(telemetry=True))
    anat_res = MarketSimulator(get_scenario("flash_crash", steps=steps), {"adaptive": anat_agent}, seed=1).run()
    am = compute_metrics(anat_res, "adaptive")
    diag = anat_res.diagnostics["adaptive"]
    anatomy = anatomy_payload(anat_res, "adaptive", diag["telemetry"], anat_agent.cfg.limits.max_position, am.pnl, diag)
    bench = run_benchmarks(quick=quick)
    me, ag = bench["matching_engine"], bench["agent"]
    print(f"  matching engine {me['ops_per_sec']:,.0f} ops/s (p99 {me['latency_us']['p99']:.1f} us); agent decision "
          f"p50 {ag['decision_latency_us']['p50']:.0f} us / p99 {ag['decision_latency_us']['p99']:.0f} us")

    limit_breaches = sum(1 for r in rows if r["max_abs_inventory"] > 100)
    crossed = sum(r["crossed_quote_steps"] for r in rows)
    audits = sum(r["steps"] // AUDIT_EVERY + 1 for r in rows)
    invariants = {
        "runs_audited": len(rows),
        "exchange_conservation_audits_passed": audits,
        "hard_limit_breaches": limit_breaches,
        "crossed_own_quote_steps": crossed,
        "max_abs_inventory_any_run": max(r["max_abs_inventory"] for r in rows),
        "inventory_limit": 100,
        "risk_orders_blocked_by_pre_trade_gate": sum(r["gate_violations_blocked"] for r in rows),
    }
    print(f"\n[4/4] invariants: {invariants}")
    data = {
        "config": {"scenarios": scenarios, "strategies": strategies, "seeds": len(seeds), "steps": steps,
                   "tournament_scenarios": t_sc, "tournament_seeds": t_seeds, "quick": quick},
        "grid": agg, "rows": rows, "tournament": tour, "anatomy": anatomy, "benchmarks": bench,
        "invariants": invariants, "elapsed_s": time.perf_counter() - t0,
    }
    paths = write_reports(data, args.out)
    print(f"\nReports written: {paths['html']}  {paths['md']}  {paths['json']}")
    print(f"Total wall time: {data['elapsed_s']:.1f}s")
    ok = limit_breaches == 0 and crossed == 0
    print("INVARIANTS: PASS" if ok else "INVARIANTS: FAIL")
    return 0 if ok else 1


def cmd_simulate(args: argparse.Namespace) -> int:
    from .eval.metrics import compute_metrics

    agents = {s: make_strategy(s, s) for s in args.strategy.split(",")}
    res = MarketSimulator(get_scenario(args.scenario, steps=args.steps), agents, seed=args.seed,
                          invariant_check_every=AUDIT_EVERY).run()
    print(f"scenario={res.scenario} seed={res.seed} steps={res.steps} wall={res.wall_time_s:.2f}s "
          f"fundamental {res.value[0]:.0f} -> {res.value[-1]:.0f}")
    for name in agents:
        m = compute_metrics(res, name).to_dict()
        keys = ["pnl", "edge_pnl", "inventory_pnl", "fees", "sharpe", "max_drawdown", "volume", "maker_share",
                "avg_abs_inventory", "max_abs_inventory", "quote_uptime", "avg_quoted_spread", "markout_1",
                "markout_10", "markout_50", "adverse_selection", "order_to_trade", "latency_p50_us", "latency_p99_us"]
        print(f"\n[{name}]")
        for k in keys:
            v = m[k]
            print(f"  {k:<20} {v:,.3f}" if isinstance(v, float) else f"  {k:<20} {v}")
        d = res.diagnostics.get(name) or {}
        for k in ("profile_usage", "mode_share", "kill_switch_events", "quote_uptime"):
            if k in d:
                print(f"  {k:<20} {d[k]}")
        if args.verbose and d.get("journal"):
            print("  journal:")
            for t, msg in d["journal"]:
                print(f"    t={t:<6} {msg}")
    if args.csv:
        import csv

        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            names = list(agents)
            w.writerow(["t", "fundamental", "best_bid", "best_ask"] + [f"{n}_{c}" for n in names
                                                                     for c in ("pos", "cash", "bid", "ask")])
            for i in range(res.steps):
                row = [i + 1, round(float(res.value[i]), 4), int(res.best_bid[i]), int(res.best_ask[i])]
                for n in names:
                    tr = res.agents[n]
                    row += [tr.position[i], tr.cash[i], tr.bid[i], tr.ask[i]]
                w.writerow(row)
        print(f"\ntrace written to {args.csv}")
    return 0


def cmd_tournament(args: argparse.Namespace) -> int:
    from .eval.tournament import TOURNAMENT_FIELD, run_tournament

    field = tuple(args.field.split(",")) if args.field else TOURNAMENT_FIELD
    tour = run_tournament(args.scenarios.split(","), list(range(args.seeds)), args.steps, field, workers=args.workers)
    for i, b in enumerate(tour["leaderboard"]):
        print(f"{i + 1}. {b['strategy']:<20} avg rank {b['avg_rank']:.2f}  wins {b['wins']}/{b['matches']}  "
              f"mean P&L {b['pnl']['mean']:,.0f} ± {b['pnl']['se']:,.0f}  Sharpe {b['sharpe']['mean']:.2f}  "
              f"maxDD {b['max_drawdown']['mean']:,.0f}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .eval.benchmark import run_benchmarks

    print(json.dumps(run_benchmarks(quick=args.quick), indent=2))
    return 0


def cmd_scenarios(_: argparse.Namespace) -> int:
    for name, sc in SCENARIOS.items():
        print(f"{name:<12} {sc.description}")
    print(f"{'random:<n>':<12} randomised out-of-sample market (every parameter sampled from seed n)")
    print("\nstrategies:", ", ".join(STRATEGIES))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .adapters.jsonl import serve

    serve(sys.stdin, sys.stdout, strategy=args.strategy)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mmagent", description="Adversarial market-making agent toolkit")
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="full evaluation suite (writes reports/)")
    r.add_argument("--quick", action="store_true", help="smaller grid (~20s)")
    r.add_argument("--scenarios", default=None)
    r.add_argument("--strategies", default=None)
    r.add_argument("--seeds", type=int, default=None)
    r.add_argument("--steps", type=int, default=None)
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--out", default="reports")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("simulate", help="run one scenario")
    s.add_argument("--scenario", default="toxic")
    s.add_argument("--strategy", default="adaptive", help="comma-separated strategies share one book")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--steps", type=int, default=3000)
    s.add_argument("--csv", default=None, help="write a per-step trace CSV")
    s.add_argument("-v", "--verbose", action="store_true", help="print the agent decision journal")
    s.set_defaults(fn=cmd_simulate)

    t = sub.add_parser("tournament", help="head-to-head arena")
    t.add_argument("--scenarios", default="regime_mix,toxic,stress")
    t.add_argument("--seeds", type=int, default=4)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--field", default=None)
    t.add_argument("--workers", type=int, default=None)
    t.set_defaults(fn=cmd_tournament)

    b = sub.add_parser("benchmark", help="latency/throughput")
    b.add_argument("--quick", action="store_true")
    b.set_defaults(fn=cmd_benchmark)

    sub.add_parser("scenarios", help="list scenarios and strategies").set_defaults(fn=cmd_scenarios)

    v = sub.add_parser("serve", help="JSON-lines stdio adapter")
    v.add_argument("--strategy", default="adaptive")
    v.set_defaults(fn=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if not getattr(args, "fn", None):
        p.print_help()
        return 0
    return int(args.fn(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
