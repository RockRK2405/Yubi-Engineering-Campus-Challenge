"""Performance, risk and microstructure metrics.

All P&L is marked to the *hidden fundamental* ``V`` (the evaluator's ground
truth), not to the book mid: a market maker must not be able to flatter its
score by moving the mid it is marked at. P&L decomposes exactly as

    PnL_T = sum_fills side*qty*(V_fill - price)      (edge at fill vs fair value)
          + sum_t q_{t-1} * (V_t - V_{t-1})            (inventory / directional P&L)
          - fees

which is verified as an accounting identity in the test-suite.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from ..market.simulator import NO_PRICE, SimulationResult


@dataclass(slots=True)
class AgentMetrics:
    name: str
    scenario: str
    seed: int
    pnl: float  # ticks*units, marked to fundamental
    pnl_usd: float
    pnl_bps_notional: float  # pnl / (traded notional) in bps
    edge_pnl: float  # spread capture component
    inventory_pnl: float
    fees: float
    sharpe: float  # per-episode information ratio of per-step equity changes
    max_drawdown: float
    volume: int
    n_fills: int
    maker_share: float
    avg_abs_inventory: float
    max_abs_inventory: int
    final_inventory: int
    quote_uptime: float  # share of steps with a two-sided quote
    avg_quoted_spread: float  # ticks, when two-sided
    markout_1: float  # per-unit markouts vs fundamental (ticks), maker fills
    markout_10: float
    markout_50: float
    adverse_selection: float  # edge0 - markout_50 per unit (ticks)
    order_to_trade: float
    latency_p50_us: float
    latency_p99_us: float
    crossed_quote_steps: int

    def to_dict(self) -> dict:
        return asdict(self)


def _safe(x: float) -> float:
    return float(x) if math.isfinite(x) else 0.0


def equity_curve(res: SimulationResult, name: str) -> np.ndarray:
    tr = res.agents[name]
    cash = np.asarray(tr.cash, dtype=np.float64)
    pos = np.asarray(tr.position, dtype=np.float64)
    fees = np.asarray(tr.fees_mticks, dtype=np.float64) / 1000.0
    return cash + pos * res.value - fees


def pnl_decomposition(res: SimulationResult, name: str) -> tuple[float, float, float]:
    """(edge_pnl, inventory_pnl, fees) - sums exactly to the final equity."""
    tr = res.agents[name]
    edge = sum(side * qty * (v - price) for _, side, price, qty, _, v in tr.fills)
    pos = np.asarray(tr.position, dtype=np.float64)
    v = res.value
    # q_{t-1} * (V_t - V_{t-1}); q before step 0 is 0
    prev_q = np.concatenate(([0.0], pos[:-1]))
    prev_v = np.concatenate(([v[0]], v[:-1]))
    inv = float(np.sum(prev_q * (v - prev_v)))
    fees = tr.fees_mticks[-1] / 1000.0 if tr.fees_mticks else 0.0
    return float(edge), inv, fees


def _markout(res: SimulationResult, name: str, h: int) -> float:
    tr = res.agents[name]
    T = res.steps
    num = 0.0
    den = 0
    for t, side, price, qty, maker, _ in tr.fills:
        if not maker:
            continue
        idx = min(T - 1, max(0, t - 1 + h))
        num += side * qty * (res.value[idx] - price)
        den += qty
    return num / den if den else 0.0


def compute_metrics(res: SimulationResult, name: str) -> AgentMetrics:
    tr = res.agents[name]
    acc = res.accounts[name]
    eq = equity_curve(res, name)
    d = np.diff(np.concatenate(([0.0], eq)))
    sd = d.std()
    sharpe = _safe(d.mean() / sd * math.sqrt(len(d))) if sd > 0 else 0.0
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))
    mdd = float(np.max(peak - np.concatenate(([0.0], eq))))
    edge, inv, fees = pnl_decomposition(res, name)
    pos = np.asarray(tr.position)
    bid, ask = np.asarray(tr.bid), np.asarray(tr.ask)
    both = (bid != NO_PRICE) & (ask != NO_PRICE)
    spread = float(np.mean(ask[both] - bid[both])) if both.any() else 0.0
    notional = sum(price * qty for _, _, price, qty, _, _ in tr.fills)
    lat = np.asarray(tr.latency_ns, dtype=np.float64) / 1000.0
    m0 = _markout(res, name, 0)
    m50 = _markout(res, name, 50)
    pnl = float(eq[-1]) if len(eq) else 0.0
    return AgentMetrics(
        name=name, scenario=res.scenario, seed=res.seed,
        pnl=pnl, pnl_usd=pnl * 0.01, pnl_bps_notional=_safe(pnl / notional * 1e4) if notional else 0.0,
        edge_pnl=edge, inventory_pnl=inv, fees=fees,
        sharpe=sharpe, max_drawdown=mdd,
        volume=int(acc["volume"]), n_fills=int(acc["n_fills"]),
        maker_share=acc["maker_volume"] / acc["volume"] if acc["volume"] else 0.0,
        avg_abs_inventory=float(np.mean(np.abs(pos))) if len(pos) else 0.0,
        max_abs_inventory=int(np.max(np.abs(pos))) if len(pos) else 0,
        final_inventory=int(pos[-1]) if len(pos) else 0,
        quote_uptime=float(both.mean()) if len(both) else 0.0,
        avg_quoted_spread=spread,
        markout_1=_markout(res, name, 1), markout_10=_markout(res, name, 10), markout_50=m50,
        adverse_selection=m0 - m50,
        order_to_trade=acc["n_messages"] / acc["n_fills"] if acc["n_fills"] else float(acc["n_messages"]),
        latency_p50_us=float(np.percentile(lat, 50)) if len(lat) else 0.0,
        latency_p99_us=float(np.percentile(lat, 99)) if len(lat) else 0.0,
        crossed_quote_steps=int(np.sum(bid[both] >= ask[both])),
    )


# ---------------------------------------------------------------- statistics
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}


def t_crit(df: int) -> float:
    if df <= 0:
        return float("inf")
    keys = sorted(_T95)
    for k in keys:
        if df <= k:
            return _T95[k]
    return 1.96


def summarize(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=np.float64)
    n = len(a)
    mean = float(a.mean()) if n else 0.0
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    half = t_crit(n - 1) * se if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": sd, "se": se, "ci95": [mean - half, mean + half]}


def sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact binomial sign test p-value."""
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * p)


def paired_comparison(a: list[float], b: list[float]) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    s = summarize(list(d))
    t = s["mean"] / s["se"] if s["se"] > 0 else (math.inf if s["mean"] > 0 else -math.inf if s["mean"] < 0 else 0.0)
    wins = int(np.sum(d > 0))
    return {
        "mean_diff": s["mean"], "ci95": s["ci95"], "t_stat": _safe(t) if math.isfinite(t) else t,
        "significant_95": bool(n > 1 and abs(t) > t_crit(n - 1)),
        "wins": wins, "n": n, "sign_test_p": sign_test_p(wins, n),
    }
