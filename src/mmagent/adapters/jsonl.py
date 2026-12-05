"""JSON-lines stdio adapter: run any strategy against an external venue.

The tournament gateway's wire format is unknown in advance, so the agent core
is transport-agnostic and this thin adapter speaks a minimal, documented
protocol (one JSON object per line). A gateway-specific bridge only has to
translate to/from these messages.

Input messages
  {"type": "start", "name": "me", "seed": 1, "steps": 3000}
  {"type": "observation", "t": 5, "bids": [[9999, 12]], "asks": [[10001, 7]],
   "trades": [{"t": 5, "price": 10001, "qty": 2, "side": "BUY"}],
   "fills": [{"t": 5, "order_id": 3, "side": "SELL", "price": 10001, "qty": 2, "is_maker": true}],
   "open_orders": [{"order_id": 4, "side": "BUY", "price": 9998, "remaining": 5}],
   "position": -2, "cash": 20002, "fees_mticks": 0}
  {"type": "end"}
Output messages
  {"type": "ready"} | {"type": "actions", "t": 5, "actions": [...]} |
  {"type": "diagnostics", ...} | {"type": "error", "error": "..."}
Actions: {"op": "place", "side": "BUY", "price": 9999, "qty": 5, "tif": "GTC", "post_only": true}
         {"op": "cancel", "order_id": 4} | {"op": "cancel_all"}
Prices are integer ticks; quantities integer units.
"""

from __future__ import annotations

import json
from typing import IO

from ..agent.base import AgentContext
from ..agent.baselines import make_strategy
from ..core.types import (
    CancelAll,
    CancelOrder,
    Observation,
    OpenOrderView,
    OwnFill,
    PlaceOrder,
    Side,
    TradePrint,
)


def _side(x: str) -> Side:
    return Side.BUY if str(x).upper() in ("BUY", "B", "1") else Side.SELL


def parse_observation(m: dict) -> Observation:
    bids = tuple((int(p), int(q)) for p, q in m.get("bids", []))
    asks = tuple((int(p), int(q)) for p, q in m.get("asks", []))
    t = int(m["t"])
    return Observation(
        t=t,
        best_bid=bids[0][0] if bids else None,
        best_ask=asks[0][0] if asks else None,
        bids=bids,
        asks=asks,
        trades=tuple(TradePrint(int(x.get("t", t)), int(x["price"]), int(x["qty"]), _side(x["side"]))
                     for x in m.get("trades", [])),
        fills=tuple(OwnFill(int(x.get("t", t)), int(x["order_id"]), _side(x["side"]), int(x["price"]), int(x["qty"]),
                            bool(x.get("is_maker", True))) for x in m.get("fills", [])),
        rejects=(),
        open_orders=tuple(OpenOrderView(int(x["order_id"]), _side(x["side"]), int(x["price"]), int(x["remaining"]))
                          for x in m.get("open_orders", [])),
        position=int(m.get("position", 0)),
        cash=int(m.get("cash", 0)),
        fees_mticks=int(m.get("fees_mticks", 0)),
        max_order_size=int(m.get("max_order_size", 10_000)),
        max_messages_per_step=int(m.get("max_messages_per_step", 1_000)),
    )


def encode_action(a) -> dict:
    if isinstance(a, PlaceOrder):
        return {"op": "place", "side": a.side.name, "price": a.price, "qty": a.qty, "tif": a.tif.value,
                "post_only": a.post_only}
    if isinstance(a, CancelOrder):
        return {"op": "cancel", "order_id": a.order_id}
    if isinstance(a, CancelAll):
        return {"op": "cancel_all"}
    raise TypeError(a)


def serve(inp: IO[str], out: IO[str], strategy: str = "adaptive") -> None:
    strat = make_strategy(strategy)
    started = False

    def emit(obj: dict) -> None:
        out.write(json.dumps(obj) + "\n")
        out.flush()

    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            m = json.loads(line)
            kind = m.get("type")
            if kind == "start":
                strat.on_start(AgentContext(m.get("name", strategy), int(m.get("seed", 0)), int(m.get("steps", 10**6))))
                started = True
                emit({"type": "ready"})
            elif kind == "observation":
                if not started:
                    strat.on_start(AgentContext(strategy, 0, 10**6))
                    started = True
                obs = parse_observation(m)
                emit({"type": "actions", "t": obs.t, "actions": [encode_action(a) for a in strat.on_step(obs)]})
            elif kind == "end":
                emit({"type": "diagnostics", **{k: v for k, v in strat.diagnostics().items() if k != "telemetry"}})
                break
            else:
                emit({"type": "error", "error": f"unknown message type {kind!r}"})
        except Exception as e:  # never crash the trading loop on one bad message
            emit({"type": "error", "error": f"{type(e).__name__}: {e}"})
