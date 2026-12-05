"""Execution layer: turn a desired two-sided quote into a minimal action diff.

* keeps an existing order when it is at the target price (or at most
  ``tolerance`` ticks *less aggressive*): preserves queue priority and keeps
  the message rate low (an order-to-trade ratio regulators and venues watch)
* never keeps an order that is *more* aggressive or *larger* than desired
  (that would silently increase risk)
* pins passive prices one tick inside the opposite *external* touch (book
  minus our own orders) so post-only quotes are not rejected
* emits all cancels before new orders, so the pre-trade gate sees the true
  post-cancel exposure
"""

from __future__ import annotations

from ..core.types import Action, CancelOrder, Observation, PlaceOrder, Side, TimeInForce
from .pricing import QuotePlan
from .signals import external_book


def external_touch(obs: Observation) -> tuple[int | None, int | None]:
    """Best bid/ask excluding our own resting orders."""
    bids, asks = external_book(obs)
    return (bids[0][0] if bids else None), (asks[0][0] if asks else None)


class ExecutionManager:
    def __init__(self, tolerance: int = 1) -> None:
        self.tol = tolerance

    def reconcile(self, plan: QuotePlan | None, obs: Observation) -> list[Action]:
        ext_bb, ext_ba = external_touch(obs)
        targets: dict[Side, tuple[int, int] | None] = {Side.BUY: None, Side.SELL: None}
        if plan is not None:
            if plan.bid_px is not None and plan.bid_size > 0:
                px = plan.bid_px if ext_ba is None else min(plan.bid_px, ext_ba - 1)
                if px > 0:
                    targets[Side.BUY] = (px, plan.bid_size)
            if plan.ask_px is not None and plan.ask_size > 0:
                px = plan.ask_px if ext_bb is None else max(plan.ask_px, ext_bb + 1)
                targets[Side.SELL] = (px, plan.ask_size)
            b, a = targets[Side.BUY], targets[Side.SELL]
            if b and a and b[0] >= a[0]:  # pinning collapsed the spread: back off
                targets[Side.BUY] = (a[0] - 1, b[1]) if a[0] - 1 > 0 else None

        cancels: list[Action] = []
        places: list[Action] = []
        for side in (Side.BUY, Side.SELL):
            mine = [o for o in obs.open_orders if o.side is side]
            tgt = targets[side]
            keep_id = None
            if tgt is not None:
                px, size = tgt
                for o in mine:
                    less_aggr = (px - o.price) if side is Side.BUY else (o.price - px)
                    if 0 <= less_aggr <= self.tol and max(1, size // 2) <= o.remaining <= size:
                        keep_id = o.order_id
                        break
            for o in mine:
                if o.order_id != keep_id:
                    cancels.append(CancelOrder(o.order_id))
            if tgt is not None and keep_id is None:
                places.append(PlaceOrder(side, tgt[0], tgt[1], TimeInForce.GTC, True, "quote"))
        return cancels + places
