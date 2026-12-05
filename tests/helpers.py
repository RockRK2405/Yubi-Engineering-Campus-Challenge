from mmagent.core.types import Observation, OpenOrderView, Side, TradePrint


def make_obs(t=1, bids=((99, 10),), asks=((101, 10),), trades=(), fills=(), open_orders=(), position=0,
             cash=0, fees=0, max_order_size=10_000, max_msgs=1_000):
    bids, asks = tuple(bids), tuple(asks)
    return Observation(
        t=t,
        best_bid=bids[0][0] if bids else None,
        best_ask=asks[0][0] if asks else None,
        bids=bids, asks=asks, trades=tuple(trades), fills=tuple(fills), rejects=(),
        open_orders=tuple(open_orders), position=position, cash=cash, fees_mticks=fees,
        max_order_size=max_order_size, max_messages_per_step=max_msgs,
    )


def oo(oid, side, price, rem):
    return OpenOrderView(oid, side, price, rem)


def tp(t, price, qty, side):
    return TradePrint(t, price, qty, side)


__all__ = ["make_obs", "oo", "tp", "Side"]
