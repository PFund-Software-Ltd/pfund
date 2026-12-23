"""Builds sample_backtest.parquet: a made-up backtested dataframe in pfund's output format.

The pfund_official/backtest_analysis notebook shows it when it is opened without parameters.

Four full calendar years of simulated daily bars. The strategy: 5/20 SMA crossover, long on a cross up,
short on a cross down, 1 contract, 8% stop loss, orders filled at the previous close.
"""

import datetime
from pathlib import Path

import numpy as np
import polars as pl

# not earlier: the report converts USDT to USD with Coinbase rates, which start on 2021-05-04
START, END = datetime.datetime(2022, 1, 1), datetime.datetime(2025, 12, 31)
FAST, SLOW, QUANTITY, STOP_LOSS = 5, 20, 1.0, 0.08


def simulate_bars(seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = (END - START).days + 1
    # trends last ~3 months on average and volatility clusters, like a real market
    drift = np.empty(n)
    current = 0.0
    for i in range(n):
        if i == 0 or rng.random() < 1 / 90:
            current = rng.choice([-0.003, 0.0, 0.0035])
        drift[i] = current
    log_vol = np.empty(n)
    log_vol[0] = 0.0
    for i in range(1, n):
        log_vol[i] = 0.95 * log_vol[i - 1] + 0.12 * rng.standard_normal()
    vol = 0.024 * np.exp(log_vol)
    close = 30_000 * np.exp(np.cumsum(drift + vol * rng.standard_t(6, n) * np.sqrt(4 / 6)))
    close = np.round(close, 1)
    # a perpetual trades around the clock, so a bar opens about where the previous one closed
    open_ = np.empty(n)
    open_[0] = 30_000.0
    open_[1:] = np.round(close[:-1] * (1 + rng.normal(0, 0.00005, n - 1)), 1)
    high = np.round(np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.45, n)) * vol), 1)
    low = np.round(np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.45, n)) * vol), 1)
    volume = np.round(60_000 * np.exp(log_vol + rng.normal(0, 0.3, n)), 3)
    return pl.DataFrame(
        {
            "date": pl.datetime_range(START, END, "1d", time_unit="ns", eager=True),
            # not a real venue, so the data can't be mistaken for a real backtest
            "product": ["SAMPLE_BTC_USDT_PERPETUAL"] * n,
            "resolution": ["1_DAY"] * n,
            "open": open_, "high": high, "low": low, "close": close, "volume": volume,
            "n_data_points": pl.Series(np.round(volume * rng.uniform(12, 20, n)), dtype=pl.UInt32),
        }
    )


def fill_orders(bars: pl.DataFrame) -> pl.DataFrame:
    o, h, l, c = (bars[x].to_list() for x in ("open", "high", "low", "close"))
    n = bars.height
    nan = float("nan")

    # +1 on the bar where the fast SMA crosses above the slow one, -1 where it crosses below
    diff = [None if i < SLOW - 1 else sum(c[i - FAST + 1 : i + 1]) / FAST - sum(c[i - SLOW + 1 : i + 1]) / SLOW for i in range(n)]
    signal = [nan] * n
    for i in range(SLOW, n):
        if diff[i] > 0 >= diff[i - 1]:
            signal[i] = 1.0
        elif diff[i] < 0 <= diff[i - 1]:
            signal[i] = -1.0

    cols = ("order_price", "order_size", "trade_price", "trade_size", "position", "avg_price", "stop_price")
    out = {x: [nan] * n for x in cols}
    remark = []
    position, avg_price, last_signal = 0.0, nan, None
    for i in range(n):
        previous_position = position
        order = out["order_size"][i - 1] if i else nan
        size = price = nan
        if position:  # the stop placed at the end of the previous bar is checked before the order
            side = 1 if position > 0 else -1
            stop = avg_price * (1 - side * STOP_LOSS)
            worst = l[i] if side > 0 else h[i]
            stopped = False
            # already through the stop at the previous close -> fill there; through it at the open -> fill at the open
            for at in (c[i - 1], o[i]):
                if not stopped and side * (at - stop) <= 0:
                    stopped, price = True, at
            # a waiting order is a market order, filled before a stop reached during the bar
            if not stopped and order != order and side * (worst - stop) <= 0:
                stopped, price = True, stop
            if stopped:
                size = -position
                out["stop_price"][i - 1] = stop
                remark[i - 1].append("sl")
                position, avg_price = 0.0, nan
        if size != size and order == order:
            size, price = order, c[i - 1]
            position += size
            avg_price = price
        out["trade_size"][i], out["trade_price"][i] = size, price
        out["position"][i], out["avg_price"][i] = position, avg_price

        events = []
        if signal[i] == signal[i]:
            # reverse any open position, plus 1 contract the other way
            out["order_price"][i] = c[i]
            out["order_size"][i] = signal[i] * QUANTITY - position
            if signal[i] != last_signal:
                events.append("sc")
            last_signal = signal[i]
        if (position > 0) - (position < 0) != (previous_position > 0) - (previous_position < 0):
            events.append("pc")
        remark.append(events)

    return bars.with_columns(
        pl.Series("signal", signal, dtype=pl.Float64),
        *(pl.Series(x, out[x], dtype=pl.Float64) for x in cols),
        pl.Series("remark", [",".join(x) for x in remark], dtype=pl.String),
        pl.lit(0, dtype=pl.Int32).alias("chunk_num"),
    )


if __name__ == "__main__":
    df = fill_orders(simulate_bars())
    path = Path(__file__).with_name("sample_backtest.parquet")
    df.write_parquet(path)
    print(path, df.shape)
