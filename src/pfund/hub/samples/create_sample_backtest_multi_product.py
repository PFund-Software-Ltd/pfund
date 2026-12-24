"""Builds sample_backtest_multi_product.parquet: a made-up backtested dataframe with three different products.

Same strategy and simulated prices as create_sample_backtest.py, see there. The products differ on purpose:

    product                          | multiplier | settled in | bars
    SAMPLE_BTC_USDT_PERPETUAL        | 1          | USDT       | every day, same as sample_backtest.parquet
    SAMPLE_ETH_USD_INVERSE_PERPETUAL | 10         | ETH        | every day, inverse contract
    SAMPLE_MES_USD_FUTURE            | 5          | USD        | weekdays only, starts 6 months later
"""

import datetime
from pathlib import Path

import polars as pl
from create_sample_backtest import fill_orders, simulate_bars


def scale_prices(bars: pl.DataFrame, product: str, start_price: float, power: float = 1.0) -> pl.DataFrame:
    """Turn the simulated BTC prices, which start at 30,000, into another product's. A power below 1 calms the moves."""
    return bars.with_columns(
        pl.lit(product).alias("product"),
        *(
            (start_price * (pl.col(x) / 30_000) ** power).round(2).alias(x)
            for x in ("open", "high", "low", "close")
        ),
    )


def backtest(bars: pl.DataFrame, quantity: float) -> pl.DataFrame:
    """fill_orders() trades 1 contract. The quantity only scales the sizes."""
    return fill_orders(bars).with_columns(pl.col("order_size", "trade_size", "position") * quantity)


if __name__ == "__main__":
    btc = simulate_bars()
    eth = scale_prices(simulate_bars(seed=7), "SAMPLE_ETH_USD_INVERSE_PERPETUAL", 2_000)
    mes = scale_prices(simulate_bars(seed=11), "SAMPLE_MES_USD_FUTURE", 4_000, power=0.4).filter(
        pl.col("date").dt.weekday() <= 5, pl.col("date") >= datetime.datetime(2022, 7, 1)
    )
    df = pl.concat([backtest(btc, 1), backtest(eth, 3_000), backtest(mes, 3)]).sort("chunk_num", "date", "product")
    path = Path(__file__).with_name("sample_backtest_multi_product.parquet")
    df.write_parquet(path)
    print(path, df.shape)
