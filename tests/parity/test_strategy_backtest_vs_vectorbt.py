from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import pfund as pf

vbt = pytest.importorskip("vectorbt")


class _ParityStrategy(pf.Strategy):
    def trade(self, X):
        pass

    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        raise NotImplementedError


@dataclass(frozen=True)
class ParityCase:
    """Pairs a pfund Strategy with its independent vectorbt equivalent."""

    make_strategy: Callable[[], _ParityStrategy]
    run_vbt: Callable[[pl.DataFrame], vbt.Portfolio]


class BaselineStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.with_columns(
            pl.col("close").rolling_mean(2).alias("sma_fast"),
            pl.col("close").rolling_mean(5).alias("sma_slow"),
        )
        buy_cond = (df["sma_fast"] > df["sma_slow"]) & (
            df["sma_fast"].shift(1) <= df["sma_slow"].shift(1)
        )
        sell_cond = (df["sma_fast"] < df["sma_slow"]) & (
            df["sma_fast"].shift(1) >= df["sma_slow"].shift(1)
        )
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position()
            .close_position()
            .backtest()
        )


def run_baseline_vbt(df: pl.DataFrame) -> vbt.Portfolio:
    pdf = df.to_pandas()
    sma_fast = pdf["close"].rolling(2).mean()
    sma_slow = pdf["close"].rolling(5).mean()
    buy_cond = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    sell_cond = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))

    # Align pfund's bar-(i-1) signal -> bar-i fill convention with vectorbt:
    # shift signals forward by 1 bar and fill at prev bar's close (fill_price="close").
    long_entries = buy_cond.shift(1, fill_value=False)
    short_entries = sell_cond.shift(1, fill_value=False)

    return vbt.Portfolio.from_signals(
        close=pdf["close"],
        entries=long_entries,
        short_entries=short_entries,
        price=pdf["close"].shift(1),
        size=1.0,
        size_type="amount",
        upon_opposite_entry="reverse",
        init_cash=np.inf,
        fees=0.0,
        slippage=0.0,
    )


def assert_matches_vectorbt(result_df: pl.DataFrame, vbt_pf: vbt.Portfolio) -> None:
    orders = vbt_pf.get_orders().records
    assert len(orders) > 0, "expected at least one trade in parity backtest"

    # 1. Position at every bar
    pfund_pos = result_df["position"].to_numpy()
    vbt_pos = vbt_pf.assets().to_numpy()
    assert_allclose(pfund_pos, vbt_pos)

    # 2. Signed trade size at every bar
    pfund_trade_size = result_df["trade_size"].to_numpy()
    vbt_trade_size = vbt_pf.asset_flow().to_numpy()
    assert_allclose(np.nan_to_num(pfund_trade_size, nan=0.0), vbt_trade_size)

    # 3. Fill bar indices and fill prices
    pfund_trade_idx = np.flatnonzero(~np.isnan(pfund_trade_size))
    pfund_trade_price = result_df["trade_price"].to_numpy()[pfund_trade_idx]
    assert_array_equal(pfund_trade_idx, orders["idx"])
    assert_allclose(pfund_trade_price, orders["price"])


PARITY_CASES = [
    pytest.param(
        ParityCase(make_strategy=BaselineStrategy, run_vbt=run_baseline_vbt),
        id="baseline",
    ),
]


@pytest.mark.parametrize("case", PARITY_CASES)
def test_product_vectorized_backtesting(
    fake_data_config: pf.DataConfig, case: ParityCase
):
    venue, product, resolution = "bybit", "BTC_USDT_PERP", "1m"
    engine = pf.BacktestEngine(
        name="test_product_vectorized_backtesting",
        mode="vectorized",
        data_range=("2026-07-05", "2026-07-10"),
    )
    strategy = engine.add_strategy(case.make_strategy(), resolution=resolution)
    strategy.add_account(pf.SimulatedAccount(venue=venue, balances={"USDT": 1_000_000}))
    strategy.add_data(venue, product, as_features=True, config=fake_data_config)
    engine.run()

    result_df = strategy.backtest(strategy.X)
    assert not result_df.is_empty()

    vbt_pf = case.run_vbt(strategy.X)
    assert_matches_vectorbt(result_df, vbt_pf)
