from __future__ import annotations

from typing import Any

import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import pfund as pf
from pfund.backtest._mixins import product_backtest_mixin
from pfund.backtest._mixins.product_backtest_mixin import ProductBacktestMixin

vbt = pytest.importorskip("vectorbt")


class _ParityStrategy(pf.Strategy):
    use_synthetic_data: bool = False
    test_products: tuple[str, ...] = ("BTC_USDT_PERP",)

    def trade(self, X):
        pass

    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        raise NotImplementedError

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        raise NotImplementedError


def _sma_crossover_pl(df: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
    sma_fast = df["close"].rolling_mean(2)
    sma_slow = df["close"].rolling_mean(5)
    buy_cond = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    sell_cond = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
    return buy_cond, sell_cond


def _sma_crossover_pd(pdf: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    sma_fast = pdf["close"].rolling(2).mean()
    sma_slow = pdf["close"].rolling(5).mean()
    buy_cond = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    sell_cond = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
    return buy_cond, sell_cond


def _zscore_pl(df: pl.DataFrame, window: int = 5) -> pl.Series:
    mean = df["close"].rolling_mean(window)
    std = df["close"].rolling_std(window)
    return ((df["close"] - mean) / std).fill_nan(None)


def _zscore_pd(pdf: pd.DataFrame, window: int = 5) -> pd.Series:
    mean = pdf["close"].rolling(window).mean()
    std = pdf["close"].rolling(window).std()
    return (pdf["close"] - mean) / std


def _sma_state_pl(df: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
    sma_fast = df["close"].rolling_mean(2)
    sma_slow = df["close"].rolling_mean(5)
    return sma_fast > sma_slow, sma_fast < sma_slow


def _sma_state_pd(pdf: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    sma_fast = pdf["close"].rolling(2).mean()
    sma_slow = pdf["close"].rolling(5).mean()
    return sma_fast > sma_slow, sma_fast < sma_slow


def _make_synthetic_ohlcv(
    products: tuple[str, ...] = ("BTC_USDT_PERP",),
) -> pl.DataFrame:
    """Deterministic 40-bar OHLCV with realistic 2-6% swings for stop & multi-product tests.

    Each wave makes a post-entry favorable move before reversing so trailing-stop
    peaks/troughs occur after the entry bar (pfund updates trailing-stop best price
    on the entry bar itself, whereas vectorbt starts updating on the bar after entry).
    Bar 23 intentionally gaps down at the open to exercise the gap-through-stop path.
    Additional products get distinct mirrored price paths, interleaved by date.
    """
    base_closes = [
        # Wave 1 (bars 0-9): long at bar 0 -> climbs to 106, then drops to 95
        100.0,
        100.5,
        102.0,
        104.5,
        106.0,
        103.5,
        100.0,
        97.0,
        95.5,
        95.0,
        # Wave 2 (bars 10-19): short at bar 10 -> dips to 94.0, bounces to 101, falls to 93
        95.0,
        95.0,
        94.0,
        97.5,
        101.0,
        98.5,
        96.0,
        94.0,
        93.0,
        94.0,
        # Wave 3 (bars 20-29): long at bar 20 -> ticks up to 96.0, gaps down at bar 23, rallies to 107
        95.0,
        95.0,
        96.0,
        91.0,
        91.0,
        96.5,
        100.0,
        103.5,
        107.0,
        104.0,
        # Wave 4 (bars 30-39): short at bar 30 -> falls to 94 (TP/trail), rebounds to 100
        103.0,
        102.5,
        100.0,
        97.0,
        94.5,
        94.0,
        96.5,
        98.5,
        99.5,
        100.0,
    ]
    n = len(base_closes)
    start = datetime.datetime(2026, 7, 1)
    frames: list[pl.DataFrame] = []
    for idx, product in enumerate(products):
        closes = (
            base_closes if idx == 0 else [200.0 - c + idx * 5.0 for c in base_closes]
        )
        opens = [closes[0], *closes[:-1]]
        if idx == 0:
            opens[23] = 91.5  # gap below long SL (92.15) and trailing stop (93.508)
        highs = [max(o, c) + 0.4 for o, c in zip(opens, closes, strict=True)]
        lows = [min(o, c) - 0.4 for o, c in zip(opens, closes, strict=True)]
        frames.append(
            pl.DataFrame(
                {
                    "date": [start + datetime.timedelta(minutes=i) for i in range(n)],
                    "product": [product] * n,
                    "resolution": ["1m"] * n,
                    "open": opens,
                    "high": highs,
                    "low": lows,
                    "close": closes,
                    "volume": [1000.0] * n,
                }
            )
        )
    return pl.concat(frames).sort(["date", "product"])


def _stop_pulses_pl(n: int) -> tuple[pl.Series, pl.Series]:
    buy = np.zeros(n, dtype=bool)
    sell = np.zeros(n, dtype=bool)
    buy[[0, 20]] = True
    sell[[10, 30]] = True
    return pl.Series(buy), pl.Series(sell)


def _stop_pulses_pd(pdf: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    n = len(pdf)
    buy = np.zeros(n, dtype=bool)
    sell = np.zeros(n, dtype=bool)
    buy[[0, 20]] = True
    sell[[10, 30]] = True
    return pd.Series(buy, index=pdf.index), pd.Series(sell, index=pdf.index)


def _vbt_from_signals(close: pd.Series | pd.DataFrame, **kwargs: Any) -> vbt.Portfolio:
    params: dict[str, Any] = {
        "size": 1.0,
        "size_type": "amount",
        "init_cash": np.inf,
        "fees": 0.0,
        "slippage": 0.0,
        **kwargs,
    }
    return vbt.Portfolio.from_signals(close=close, **params)


class BaselineStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _sma_crossover_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position()
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        buy_cond, sell_cond = _sma_crossover_pd(pdf)
        # Align pfund's bar-(i-1) signal -> bar-i fill convention with vectorbt:
        # shift signals forward by 1 bar and fill at prev bar's close (fill_price="close").
        return _vbt_from_signals(
            pdf["close"],
            entries=buy_cond.shift(1, fill_value=False),
            short_entries=sell_cond.shift(1, fill_value=False),
            price=pdf["close"].shift(1),
            upon_opposite_entry="reverse",
        )


class FillOpenStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _sma_crossover_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position(fill_price="open")
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        buy_cond, sell_cond = _sma_crossover_pd(pdf)
        return _vbt_from_signals(
            pdf["close"],
            entries=buy_cond.shift(1, fill_value=False),
            short_entries=sell_cond.shift(1, fill_value=False),
            price=pdf["open"],
            upon_opposite_entry="reverse",
        )


class LongOnlyCloseLongStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _sma_crossover_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, close_long_condition=sell_cond)
            .open_position()
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        buy_cond, sell_cond = _sma_crossover_pd(pdf)
        return _vbt_from_signals(
            pdf["close"],
            entries=buy_cond.shift(1, fill_value=False),
            exits=sell_cond.shift(1, fill_value=False),
            price=pdf["close"].shift(1),
        )


class ShortOnlyCloseShortStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _sma_crossover_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(sell_condition=sell_cond, close_short_condition=buy_cond)
            .open_position()
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        buy_cond, sell_cond = _sma_crossover_pd(pdf)
        return _vbt_from_signals(
            pdf["close"],
            short_entries=sell_cond.shift(1, fill_value=False),
            short_exits=buy_cond.shift(1, fill_value=False),
            price=pdf["close"].shift(1),
        )


class MeanReversion4SignalsStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        z = _zscore_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(
                buy_condition=z < -1.0,
                sell_condition=z > 1.0,
                close_long_condition=(z > 0.0) & (z <= 1.0),
                close_short_condition=(z < 0.0) & (z >= -1.0),
            )
            .open_position()
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        z = _zscore_pd(pdf)
        return _vbt_from_signals(
            pdf["close"],
            entries=(z < -1.0).shift(1, fill_value=False),
            short_entries=(z > 1.0).shift(1, fill_value=False),
            exits=((z > 0.0) & (z <= 1.0)).shift(1, fill_value=False),
            short_exits=((z < 0.0) & (z >= -1.0)).shift(1, fill_value=False),
            price=pdf["close"].shift(1),
            upon_opposite_entry="reverse",
        )


class CloseAnySignalZeroStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        z = _zscore_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(
                buy_condition=z < -1.0,
                sell_condition=z > 1.0,
                close_condition=(z >= -0.3) & (z <= 0.3),
            )
            .open_position()
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        z = _zscore_pd(pdf)
        close_cond = ((z >= -0.3) & (z <= 0.3)).shift(1, fill_value=False)
        return _vbt_from_signals(
            pdf["close"],
            entries=(z < -1.0).shift(1, fill_value=False),
            short_entries=(z > 1.0).shift(1, fill_value=False),
            exits=close_cond,
            short_exits=close_cond,
            price=pdf["close"].shift(1),
            upon_opposite_entry="reverse",
        )


class ScaleInFirstOnlyFalseStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _sma_state_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(
                buy_condition=buy_cond, sell_condition=sell_cond, first_only=False
            )
            .open_position(order_quantity=2.0, first_only=False)
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        buy_cond, sell_cond = _sma_state_pd(pdf)
        return _vbt_from_signals(
            pdf["close"],
            entries=buy_cond.shift(1, fill_value=False),
            short_entries=sell_cond.shift(1, fill_value=False),
            price=pdf["close"].shift(1),
            size=2.0,
            accumulate="addonly",
            upon_opposite_entry="reverse",
        )


class StateSignalFirstOnlyTrueStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _sma_state_pl(df)
        return (
            pf.BacktestDataFrame(df)
            .create_signal(
                buy_condition=buy_cond, sell_condition=sell_cond, first_only=False
            )
            .open_position(first_only=True)
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        buy_cond, sell_cond = _sma_state_pd(pdf)
        return _vbt_from_signals(
            pdf["close"],
            entries=buy_cond.shift(1, fill_value=False),
            short_entries=sell_cond.shift(1, fill_value=False),
            price=pdf["close"].shift(1),
            accumulate=False,
            upon_opposite_entry="reverse",
        )


class VariableOrderQuantityStrategy(_ParityStrategy):
    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _sma_crossover_pl(df)
        qty = pl.Series([float((i % 3) + 1) for i in range(len(df))])
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position(order_quantity=qty)
            .close_position()
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        buy_cond, sell_cond = _sma_crossover_pd(pdf)
        qty = pd.Series([float((i % 3) + 1) for i in range(len(pdf))], index=pdf.index)
        return _vbt_from_signals(
            pdf["close"],
            entries=buy_cond.shift(1, fill_value=False),
            short_entries=sell_cond.shift(1, fill_value=False),
            price=pdf["close"].shift(1),
            size=qty.shift(1),
            upon_opposite_entry="reverse",
        )


def _run_stop_vbt(df: pl.DataFrame, **stop_kwargs) -> vbt.Portfolio:
    pdf = df.to_pandas()
    buy_cond, sell_cond = _stop_pulses_pd(pdf)
    return _vbt_from_signals(
        pdf["close"],
        open=pdf["open"],
        high=pdf["high"],
        low=pdf["low"],
        entries=buy_cond.shift(1, fill_value=False),
        short_entries=sell_cond.shift(1, fill_value=False),
        price=pdf["close"].shift(1),
        stop_entry_price="fillprice",
        stop_exit_price="stopmarket",
        upon_opposite_entry="reverse",
        **stop_kwargs,
    )


class StopLossStrategy(_ParityStrategy):
    use_synthetic_data = True

    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _stop_pulses_pl(len(df))
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position()
            .close_position(stop_loss=0.03)
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        return _run_stop_vbt(df, sl_stop=0.03)


class TakeProfitStrategy(_ParityStrategy):
    use_synthetic_data = True

    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _stop_pulses_pl(len(df))
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position()
            .close_position(take_profit=0.04)
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        return _run_stop_vbt(df, tp_stop=0.04)


class TrailingStopStrategy(_ParityStrategy):
    use_synthetic_data = True

    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _stop_pulses_pl(len(df))
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position()
            .close_position(trailing_stop=0.03)
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        return _run_stop_vbt(df, sl_stop=0.03, sl_trail=True)


class StopLossAndTakeProfitStrategy(_ParityStrategy):
    use_synthetic_data = True

    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        buy_cond, sell_cond = _stop_pulses_pl(len(df))
        return (
            pf.BacktestDataFrame(df)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position()
            .close_position(stop_loss=0.03, take_profit=0.04)
            .backtest()
        )

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        return _run_stop_vbt(df, sl_stop=0.03, tp_stop=0.04)


class MultiProductStrategy(_ParityStrategy):
    use_synthetic_data = True
    test_products = ("BTC_USDT_PERP", "ETH_USDT_PERP")

    def backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        first_product = sorted(df["product"].unique().to_list())[0]
        for product, resolution in (
            df.select("product", "resolution").unique().sort("product").rows()
        ):
            sub_df = df.filter(
                pl.col("product") == product, pl.col("resolution") == resolution
            )
            buy_cond, sell_cond = _sma_crossover_pl(sub_df)
            qty = 1.0 if product == first_product else 2.0
            (
                pf.BacktestDataFrame(sub_df)
                .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
                .open_position(order_quantity=qty)
                .close_position()
            )
        return pf.BacktestDataFrame(df).backtest()

    @staticmethod
    def run_vbt(df: pl.DataFrame) -> vbt.Portfolio:
        pdf = df.to_pandas()
        close = pdf.pivot(index="date", columns="product", values="close").sort_index()
        sma_fast = close.rolling(2).mean()
        sma_slow = close.rolling(5).mean()
        buy_cond = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
        sell_cond = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
        first_product = sorted(close.columns)[0]
        size = pd.DataFrame(
            {p: 1.0 if p == first_product else 2.0 for p in close.columns},
            index=close.index,
            columns=close.columns,
        )
        return _vbt_from_signals(
            close,
            entries=buy_cond.shift(1, fill_value=False),
            short_entries=sell_cond.shift(1, fill_value=False),
            price=close.shift(1),
            size=size,
            upon_opposite_entry="reverse",
        )


def _assert_single_series_matches(
    result_df: pl.DataFrame,
    vbt_pos: np.ndarray,
    vbt_trade_size: np.ndarray,
    orders: np.ndarray,
) -> None:
    assert len(orders) > 0, "expected at least one trade in parity backtest"

    # 1. Position at every bar
    pfund_pos = result_df["position"].to_numpy()
    assert_allclose(pfund_pos, vbt_pos)

    # 2. Signed trade size at every bar
    pfund_trade_size = result_df["trade_size"].to_numpy()
    assert_allclose(np.nan_to_num(pfund_trade_size, nan=0.0), vbt_trade_size)

    # 3. Fill bar indices and fill prices (and no stray trade_price on non-trade bars)
    pfund_trade_price_full = result_df["trade_price"].to_numpy()
    assert_array_equal(np.isnan(pfund_trade_price_full), np.isnan(pfund_trade_size))
    pfund_trade_idx = np.flatnonzero(~np.isnan(pfund_trade_size))
    pfund_trade_price = pfund_trade_price_full[pfund_trade_idx]
    assert_array_equal(pfund_trade_idx, orders["idx"])
    assert_allclose(pfund_trade_price, orders["price"])


def assert_matches_vectorbt(result_df: pl.DataFrame, vbt_pf: vbt.Portfolio) -> None:
    orders = vbt_pf.get_orders().records
    vbt_assets = vbt_pf.assets()
    vbt_flow = vbt_pf.asset_flow()

    if vbt_assets.ndim == 1:
        _assert_single_series_matches(
            result_df, vbt_assets.to_numpy(), vbt_flow.to_numpy(), orders
        )
        return

    assert len(vbt_assets.columns) > 1
    for col_idx, product in enumerate(vbt_assets.columns):
        prod_df = result_df.filter(pl.col("product") == product).sort("date")
        col_orders = orders[orders["col"] == col_idx]
        _assert_single_series_matches(
            prod_df,
            vbt_assets[product].to_numpy(),
            vbt_flow[product].to_numpy(),
            col_orders,
        )


PARITY_CASES = [
    pytest.param(BaselineStrategy, id="baseline"),
    pytest.param(FillOpenStrategy, id="fill_open"),
    pytest.param(LongOnlyCloseLongStrategy, id="long_only_close_long"),
    pytest.param(ShortOnlyCloseShortStrategy, id="short_only_close_short"),
    pytest.param(MeanReversion4SignalsStrategy, id="mean_reversion_4_signals"),
    pytest.param(CloseAnySignalZeroStrategy, id="close_any_signal_zero"),
    pytest.param(ScaleInFirstOnlyFalseStrategy, id="scale_in_first_only_false"),
    pytest.param(StateSignalFirstOnlyTrueStrategy, id="state_signal_first_only_true"),
    pytest.param(VariableOrderQuantityStrategy, id="variable_order_quantity"),
    pytest.param(StopLossStrategy, id="stop_loss"),
    pytest.param(TakeProfitStrategy, id="take_profit"),
    pytest.param(TrailingStopStrategy, id="trailing_stop"),
    pytest.param(StopLossAndTakeProfitStrategy, id="stop_loss_and_take_profit"),
    pytest.param(MultiProductStrategy, id="multi_product"),
]


@pytest.mark.parametrize("strategy_cls", PARITY_CASES)
def test_product_vectorized_backtesting(
    fake_data_config: pf.DataConfig,
    monkeypatch: pytest.MonkeyPatch,
    strategy_cls: type[_ParityStrategy],
):
    if strategy_cls.use_synthetic_data:
        product_backtest_mixin._clear_registry()
        monkeypatch.setattr(
            pl.DataFrame,
            "create_signal",
            ProductBacktestMixin.create_signal,
            raising=False,
        )
        df = _make_synthetic_ohlcv(strategy_cls.test_products)
        result_df = strategy_cls().backtest(df)
    else:
        venue, resolution = "bybit", "1m"
        engine = pf.BacktestEngine(
            name="test_product_vectorized_backtesting",
            mode="vectorized",
            # one day: the fake price jumps at each new day, holding z-scores extreme for bars in a row,
            # where pfund adds to the position on every repeated signal but vectorbt doesn't
            data_range=("2026-07-01", "2026-07-01"),
        )
        strategy = engine.add_strategy(strategy_cls(), resolution=resolution)
        strategy.add_account(
            pf.SimulatedAccount(venue=venue, balances={"USDT": 1_000_000})
        )
        for product in strategy_cls.test_products:
            strategy.add_data(venue, product, as_features=True, config=fake_data_config)
        engine.run()
        df = strategy.X
        result_df = strategy.backtest(df)

    assert not result_df.is_empty()

    vbt_pf = strategy_cls.run_vbt(df)
    assert_matches_vectorbt(result_df, vbt_pf)
