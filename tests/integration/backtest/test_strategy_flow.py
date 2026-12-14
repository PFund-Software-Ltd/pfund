"""End-to-end strategy backtesting flows with multi-component hierarchies.

Foundation architecture:
    strategy
    ├── model
    │   └── model_feature
    └── strategy_feature

Exercises combinations of df_form (wide/long), multiple products (BTC, ETH),
multiple resolutions (1m, 5m, 1h), model frameworks (sklearn, pytorch),
TA-Lib indicators, model load modes (auto/explicit/manual), data ranges,
and dataset splits (none, holdout, walk-forward CV).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from pfund.backtest.cv.recipe import DatasetSplitsDict

import datetime
import warnings

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
import talib
import torch
import torch.nn as nn
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal, assert_series_equal
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

import pfund as pf
from pfund.backtest._mixins.backtest_mixin import BacktestMixin
from pfund.backtest._mixins.portfolio_backtest_mixin import (
    OUTPUT_COLS as PORTFOLIO_OUTPUT_COLS,
)
from pfund.backtest._mixins.product_backtest_mixin import (
    OUTPUT_COLS as PRODUCT_OUTPUT_COLS,
)
from pfund.backtest._mixins.strategy_mixin import BacktestStrategyMixin
from pfund.components.bar_dataframe import KEY_COLS, PIVOT_COLS
from pfund.engines.backtest_engine import BacktestEngine
from pfund.errors import InSampleWarning

# 8 daily grid bars each: enough for holdout (721) and 2-fold WalkForward CV
D1 = ("2026-07-01", "2026-07-08")
# disjoint range after D1: out-of-sample for any model trained on D1
D2 = ("2026-07-09", "2026-07-16")
# shorter range for fast structural / multi-resolution tests
SHORT_RANGE = ("2026-07-01", "2026-07-03")


def _new_session() -> None:
    """Starts a fresh engine session, like a separate script or notebook run."""
    BacktestEngine._remove_singleton()


# ---------------------------------------------------------------------------
# Reusable components: features, models, strategies
# ---------------------------------------------------------------------------


class BarRangeFeature(pf.Feature):
    """Computes (high - low) / close + 1e-6; works in both long and wide form."""

    def transform(self, X: pl.DataFrame) -> pl.Series:
        if "close" in X.columns:
            return ((X["high"] - X["low"]) / X["close"] + 1e-6).alias("bar_range")
        close_col = next(c for c in X.columns if c.endswith(":close"))
        high_col = close_col.replace(":close", ":high")
        low_col = close_col.replace(":close", ":low")
        return ((X[high_col] - X[low_col]) / X[close_col] + 1e-6).alias("bar_range")


class MomentumFeature(pf.Feature):
    """Computes 1-bar close delta; respects (product, resolution) grouping in long form."""

    def transform(self, X: pl.DataFrame) -> pl.Series:
        if "close" in X.columns:
            return X.select(
                (pl.col("close") - pl.col("close").shift(1))
                .over(PIVOT_COLS)
                .fill_null(0.0)
                .alias("momentum")
            ).to_series()
        close_col = next(c for c in X.columns if c.endswith(":close"))
        return (X[close_col] - X[close_col].shift(1)).fill_null(0.0).alias("momentum")


class BarCloseFeature(pf.Feature):
    """Echoes each bar's close (long form), a distinct value per bar, so a signal shifted by one bar is visible."""

    def transform(self, X: pl.DataFrame) -> pl.Series:
        return X["close"].alias("bar_close")


class TorchLazyLinearNet(nn.Module):
    """LazyLinear network like mytest4.py: infers input feature count on first forward."""

    def __init__(self):
        super().__init__()
        self.linear = nn.LazyLinear(out_features=1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.linear(X)


class ProductBacktestStrategy(pf.Strategy):
    """Runs product-mode vectorized backtesting using both a model signal and a feature signal."""

    def __init__(self, model_col: str, feature_col: str):
        super().__init__()
        self.model_col = model_col
        self.feature_col = feature_col

    def trade(self, X: Any) -> list[Any]:
        return []

    def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
        for product, resolution in X.select("product", "resolution").unique().rows():
            sub = X.filter(
                (pl.col("product") == product) & (pl.col("resolution") == resolution)
            )
            model_sig = sub.get_column(self.model_col)
            feat_sig = sub.get_column(self.feature_col)
            med = model_sig.median()
            buy_cond = (model_sig > med) & feat_sig.is_not_null()
            sell_cond = (model_sig < med) & feat_sig.is_not_null()
            (
                pf.BacktestDataFrame(sub)
                .create_signal(buy_cond, sell_cond)
                .open_position()
                .close_position()
            )
        return pf.BacktestDataFrame(X).backtest()


class PortfolioBacktestStrategy(pf.Strategy):
    """Runs portfolio-mode vectorized backtesting using both a model signal and a feature signal."""

    def __init__(self, model_col: str, feature_col: str):
        super().__init__()
        self.model_col = model_col
        self.feature_col = feature_col

    def trade(self, X: Any) -> list[Any]:
        return []

    def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
        for (product,) in X.select("product").unique().rows():
            sub = X.filter(pl.col("product") == product)
            raw_weight = sub.select(
                pl.when(
                    pl.col(self.model_col).is_not_null()
                    & pl.col(self.feature_col).is_not_null()
                )
                .then(0.5)
                .otherwise(0.0)
                .alias("w")
            ).to_series()
            pf.BacktestDataFrame(sub).create_weight(raw_weight)
        return pf.BacktestDataFrame(X).backtest()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _add_products(
    component: Any,
    products: tuple[str, ...],
    data_config: pf.DataConfig,
    *,
    as_features: bool = True,
) -> None:
    for product in products:
        component.add_data(
            "bybit",
            product,
            as_features=as_features,
            config=data_config,
        )


def _train_sklearn(model: Any, target_offset: float = 0.0) -> None:
    """Fits an sklearn model on its current X (works in both wide and long df_form)."""
    features = model.X.drop([c for c in KEY_COLS if c in model.X.columns])
    if "close" in features.columns:
        close = features.get_column("close")
    else:
        close_col = next(c for c in features.columns if c.endswith(":close"))
        close = features.get_column(close_col)
    y = close.shift(-1) / close - 1.0
    valid = (
        y.is_not_null()
        & features.select(pl.all_horizontal(pl.all().is_not_null())).to_series()
    )
    model.fit(features.filter(valid), y.filter(valid) + target_offset)


def _train_pytorch(model: Any) -> None:
    """Fits a PyTorch model (including LazyLinear) for a few steps on its current X."""
    features = model.X.select(cs.numeric())
    if "close" in features.columns:
        close = features.get_column("close")
    else:
        close_col = next(c for c in features.columns if c.endswith(":close"))
        close = features.get_column(close_col)
    y = close.shift(-1) / close - 1.0
    valid = (
        y.is_not_null()
        & features.select(pl.all_horizontal(pl.all().is_not_null())).to_series()
    )
    X_t = model.to_tensor(features.filter(valid))
    target = torch.tensor(y.filter(valid).to_numpy(), dtype=X_t.dtype).unsqueeze(-1)
    # Initialize lazy params before creating the optimizer
    _ = model.model(X_t)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-14)
    for _ in range(5):
        optimizer.zero_grad()
        nn.functional.mse_loss(model.model(X_t), target).backward()
        optimizer.step()


def _train_model_with_feature(
    data_config: pf.DataConfig,
    *,
    data_range: tuple[str, str] = SHORT_RANGE,
    dataset_splits: Any = None,
    products: tuple[str, ...] = ("BTC_USDT_PERP",),
    model_resolution: str = "5m",
    model_feature_resolution: str = "5m",
    model_df_form: Literal["wide", "long"] = "wide",
    model_feature_df_form: Literal["wide", "long"] = "wide",
    model_factory: Any = LinearRegression,
    is_pytorch: bool = False,
    save_df: bool = True,
) -> tuple[Any, list[str]]:
    """Runs a standalone model backtest for `model -> model_feature`, trains and saves it.

    Returns (model, model_X_columns).
    """
    engine = pf.BacktestEngine(
        mode="vectorized",
        data_range=data_range,
        dataset_splits=dataset_splits,
    )
    model = engine.add_model(
        model_factory(),
        model_resolution,
        name="alpha_model",
        df_form=model_df_form,
    )
    _add_products(model, products, data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        model_feature_resolution,
        name="model_feat",
        df_form=model_feature_df_form,
    )
    _add_products(model_feat, products, data_config)
    engine.run()

    trainer = _train_pytorch if is_pytorch else _train_sklearn
    cols: list[str] = []
    if dataset_splits is None:
        cols = list(model.X.columns)
        trainer(model)
        model.save()
        if save_df:
            model.update_df(model.predict(model.X))
            model.save_df()
    else:
        with engine.use_split("train"):
            cols = list(model.X.columns)
            trainer(model)
            model.save()
        model.reset()
        with engine.use_split("trainval"):
            trainer(model)
            model.save()
    _new_session()
    return model, cols


def _expected_asof_signal(
    parent_X: pl.DataFrame,
    parent_bar: datetime.timedelta,
    child: Any,
    child_bar: datetime.timedelta,
    *,
    available_shift: datetime.timedelta = datetime.timedelta(0),
) -> pl.Series:
    """The child's signal each parent row may see: from the child's latest bar closed by the parent bar's close.

    Built independently of pfund's alignment code, from the child's own signals_df.
    available_shift moves when each child bar becomes available, e.g. -child_bar = one bar of lookahead.
    """
    signals = child.signals_df
    # a long child is matched per product, a wide child is broadcast to every product
    by = ["product"] if "product" in signals.columns else []
    child_df = (
        signals.select(["date", *by, child.name])
        .with_columns(_close=pl.col("date") + child_bar + available_shift)
        .drop("date")
        .sort("_close")
    )
    parent_df = (
        parent_X.select(["date", *by])
        .with_row_index("_row")
        .with_columns(_close=pl.col("date") + parent_bar)
        .sort("_close")
    )
    aligned = parent_df.join_asof(
        child_df, on="_close", by=by or None, strategy="backward"
    )
    return aligned.sort("_row").get_column(child.name)


def _assert_valid_product_backtest_df(df: pl.DataFrame) -> None:
    assert not df.is_empty()
    assert set(PRODUCT_OUTPUT_COLS).issubset(df.columns)
    assert "remark" in df.columns
    assert BacktestStrategyMixin.CHUNK_COL in df.columns
    assert not any(c.startswith("_") for c in df.columns)


def _assert_valid_portfolio_backtest_df(df: pl.DataFrame) -> None:
    assert not df.is_empty()
    assert set(PORTFOLIO_OUTPUT_COLS).issubset(df.columns)
    assert "remark" in df.columns
    assert BacktestStrategyMixin.CHUNK_COL in df.columns
    assert not any(c.startswith("_") for c in df.columns)


# ---------------------------------------------------------------------------
# 1. Foundation: strategy -> (model -> model_feature) + strategy_feature
# ---------------------------------------------------------------------------


def test_foundation_strategy_backtest_end_to_end(
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """Full 3-level hierarchy: strategy -> (model -> model_feat) + strat_feat, with product backtesting."""
    _train_model_with_feature(fake_data_config)

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="strat_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))

    # Passing as_features=False in vectorized mode warns and still keeps OHLC in strategy.X
    warn_spy = mocker.spy(strategy.logger, "warning")
    strategy.add_data(
        "bybit",
        "BTC_USDT_PERP",
        as_features=False,
        config=fake_data_config,
    )
    assert any(
        "as_features set to True" in str(c.args[0]) for c in warn_spy.call_args_list
    )

    model = strategy.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=True,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)

    strat_feat = strategy.add_feature(
        MomentumFeature(),
        "5m",
        name="strat_feat",
        df_form="wide",
    )
    _add_products(strat_feat, ("BTC_USDT_PERP",), fake_data_config)

    engine.run()

    # Strategy sees OHLC + its direct children's signals (not grandchild model_feat)
    assert {"open", "high", "low", "close", "alpha_model", "strat_feat"}.issubset(
        strategy.X.columns
    )
    assert "model_feat" not in strategy.X.columns

    result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(result)
    assert len(result) == len(strategy.X)


def test_foundation_with_pytorch_lazy_linear(fake_data_config: pf.DataConfig):
    """PyTorch nn.LazyLinear model (like mytest4.py) inside strategy -> (model -> feature) + feature."""
    _train_model_with_feature(
        fake_data_config,
        model_factory=TorchLazyLinearNet,
        is_pytorch=True,
    )

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="strat_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    model = strategy.add_model(
        TorchLazyLinearNet(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=True,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)

    strat_feat = strategy.add_feature(
        MomentumFeature(),
        "5m",
        name="strat_feat",
        df_form="wide",
    )
    _add_products(strat_feat, ("BTC_USDT_PERP",), fake_data_config)

    engine.run()
    result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(result)


def test_foundation_with_talib_indicator(fake_data_config: pf.DataConfig):
    """Strategy using TA-Lib pf.Indicator(talib.SMA) alongside model -> model_feat."""
    _train_model_with_feature(fake_data_config)

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="SMA"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    model = strategy.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=True,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)

    # TA-Lib Indicator expects 'close', so use df_form='long' for single-product SMA
    sma = strategy.add_feature(
        pf.Indicator(talib.SMA, timeperiod=3, price="close"),
        "5m",
        df_form="long",
    )
    _add_products(sma, ("BTC_USDT_PERP",), fake_data_config)

    engine.run()
    assert "SMA" in strategy.X.columns
    # Verify SMA matches manual 3-bar rolling mean of close
    expected_sma = strategy.X["close"].rolling_mean(3)
    valid = expected_sma.is_not_null()
    assert_allclose(
        strategy.X.filter(valid)["SMA"].to_numpy(),
        expected_sma.filter(valid).to_numpy(),
    )

    result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(result)


# ---------------------------------------------------------------------------
# 2. Mixing df_form = wide / long across the 3-level hierarchy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_df_form", "model_feat_df_form", "strat_feat_df_form"),
    [
        ("wide", "wide", "wide"),
        ("wide", "long", "long"),
        ("long", "long", "long"),
        ("long", "wide", "wide"),
    ],
    ids=[
        "model=wide_mfeat=wide_sfeat=wide",
        "model=wide_mfeat=long_sfeat=long",
        "model=long_mfeat=long_sfeat=long",
        "model=long_mfeat=wide_sfeat=wide",
    ],
)
def test_df_form_combinations(
    model_df_form: Literal["wide", "long"],
    model_feat_df_form: Literal["wide", "long"],
    strat_feat_df_form: Literal["wide", "long"],
    fake_data_config: pf.DataConfig,
):
    """All wide/long combos across strategy(long) -> (model -> model_feat) + strat_feat."""
    _, model_x_cols = _train_model_with_feature(
        fake_data_config,
        model_df_form=model_df_form,
        model_feature_df_form=model_feat_df_form,
    )

    # Check how model_feat's signal column is named inside model.X
    if model_df_form == "wide" and model_feat_df_form == "long":
        assert "BYBIT_BTC_USDT_PERPETUAL:5_MINUTE:model_feat" in model_x_cols
    else:
        assert "model_feat" in model_x_cols

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="strat_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    model = strategy.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form=model_df_form,
        load=True,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form=model_feat_df_form,
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)

    strat_feat = strategy.add_feature(
        MomentumFeature(),
        "5m",
        name="strat_feat",
        df_form=strat_feat_df_form,
    )
    _add_products(strat_feat, ("BTC_USDT_PERP",), fake_data_config)

    engine.run()

    assert {"alpha_model", "strat_feat"}.issubset(strategy.X.columns)
    assert strategy.X["alpha_model"].null_count() == 0
    assert strategy.X["strat_feat"].null_count() == 0

    result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(result)


# ---------------------------------------------------------------------------
# 3. Mixing products: BTC_USDT_PERP + ETH_USDT_PERP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_df_form", ["wide", "long"])
@pytest.mark.parametrize("backtest_kind", ["product", "portfolio"])
def test_multi_product_strategy_backtest(
    model_df_form: Literal["wide", "long"],
    backtest_kind: Literal["product", "portfolio"],
    fake_data_config: pf.DataConfig,
):
    """Multi-product (BTC + ETH) strategy backtesting in both product and portfolio modes."""
    products = ("BTC_USDT_PERP", "ETH_USDT_PERP")
    _train_model_with_feature(
        fake_data_config,
        products=products,
        model_df_form=model_df_form,
        model_feature_df_form=model_df_form,
    )

    strat_cls = (
        ProductBacktestStrategy
        if backtest_kind == "product"
        else PortfolioBacktestStrategy
    )
    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        strat_cls(model_col="alpha_model", feature_col="strat_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, products, fake_data_config)

    model = strategy.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form=model_df_form,
        load=True,
    )
    _add_products(model, products, fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form=model_df_form,
    )
    _add_products(model_feat, products, fake_data_config)

    strat_feat = strategy.add_feature(
        MomentumFeature(),
        "5m",
        name="strat_feat",
        df_form="long",
    )
    _add_products(strat_feat, products, fake_data_config)

    engine.run()

    seen_products = set(strategy.X["product"].unique().to_list())
    assert seen_products == {"BYBIT_BTC_USDT_PERPETUAL", "BYBIT_ETH_USDT_PERPETUAL"}

    result = strategy.backtest(strategy.X)
    if backtest_kind == "product":
        _assert_valid_product_backtest_df(result)
    else:
        _assert_valid_portfolio_backtest_df(result)
    assert set(result["product"].unique().to_list()) == {"BYBIT_BTC_USDT_PERPETUAL", "BYBIT_ETH_USDT_PERPETUAL"}


def test_asymmetric_products_long_vs_wide_broadcasting(fake_data_config: pf.DataConfig):
    """Strategy trades BTC + ETH; wide BTC-only model broadcasts to both, long ETH-only feature only fills ETH."""
    _train_model_with_feature(
        fake_data_config,
        products=("BTC_USDT_PERP",),
        model_df_form="wide",
        model_feature_df_form="wide",
    )

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="eth_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP", "ETH_USDT_PERP"), fake_data_config)

    # Wide model on BTC only -> broadcast by date to both BTC and ETH rows in strategy.X
    model = strategy.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=True,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)

    # Long feature on ETH only -> non-null for ETH, null for BTC
    eth_feat = strategy.add_feature(
        MomentumFeature(),
        "5m",
        name="eth_feat",
        df_form="long",
    )
    _add_products(eth_feat, ("ETH_USDT_PERP",), fake_data_config)

    engine.run()

    btc_rows = strategy.X.filter(pl.col("product") == "BYBIT_BTC_USDT_PERPETUAL")
    eth_rows = strategy.X.filter(pl.col("product") == "BYBIT_ETH_USDT_PERPETUAL")

    # Wide model signal is broadcast to both products with identical values per date
    assert btc_rows["alpha_model"].null_count() == 0
    assert eth_rows["alpha_model"].null_count() == 0
    assert_allclose(
        btc_rows["alpha_model"].to_numpy(),
        eth_rows["alpha_model"].to_numpy(),
    )

    # Long ETH-only feature is null on BTC rows and non-null on ETH rows
    assert btc_rows["eth_feat"].null_count() == len(btc_rows)
    assert eth_rows["eth_feat"].null_count() == 0

    result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(result)


_PRODUCT_TAGS: dict[str, float] = {
    "BYBIT_BTC_USDT_PERPETUAL": 1.0,
    "BYBIT_ETH_USDT_PERPETUAL": 2.0,
}


class _TaggedLongModel(pf.SKLearnModel[LinearRegression]):
    """Long-form model whose predict() returns close + product tag so rows can be traced."""

    def predict(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> np.ndarray:
        tags = X["product"].replace_strict(_PRODUCT_TAGS)
        return (X["close"] + tags).to_numpy()


class _TaggedWideModel(pf.SKLearnModel[LinearRegression]):
    """Wide-form model whose predict() returns [BTC close + 1, ETH close + 2] as 2 signal columns."""

    def predict(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> np.ndarray:
        btc_col = next(
            c
            for c in X.columns
            if c.startswith("BYBIT_BTC_USDT_PERPETUAL:") and c.endswith(":close")
        )
        eth_col = next(
            c
            for c in X.columns
            if c.startswith("BYBIT_ETH_USDT_PERPETUAL:") and c.endswith(":close")
        )
        return np.column_stack(
            [
                (X[btc_col] + _PRODUCT_TAGS["BYBIT_BTC_USDT_PERPETUAL"]).to_numpy(),
                (X[eth_col] + _PRODUCT_TAGS["BYBIT_ETH_USDT_PERPETUAL"]).to_numpy(),
            ]
        )


@pytest.mark.parametrize("df_form", ["long", "wide"])
@pytest.mark.parametrize("path", ["reused", "recomputed"])
def test_multi_product_model_signals_align_to_strategy_rows(
    df_form: Literal["long", "wide"],
    path: Literal["reused", "recomputed"],
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """Multi-product model signals land on the exact right rows in strategy.X (reused & recomputed)."""
    products = ("BTC_USDT_PERP", "ETH_USDT_PERP")
    model_cls = _TaggedLongModel if df_form == "long" else _TaggedWideModel
    model_name = f"tagged_{df_form}_model"

    def _make_model() -> pf.SKLearnModel[LinearRegression]:
        m = model_cls(LinearRegression())
        if df_form == "wide":
            m.set_signal_cols(["btc_pred", "eth_pred"])
        return m

    # 1) Model session: fit + save (and save_df only on the 'reused' path)
    model_engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    model = model_engine.add_model(
        _make_model(),
        "5m",
        name=model_name,
        df_form=df_form,
    )
    _add_products(model, products, fake_data_config)
    model_engine.run()
    _train_sklearn(model)
    model.save()
    if path == "reused":
        model.update_df(model.predict(model.X))
        model.save_df()
    _new_session()

    # 2) Strategy session: spy on _compute_signals_on_the_fly to verify reused vs recomputed path
    recompute_spy = mocker.spy(BacktestMixin, "_compute_signals_on_the_fly")
    strat_engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = strat_engine.add_strategy(
        ProductBacktestStrategy(
            model_col=model_name if df_form == "long" else "btc_pred",
            feature_col="close",
        ),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, products, fake_data_config)

    child_model = strategy.add_model(
        _make_model(),
        "5m",
        name=model_name,
        df_form=df_form,
        load=True,
    )
    _add_products(child_model, products, fake_data_config)
    strat_engine.run()

    model_recompute_calls = [
        c for c in recompute_spy.call_args_list if c.args[0].name == model_name
    ]
    if path == "reused":
        assert len(model_recompute_calls) == 0
    else:
        assert len(model_recompute_calls) == 1

    X = strategy.X
    assert not X.is_empty()

    if df_form == "long":
        assert X[model_name].null_count() == 0
        expected = (X["close"] + X["product"].replace_strict(_PRODUCT_TAGS)).to_numpy()
        np.testing.assert_array_equal(X[model_name].to_numpy(), expected)

        # Self-check: swapping product tags must fail
        swapped_tags = {
            "BYBIT_BTC_USDT_PERPETUAL": _PRODUCT_TAGS["BYBIT_ETH_USDT_PERPETUAL"],
            "BYBIT_ETH_USDT_PERPETUAL": _PRODUCT_TAGS["BYBIT_BTC_USDT_PERPETUAL"],
        }
        swapped = (X["close"] + X["product"].replace_strict(swapped_tags)).to_numpy()
        assert not np.array_equal(X[model_name].to_numpy(), swapped)
    else:
        assert X["btc_pred"].null_count() == 0
        assert X["eth_pred"].null_count() == 0
        btc_rows = X.filter(pl.col("product") == "BYBIT_BTC_USDT_PERPETUAL").sort("date")
        eth_rows = X.filter(pl.col("product") == "BYBIT_ETH_USDT_PERPETUAL").sort("date")
        assert btc_rows["date"].to_list() == eth_rows["date"].to_list()

        expected_btc = (btc_rows["close"] + _PRODUCT_TAGS["BYBIT_BTC_USDT_PERPETUAL"]).to_numpy()
        expected_eth = (eth_rows["close"] + _PRODUCT_TAGS["BYBIT_ETH_USDT_PERPETUAL"]).to_numpy()

        # Both BTC and ETH rows on each date receive the same broadcast values
        np.testing.assert_array_equal(btc_rows["btc_pred"].to_numpy(), expected_btc)
        np.testing.assert_array_equal(eth_rows["btc_pred"].to_numpy(), expected_btc)
        np.testing.assert_array_equal(btc_rows["eth_pred"].to_numpy(), expected_eth)
        np.testing.assert_array_equal(eth_rows["eth_pred"].to_numpy(), expected_eth)

        # Self-check: swapping btc_pred and eth_pred must fail
        assert not np.array_equal(btc_rows["btc_pred"].to_numpy(), expected_eth)
        assert not np.array_equal(eth_rows["eth_pred"].to_numpy(), expected_btc)

    result = strategy.backtest(X)
    _assert_valid_product_backtest_df(result)


# ---------------------------------------------------------------------------
# 4. Mixing resolutions: 1m, 5m, 1h (and verifying zero lookahead)
# ---------------------------------------------------------------------------


def test_mixed_resolutions_coarser_children_no_lookahead(
    fake_data_config: pf.DataConfig,
):
    """Strategy at 1m, model at 5m (with model_feat at 1h), strategy_feature at 1h."""

    def make_nan_tolerant_reg():
        return make_pipeline(SimpleImputer(strategy="mean"), LinearRegression())

    _train_model_with_feature(
        fake_data_config,
        data_range=SHORT_RANGE,
        model_resolution="5m",
        model_feature_resolution="1h",
        model_df_form="wide",
        model_feature_df_form="wide",
        model_factory=make_nan_tolerant_reg,
    )

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="hourly_feat"),
        "1m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    model = strategy.add_model(
        make_nan_tolerant_reg(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=True,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "1h",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)

    # echoes the 1h close: a distinct value per bar, so a signal shifted by one bar can't go unnoticed
    hourly_feat = strategy.add_feature(
        BarCloseFeature(),
        "1h",
        name="hourly_feat",
        df_form="long",
    )
    _add_products(hourly_feat, ("BTC_USDT_PERP",), fake_data_config)

    engine.run()

    X = strategy.X
    # Every row in strategy.X stays at strategy's 1m spine resolution
    assert X["resolution"].unique().to_list() == ["1_MINUTE"]
    assert {"alpha_model", "hourly_feat"}.issubset(X.columns)

    # Landmarks: a 1m bar sees a child bar only once that bar has closed, i.e. by the 1m bar's own close.
    # The 00:04 1m bar closes at 00:05 with the first 5m bar, the 00:59 one at 01:00 with the first 1h bar.
    def row_at(hour: int, minute: int) -> pl.DataFrame:
        return X.filter(pl.col("date") == datetime.datetime(2026, 7, 1, hour, minute))

    assert row_at(0, 3)["alpha_model"].item() is None
    assert row_at(0, 4)["alpha_model"].item() is not None
    assert row_at(0, 58)["hourly_feat"].item() is None
    # the first 1h bar's close is the close of its last 1m bar
    assert row_at(0, 59)["hourly_feat"].item() == row_at(0, 59)["close"].item()

    # Every row: the child's signal from its latest bar closed by the row's close, no earlier, no later
    one_minute = datetime.timedelta(minutes=1)
    for child, child_bar in (
        (model, datetime.timedelta(minutes=5)),
        (hourly_feat, datetime.timedelta(hours=1)),
    ):
        expected = _expected_asof_signal(X, one_minute, child, child_bar)
        assert_series_equal(X[child.name], expected, check_names=False)
        # self-check: one child bar of lookahead must not match
        with_lookahead = _expected_asof_signal(
            X, one_minute, child, child_bar, available_shift=-child_bar
        )
        assert not X[child.name].equals(with_lookahead, null_equal=True)

    result = strategy.backtest(X)
    _assert_valid_product_backtest_df(result)


def test_mixed_resolutions_finer_child_to_coarser_parent_rejected(
    fake_data_config: pf.DataConfig,
):
    """A child component's resolution cannot be finer than its parent's resolution."""
    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="fast_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    with pytest.raises(ValueError, match="finer than parent"):
        strategy.add_model(
            LinearRegression(),
            "1m",
            name="alpha_model",
            df_form="wide",
        )

    with pytest.raises(ValueError, match="finer than parent"):
        strategy.add_feature(
            MomentumFeature(),
            "1m",
            name="fast_feat",
            df_form="long",
        )


# ---------------------------------------------------------------------------
# 5. Model loading modes: auto (load=True), explicit path, manual (load=False)
# ---------------------------------------------------------------------------


def test_model_load_modes_auto_explicit_and_false(
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """Compares load=True, load=<artifact_path>, and load=False in strategy backtesting."""
    _train_model_with_feature(fake_data_config, data_range=SHORT_RANGE)
    recompute_spy = mocker.spy(BacktestMixin, "_compute_signals_on_the_fly")

    def _run_with_load(load_arg: bool | str, data_range: tuple[str, str]):
        engine = pf.BacktestEngine(mode="vectorized", data_range=data_range)
        strategy = engine.add_strategy(
            ProductBacktestStrategy(model_col="alpha_model", feature_col="strat_feat"),
            "5m",
        )
        strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
        _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)
        model = strategy.add_model(
            LinearRegression(),
            "5m",
            name="alpha_model",
            df_form="wide",
            load=load_arg,
        )
        _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
        model_feat = model.add_feature(
            BarRangeFeature(),
            "5m",
            name="model_feat",
            df_form="wide",
        )
        _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)
        strat_feat = strategy.add_feature(
            MomentumFeature(),
            "5m",
            name="strat_feat",
            df_form="wide",
        )
        _add_products(strat_feat, ("BTC_USDT_PERP",), fake_data_config)
        engine.run()
        return strategy, model

    # 1) load=True on same range: reuses model's saved trading df (only strat_feat is computed)
    strategy, _ = _run_with_load(True, SHORT_RANGE)
    recomputed_names = [c.args[0].name for c in recompute_spy.call_args_list]
    assert "alpha_model" not in recomputed_names
    assert "strat_feat" in recomputed_names
    _assert_valid_product_backtest_df(strategy.backtest(strategy.X))
    _new_session()

    # 2) load=<artifact_path> on same range: loads explicit file and still reuses matching trading df
    recompute_spy.reset_mock()
    strategy, _ = _run_with_load("split=100_1d/train/model.joblib", SHORT_RANGE)
    recompute_spy.assert_not_called()
    _assert_valid_product_backtest_df(strategy.backtest(strategy.X))
    _new_session()

    # 3) load=False without manual load raises during engine.run()
    with pytest.raises(RuntimeError, match="has not been loaded"):
        _run_with_load(False, SHORT_RANGE)


# ---------------------------------------------------------------------------
# 6. Changing data ranges and dataset splits (holdout 721, WalkForward CV)
# ---------------------------------------------------------------------------


def test_strategy_backtest_under_holdout_splits_and_new_data_range(
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """Train model -> model_feat under holdout 721 on D1; backtest strategy on D1 splits and OOS on D2."""
    _train_model_with_feature(
        fake_data_config,
        data_range=D1,
        dataset_splits=721,
    )
    trainval_path = "split=721_1d/trainval/model.joblib"

    # --- A) Backtest on D1 under holdout 721 ---
    engine = pf.BacktestEngine(
        mode="vectorized",
        data_range=D1,
        dataset_splits=721,
    )
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="strat_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    model = strategy.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=trainval_path,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)
    strat_feat = strategy.add_feature(
        MomentumFeature(),
        "5m",
        name="strat_feat",
        df_form="wide",
    )
    _add_products(strat_feat, ("BTC_USDT_PERP",), fake_data_config)

    engine.run()

    # Accessing strategy.X without use_split() must raise under dataset_splits
    with pytest.raises(RuntimeError, match=r"use_split\(\)"):
        _ = strategy.X

    # Test split is out-of-sample for the trainval model -> no InSampleWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", InSampleWarning)
        with engine.use_split("test"):
            test_result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(test_result)

    # Train split IS in-sample for the trainval model -> emits InSampleWarning
    with (
        pytest.warns(InSampleWarning, match="'train' set"),
        engine.use_split("train"),
    ):
        train_result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(train_result)
    train_end = cast("datetime.datetime", train_result["date"].max())
    test_start = cast("datetime.datetime", test_result["date"].min())
    assert train_end < test_start
    _new_session()

    # --- B) Backtest on disjoint future data range D2 (no split) ---
    recompute_spy = mocker.spy(BacktestMixin, "_compute_signals_on_the_fly")
    engine_d2 = pf.BacktestEngine(mode="vectorized", data_range=D2)
    strategy_d2 = engine_d2.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="strat_feat"),
        "5m",
    )
    strategy_d2.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy_d2, ("BTC_USDT_PERP",), fake_data_config)

    model_d2 = strategy_d2.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=trainval_path,
    )
    _add_products(model_d2, ("BTC_USDT_PERP",), fake_data_config)
    model_feat_d2 = model_d2.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat_d2, ("BTC_USDT_PERP",), fake_data_config)
    strat_feat_d2 = strategy_d2.add_feature(
        MomentumFeature(),
        "5m",
        name="strat_feat",
        df_form="wide",
    )
    _add_products(strat_feat_d2, ("BTC_USDT_PERP",), fake_data_config)

    with warnings.catch_warnings():
        warnings.simplefilter("error", InSampleWarning)
        engine_d2.run()

    # All child components recomputed on the new data range D2
    recomputed = {c.args[0].name for c in recompute_spy.call_args_list}
    assert recomputed == {"alpha_model", "model_feat", "strat_feat"}

    d2_result = strategy_d2.backtest(strategy_d2.X)
    _assert_valid_product_backtest_df(d2_result)
    d2_start = cast("datetime.datetime", d2_result["date"].min())
    assert d2_start >= datetime.datetime(2026, 7, 9, 0, 0)


def test_strategy_backtest_under_walk_forward_cv(fake_data_config: pf.DataConfig):
    """Train model -> model_feat per WalkForward fold, then backtest strategy on each fold's val set."""
    cv_splits: DatasetSplitsDict = {"test": 0.25, "folds": pf.WalkForward(n_splits=2)}

    # 1) Train & save each fold's model
    engine = pf.BacktestEngine(
        mode="vectorized",
        data_range=D1,
        dataset_splits=cv_splits,
    )
    model = engine.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form="wide",
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)
    engine.run()

    num_folds = engine.dataset_splits.num_folds
    assert num_folds == 2
    for fold in range(num_folds):
        model.reset()
        with engine.use_split("train", fold=fold):
            _train_sklearn(model)
            model.save()
    _new_session()

    # 2) For each fold, backtest the strategy on that fold's val set using that fold's model
    val_date_ranges: list[tuple[Any, Any]] = []
    for fold in range(num_folds):
        fold_path = f"split=WalkForward_1d/train/fold={fold}/model.joblib"
        eng = pf.BacktestEngine(
            mode="vectorized",
            data_range=D1,
            dataset_splits=cv_splits,
        )
        strat = eng.add_strategy(
            ProductBacktestStrategy(model_col="alpha_model", feature_col="strat_feat"),
            "5m",
        )
        strat.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
        _add_products(strat, ("BTC_USDT_PERP",), fake_data_config)

        m = strat.add_model(
            LinearRegression(),
            "5m",
            name="alpha_model",
            df_form="wide",
            load=fold_path,
        )
        _add_products(m, ("BTC_USDT_PERP",), fake_data_config)
        mf = m.add_feature(
            BarRangeFeature(),
            "5m",
            name="model_feat",
            df_form="wide",
        )
        _add_products(mf, ("BTC_USDT_PERP",), fake_data_config)
        sf = strat.add_feature(
            MomentumFeature(),
            "5m",
            name="strat_feat",
            df_form="wide",
        )
        _add_products(sf, ("BTC_USDT_PERP",), fake_data_config)

        eng.run()
        with warnings.catch_warnings():
            warnings.simplefilter("error", InSampleWarning)
            with eng.use_split("val", fold=fold):
                res = strat.backtest(strat.X)
        _assert_valid_product_backtest_df(res)
        val_date_ranges.append((res["date"].min(), res["date"].max()))
        _new_session()

    # WalkForward fold 1 val set comes strictly after fold 0 val set
    assert val_date_ranges[0][1] < val_date_ranges[1][0]


def test_chunked_strategy_backtest_matches_each_chunk_backtested_alone(
    fake_data_config: pf.DataConfig,
):
    """num_chunks=2 through real Ray, with a feature shared by the strategy and its model (diamond DAG).

    Chunks are standalone backtests: each must equal its rows backtested alone, and the dfs
    detached around ray.put() must be restored afterwards, the shared feature's included.
    """
    _train_model_with_feature(fake_data_config)

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="model_feat"),
        "5m",
        num_chunks=2,
        num_cpus=2,
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    shared_feat = strategy.add_feature(
        BarRangeFeature(), "5m", name="model_feat", df_form="wide"
    )
    _add_products(shared_feat, ("BTC_USDT_PERP",), fake_data_config)
    model = strategy.add_model(
        LinearRegression(), "5m", name="alpha_model", df_form="wide", load=True
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model.add_feature(shared_feat, "5m", name="model_feat", df_form="wide")

    engine.run()
    X = strategy.X
    shared_signals = shared_feat.signals_df
    model_signals = model.signals_df

    result = strategy.backtest(X)
    _assert_valid_product_backtest_df(result)
    chunk_col = BacktestStrategyMixin.CHUNK_COL
    assert sorted(result[chunk_col].unique().to_list()) == [0, 1]
    # the chunks cover X's rows exactly once, in date order
    assert_frame_equal(result.select("date", "product"), X.select("date", "product"))

    # the dfs detached for Ray are back, the shared feature's included
    assert_frame_equal(strategy.X, X)
    assert_frame_equal(shared_feat.signals_df, shared_signals)
    assert_frame_equal(model.signals_df, model_signals)

    # NOTE: private, switches the same strategy to one chunk to backtest each chunk's rows alone
    cast("BacktestStrategyMixin", strategy)._set_chunking(1, None)
    for chunk_num in (0, 1):
        chunk = result.filter(pl.col(chunk_col) == chunk_num)
        chunk_X = X.filter(
            pl.col("date").is_between(chunk["date"].min(), chunk["date"].max())
        )
        alone = strategy.backtest(chunk_X)
        assert_frame_equal(chunk.drop(chunk_col), alone.drop(chunk_col))


# ---------------------------------------------------------------------------
# 7. Edge cases & bug hunting: diamond DAG, spine-from-child, multi-product Indicator
# ---------------------------------------------------------------------------


def test_shared_feature_instance_across_strategy_and_model(
    fake_data_config: pf.DataConfig,
):
    """Diamond DAG: the same feature instance shared by both strategy and its child model."""
    _train_model_with_feature(fake_data_config)

    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = engine.add_strategy(
        ProductBacktestStrategy(model_col="alpha_model", feature_col="model_feat"),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    shared_feat = BarRangeFeature()
    strat_shared = strategy.add_feature(
        shared_feat,
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(strat_shared, ("BTC_USDT_PERP",), fake_data_config)

    model = strategy.add_model(
        LinearRegression(),
        "5m",
        name="alpha_model",
        df_form="wide",
        load=True,
    )
    _add_products(model, ("BTC_USDT_PERP",), fake_data_config)
    model.add_feature(shared_feat, "5m", name="model_feat", df_form="wide")

    engine.run()

    assert {"alpha_model", "model_feat"}.issubset(strategy.X.columns)
    result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(result)


def test_model_without_own_data_derives_spine_from_child_feature(
    fake_data_config: pf.DataConfig,
):
    """A model with no add_data() of its own derives its bar spine from its same-resolution child feature."""
    # Train standalone model whose only input is model_feat
    engine = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    model = engine.add_model(
        LinearRegression(),
        "5m",
        name="spine_from_child_model",
        df_form="wide",
    )
    model_feat = model.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(model_feat, ("BTC_USDT_PERP",), fake_data_config)
    engine.run()

    features = model.X.drop([c for c in KEY_COLS if c in model.X.columns])
    assert features.columns == ["model_feat"]
    y = features.get_column("model_feat") * 2.0
    model.fit(features, y)
    model.save()
    model.update_df(model.predict(model.X))
    model.save_df()
    _new_session()

    # Now use that model inside a strategy alongside a strategy_feature
    eng2 = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strategy = eng2.add_strategy(
        ProductBacktestStrategy(
            model_col="spine_from_child_model", feature_col="strat_feat"
        ),
        "5m",
    )
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strategy, ("BTC_USDT_PERP",), fake_data_config)

    m2 = strategy.add_model(
        LinearRegression(),
        "5m",
        name="spine_from_child_model",
        df_form="wide",
        load=True,
    )
    mf2 = m2.add_feature(
        BarRangeFeature(),
        "5m",
        name="model_feat",
        df_form="wide",
    )
    _add_products(mf2, ("BTC_USDT_PERP",), fake_data_config)

    sf2 = strategy.add_feature(
        MomentumFeature(),
        "5m",
        name="strat_feat",
        df_form="wide",
    )
    _add_products(sf2, ("BTC_USDT_PERP",), fake_data_config)

    eng2.run()
    result = strategy.backtest(strategy.X)
    _assert_valid_product_backtest_df(result)


def test_talib_indicator_rejects_wide_and_computes_multi_product_long_per_product(
    fake_data_config: pf.DataConfig,
):
    """TA-Lib Indicator defaults to df_form='long', rejects explicit df_form='wide', and computes per product."""
    # 1) Explicit df_form='wide' is rejected with guidance to pass df_form='long'
    eng_wide = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    with pytest.raises(ValueError, match="df_form='long'"):
        eng_wide.add_feature(
            pf.Indicator(talib.SMA, timeperiod=3), "5m", df_form="wide"
        )
    _new_session()

    # 2) Omitting df_form defaults to 'long'; run BTC+ETH together vs each product alone
    def _run_indicator(products: tuple[str, ...]) -> pl.DataFrame:
        eng = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
        sma = eng.add_feature(
            pf.Indicator(talib.SMA, timeperiod=3, price="close"),
            "5m",
        )
        assert sma.df_form == "long"
        _add_products(sma, products, fake_data_config)
        eng.run()
        sigs = sma.to_signals(sma.transform(sma.X))
        df = sma.X.with_columns(pl.Series("SMA", sigs["SMA"]))
        _new_session()
        return df

    both_df = _run_indicator(("BTC_USDT_PERP", "ETH_USDT_PERP"))
    btc_only_df = _run_indicator(("BTC_USDT_PERP",))
    eth_only_df = _run_indicator(("ETH_USDT_PERP",))

    assert_allclose(
        both_df.filter(pl.col("product") == "BYBIT_BTC_USDT_PERPETUAL")["SMA"].to_numpy(),
        btc_only_df["SMA"].to_numpy(),
        equal_nan=True,
    )
    assert_allclose(
        both_df.filter(pl.col("product") == "BYBIT_ETH_USDT_PERPETUAL")["SMA"].to_numpy(),
        eth_only_df["SMA"].to_numpy(),
        equal_nan=True,
    )


def test_custom_product_name_flows_into_dataframes(fake_data_config: pf.DataConfig):
    """add_data(..., product_name=...) sets the 'product' column in X and backtest outputs."""
    eng = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strat = eng.add_strategy(
        ProductBacktestStrategy(model_col="close", feature_col="close"), "1h"
    )
    strat.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    strat.add_data("bybit", "BTC_USDT_PERP", product_name="MY_BTC", config=fake_data_config)
    eng.run()

    assert strat.X["product"].unique().to_list() == ["MY_BTC"]
    res = strat.backtest(strat.X)
    assert res["product"].unique().to_list() == ["MY_BTC"]


@pytest.mark.parametrize("backtest_kind", ["product", "portfolio"])
def test_strategy_update_df_and_save_df_round_trip(
    backtest_kind: Literal["product", "portfolio"],
    fake_data_config: pf.DataConfig,
):
    """strategy.update_df(res) + save_df() + load_df() works in both product and portfolio modes and keeps X clean."""
    products = ("BTC_USDT_PERP", "ETH_USDT_PERP")
    strat_cls = (
        ProductBacktestStrategy
        if backtest_kind == "product"
        else PortfolioBacktestStrategy
    )
    eng = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strat = eng.add_strategy(
        strat_cls(model_col="close", feature_col="close"),
        "1h",
        name=f"saved_{backtest_kind}_strat",
    )
    strat.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strat, products, fake_data_config)
    eng.run()

    orig_x = strat.X
    res = strat.backtest(orig_x)
    strat.update_df(res)
    strat.save_df()

    # strategy.X remains pure input features and can be backtested again
    assert_frame_equal(strat.X, orig_x)
    expected_sig_col = "signal" if backtest_kind == "product" else "weight"
    assert strat.get_signal_cols() == [expected_sig_col]
    assert expected_sig_col in strat.signals_df.columns
    assert_frame_equal(strat.load_df().collect(), res.sort("chunk_num", "date", "product"))


def test_multi_product_multi_resolution_with_multi_output_talib_macd(
    fake_data_config: pf.DataConfig,
):
    """5m long strategy -> 15m wide model -> 1h long multi-output MACD + 1h long SMA on BTC+ETH."""
    products = ("BTC_USDT_PERP", "ETH_USDT_PERP")

    def make_reg():
        return make_pipeline(SimpleImputer(strategy="mean"), LinearRegression())

    # 1) Train 15m wide model consuming 1h long MACD across BTC+ETH
    eng1 = pf.BacktestEngine(mode="vectorized", data_range=D1)
    m1 = eng1.add_model(make_reg(), "15m", name="multi_res_macd_model", df_form="wide")
    _add_products(m1, products, fake_data_config)
    macd1 = m1.add_feature(
        pf.Indicator(talib.MACD, fastperiod=3, slowperiod=6, signalperiod=2),
        "1h",
        name="macd_1h",
    )
    _add_products(macd1, products, fake_data_config)
    eng1.run()

    macd_cols = [c for c in m1.X.columns if "macd" in c]
    assert len(macd_cols) == 6
    _train_sklearn(m1)
    m1.save()
    m1.update_df(m1.predict(m1.X))
    m1.save_df()
    _new_session()

    # 2) Use in 5m long strategy on BTC+ETH with 1h long SMA
    eng2 = pf.BacktestEngine(mode="vectorized", data_range=D1)
    strat = eng2.add_strategy(
        ProductBacktestStrategy(model_col="multi_res_macd_model", feature_col="sma_1h"),
        "5m",
    )
    strat.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strat, products, fake_data_config)

    m2 = strat.add_model(
        make_reg(), "15m", name="multi_res_macd_model", df_form="wide", load=True
    )
    _add_products(m2, products, fake_data_config)
    macd2 = m2.add_feature(
        pf.Indicator(talib.MACD, fastperiod=3, slowperiod=6, signalperiod=2),
        "1h",
        name="macd_1h",
    )
    _add_products(macd2, products, fake_data_config)

    sma_1h = strat.add_feature(
        pf.Indicator(talib.SMA, timeperiod=3), "1h", name="sma_1h"
    )
    _add_products(sma_1h, products, fake_data_config)

    eng2.run()

    first_ts = strat.X["date"].min()
    first_rows = strat.X.filter(pl.col("date") == first_ts)
    assert len(first_rows) == 2
    assert first_rows["multi_res_macd_model"].null_count() == 2
    assert first_rows["sma_1h"].null_count() == 2
    _assert_valid_product_backtest_df(strat.backtest(strat.X))


def test_top_level_feature_save_df_is_reused_by_strategy(
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """Standalone engine.add_feature() -> update_df() -> save_df() is reused by a strategy without recomputation."""
    products = ("BTC_USDT_PERP", "ETH_USDT_PERP")
    eng1 = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    sma1 = eng1.add_feature(
        pf.Indicator(talib.SMA, timeperiod=3), "5m", name="reused_sma3"
    )
    _add_products(sma1, products, fake_data_config)
    eng1.run()
    sma1.update_df(sma1.transform(sma1.X))
    sma1.save_df()
    _new_session()

    recompute_spy = mocker.spy(BacktestMixin, "_compute_signals_on_the_fly")
    eng2 = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strat = eng2.add_strategy(
        ProductBacktestStrategy(model_col="close", feature_col="reused_sma3"), "5m"
    )
    strat.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strat, products, fake_data_config)
    sma2 = strat.add_feature(
        pf.Indicator(talib.SMA, timeperiod=3), "5m", name="reused_sma3"
    )
    _add_products(sma2, products, fake_data_config)
    eng2.run()

    recompute_spy.assert_not_called()
    assert "reused_sma3" in strat.X.columns
    _assert_valid_product_backtest_df(strat.backtest(strat.X))


def test_diamond_dag_shared_model_across_resolutions_under_splits(
    fake_data_config: pf.DataConfig,
):
    """Strategy(5m) -> ParentModel(5m) + shared LeafModel(15m) under 721 emits each InSampleWarning once."""

    def make_reg():
        return make_pipeline(SimpleImputer(strategy="mean"), LinearRegression())

    leaf_path = "split=721_1d/train/model.joblib"

    eng_leaf = pf.BacktestEngine(mode="vectorized", data_range=D1, dataset_splits=721)
    leaf = eng_leaf.add_model(make_reg(), "15m", name="leaf_m", df_form="wide")
    _add_products(leaf, ("BTC_USDT_PERP",), fake_data_config)
    eng_leaf.run()
    with eng_leaf.use_split("train"):
        _train_sklearn(leaf)
        leaf.save()
    _new_session()

    eng_parent = pf.BacktestEngine(mode="vectorized", data_range=D1, dataset_splits=721)
    pm = eng_parent.add_model(make_reg(), "5m", name="parent_m", df_form="wide")
    _add_products(pm, ("BTC_USDT_PERP",), fake_data_config)
    lc = pm.add_model(
        make_reg(), "15m", name="leaf_m", df_form="wide", load=leaf_path
    )
    _add_products(lc, ("BTC_USDT_PERP",), fake_data_config)
    eng_parent.run()
    with eng_parent.use_split("train"):
        _train_sklearn(pm)
        pm.save()
    _new_session()

    eng_s = pf.BacktestEngine(mode="vectorized", data_range=D1, dataset_splits=721)
    strat = eng_s.add_strategy(
        ProductBacktestStrategy(model_col="parent_m", feature_col="leaf_m"), "5m"
    )
    strat.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_products(strat, ("BTC_USDT_PERP",), fake_data_config)

    shared_leaf = strat.add_model(
        make_reg(), "15m", name="leaf_m", df_form="wide", load=leaf_path
    )
    _add_products(shared_leaf, ("BTC_USDT_PERP",), fake_data_config)

    parent_m = strat.add_model(
        make_reg(), "5m", name="parent_m", df_form="wide", load=leaf_path
    )
    _add_products(parent_m, ("BTC_USDT_PERP",), fake_data_config)
    parent_m.add_model(shared_leaf)
    eng_s.run()

    with warnings.catch_warnings():
        warnings.simplefilter("error", InSampleWarning)
        with eng_s.use_split("test"):
            assert {"leaf_m", "parent_m"}.issubset(strat.X.columns)
            _assert_valid_product_backtest_df(strat.backtest(strat.X))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InSampleWarning)
        with eng_s.use_split("trainval"):
            pass
    in_sample = [w for w in caught if issubclass(w.category, InSampleWarning)]
    assert len(in_sample) == 2


def test_declarative_component_hooks_end_to_end(fake_data_config: pf.DataConfig):
    """Declarative add_accounts(), add_datas(), and add_features() hooks work end-to-end."""
    cfg = fake_data_config

    class HookFeature(pf.Feature):
        def add_datas(self):
            self.add_data("bybit", "BTC_USDT_PERP", config=cfg)

        def transform(self, X: pl.DataFrame) -> pl.Series:
            close_col = next(c for c in X.columns if c.endswith(":close"))
            return (X[close_col] * 0.01).alias("hook_feat")

    class HookStrategy(pf.Strategy):
        def add_accounts(self):
            self.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))

        def add_datas(self):
            self.add_data("bybit", "BTC_USDT_PERP", config=cfg)

        def add_features(self):
            self.add_feature(HookFeature(), "1h", name="hook_f")

        def trade(self, X: Any) -> list[Any]:
            return []

        def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
            med = X["hook_f"].median()
            return (
                pf.BacktestDataFrame(X)
                .create_signal(X["hook_f"] > med, X["hook_f"] < med)
                .open_position()
                .close_position()
                .backtest()
            )

    eng = pf.BacktestEngine(mode="vectorized", data_range=SHORT_RANGE)
    strat = eng.add_strategy(HookStrategy(), "1h")
    eng.run()
    assert "hook_f" in strat.X.columns
    _assert_valid_product_backtest_df(strat.backtest(strat.X))
