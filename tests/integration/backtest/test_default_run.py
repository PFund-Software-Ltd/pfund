"""Tests that default_run keeps every component's artifacts across backtests, each validated by its own stamp.

A model backtest saves the model in default_run, a later strategy backtest using it must still find it,
and reuse the model's trading df only if it was computed on the same data range.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

import pytest
from numpy.testing import assert_array_equal
from sklearn.linear_model import LinearRegression

import pfund as pf
from pfund._pfeed_source.component.data_handler import DataArtifactMetadata
from pfund.backtest._mixins.backtest_mixin import BacktestMixin
from pfund.components.bar_dataframe import KEY_COLS
from pfund.engines.backtest_engine import BacktestEngine
from pfund.errors import StaleArtifactError

MODEL_RANGE = ("2026-07-01", "2026-07-05")
OTHER_RANGE = ("2026-07-10", "2026-07-15")


class MyStrategy(pf.Strategy):
    def trade(self, X: Any) -> list[Any]:
        return []


def _add_data(component: Any, data_config: pf.DataConfig) -> None:
    component.add_data("bybit", "BTC_USDT_PERP", as_features=True, config=data_config)


def _train(model: Any) -> None:
    """Fits the model on its X to predict the next bar's return."""
    features = model.X.drop([col for col in KEY_COLS if col in model.X.columns])
    close = features.get_column("FAKE_BTCUSDT:1_MINUTE:close")
    y = close.shift(-1) / close - 1
    has_target = y.is_not_null()
    model.fit(features.filter(has_target), y.filter(has_target))


def _run_model_backtest(data_config: pf.DataConfig) -> tuple[Any, Any]:
    """Trains and saves the model and its trading df in default_run, returns the model and its predictions."""
    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    model = engine.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config)
    engine.run()
    _train(model)
    model.save()
    pred = model.predict(model.X)
    model.update_df(pred)
    model.save_df()
    # another engine is created next, like a new script or notebook session
    BacktestEngine._remove_singleton()
    return model, pred


def _run_strategy_backtest(
    data_config: pf.DataConfig, data_range: tuple[str, str]
) -> Any:
    """Runs a strategy using the same (untrained) model in default_run, returns the model, its weights auto-loaded."""
    engine = pf.BacktestEngine(mode="vectorized", data_range=data_range)
    strategy = engine.add_strategy(MyStrategy(), "1m")
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_data(strategy, data_config)
    model = strategy.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config)
    engine.run()
    return model


@pytest.fixture
def recompute_spy(mocker: MockerFixture) -> Any:
    return mocker.spy(BacktestMixin, "_compute_signals_on_the_fly")


def test_strategy_backtest_keeps_model_and_its_trading_df(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _, pred = _run_model_backtest(fake_data_config)

    model = _run_strategy_backtest(fake_data_config, MODEL_RANGE)

    # the saved weights survived the strategy backtest and were auto-loaded
    assert_array_equal(model.predict(model.X), pred)
    # same data range, setup and code: the model's saved trading df is reused
    recompute_spy.assert_not_called()


def test_strategy_backtest_on_another_range_keeps_weights_and_recomputes_trading_df(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    trained_model, _ = _run_model_backtest(fake_data_config)

    model = _run_strategy_backtest(fake_data_config, OTHER_RANGE)

    # the weights carry no range check: they're loaded and predict as the trained model does
    assert_array_equal(model.predict(model.X), trained_model.predict(model.X))
    # the saved trading df was computed on the model backtest's range, so it's stale and recomputed
    recompute_spy.assert_called_once()
    assert "data range" in recompute_spy.call_args.kwargs["reason"]
    # the recomputed trading df is saved stamped with the new range, so a rerun on it reuses it
    model.load_df()


def test_missing_model_names_the_run_and_split_it_looked_in(
    fake_data_config: pf.DataConfig,
):
    # no model backtest before: nothing is saved in default_run
    with pytest.raises(
        FileNotFoundError,
        match="found no trained model in run 'default_run' under split=100_1d",
    ):
        _run_strategy_backtest(fake_data_config, MODEL_RANGE)


def test_load_df_is_stale_on_another_data_range(
    fake_data_config: pf.DataConfig, monkeypatch: pytest.MonkeyPatch
):
    model, _ = _run_model_backtest(fake_data_config)
    model.load_df()  # the engine's own range: reusable

    monkeypatch.setattr(
        model.context, "data_end", model.context.data_end.replace(day=6)
    )

    with pytest.raises(StaleArtifactError, match="data range"):
        model.load_df()


def test_load_df_is_stale_without_a_data_range_stamp(
    fake_data_config: pf.DataConfig, mocker: MockerFixture
):
    model, _ = _run_model_backtest(fake_data_config)
    data, metadata = model._feed.load_artifact(model, "data", include_metadata=True)
    # a trading df written before the data range was stamped
    unstamped = metadata.model_dump(exclude={"data_start", "data_end"})
    mocker.patch.object(
        model._feed,
        "load_artifact",
        return_value=(data, DataArtifactMetadata.model_validate(unstamped)),
    )

    with pytest.raises(StaleArtifactError, match="data range None -> None"):
        model.load_df()
