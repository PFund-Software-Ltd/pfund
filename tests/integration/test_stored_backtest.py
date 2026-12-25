"""Tests what reads a finished backtest back from storage: `pfund model` and the parameters of pf.Template()."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import Result

import polars as pl
import pytest
from click.testing import CliRunner
from sklearn.linear_model import LinearRegression

import pfund as pf
from pfund.cli import pfund_group
from pfund.config import get_config

DATA_RANGE = ("2026-07-01", "2026-07-08")


class BuyAndHold(pf.Strategy):
    def trade(self, X: Any) -> list[Any]:
        return []


def _run_cli(*args: str) -> Result:
    return CliRunner().invoke(pfund_group, args, obj={})


@pytest.fixture
def engine() -> pf.BacktestEngine:
    return pf.BacktestEngine(
        mode="vectorized", data_range=DATA_RANGE, dataset_splits=721
    )


class TestModelCommands:
    @pytest.fixture
    def model_file(
        self, engine: pf.BacktestEngine, fake_data_config: pf.DataConfig
    ) -> Path:
        """The file of a model trained and saved under the train split."""
        model: Any = engine.add_model(LinearRegression(), "1m", name="my_model")
        model.add_data("bybit", "BTC_USDT_PERP", config=fake_data_config)
        engine.run()
        with engine.use_split("train"):
            X = model.X.select(pl.selectors.numeric())
            model.fit(X, X.to_series(0))
            model.save()
        (path,) = get_config().data_path.rglob("*.joblib")
        return path

    def test_list_shows_the_model(self, model_file: Path) -> None:
        result = _run_cli("model", "list")
        assert result.exit_code == 0, result.output
        assert "my_model" in result.output
        assert "split=721_1d/train" in result.output
        # on one line, so it can be copied
        assert str(model_file) in result.output

    @pytest.mark.usefixtures("model_file")
    def test_list_filters_by_name(self) -> None:
        assert "my_model" in _run_cli("model", "list", "-n", "MY_MODEL").output
        assert "No stored models" in _run_cli("model", "list", "-n", "other").output

    def test_show_prints_the_stamp_and_the_metadata(self, model_file: Path) -> None:
        result = _run_cli("model", "show", str(model_file))
        assert result.exit_code == 0, result.output
        assert "component sha256" in result.output
        assert "2026-07-01" in result.output
        assert "metadata.json" in result.output.replace("\n", "")

    def test_show_rejects_other_files(self, tmp_path: Path) -> None:
        path = tmp_path / "other.joblib"
        path.write_text("")
        result = _run_cli("model", "show", str(path))
        assert result.exit_code == 1
        assert "not a stored model" in result.output.replace("\n", " ")


def test_list_without_models() -> None:
    result = _run_cli("model", "list")
    assert result.exit_code == 0
    assert "No stored models" in result.output


class TestGetBacktestParams:
    def test_parameters_locate_the_backtest_of_the_split(
        self, engine: pf.BacktestEngine, fake_data_config: pf.DataConfig
    ) -> None:
        strategy: Any = engine.add_strategy(BuyAndHold(), resolution="1m")
        strategy.add_account(pf.SimulatedAccount("BYBIT"))
        strategy.add_data("bybit", "BTC_USDT_PERP", config=fake_data_config)
        engine.run()
        with pytest.raises(RuntimeError):
            pf.hub.get_backtest_params(strategy)
        with engine.use_split("test"):
            params = pf.hub.get_backtest_params(strategy)
            template = pf.Template("pfund_official/backtest_analysis", strategy)
        assert params == {
            "strategy": strategy.name,
            "engine": "engine",
            "project": "default_project",
            "run": "default_run",
            "split": "721_1d/test",
            "mode": "vectorized",
            "datalake_path": str(get_config().data_path),
        }
        assert template.params == params

    def test_other_components_are_rejected(self, engine: pf.BacktestEngine) -> None:
        model: Any = engine.add_model(LinearRegression(), "1m")
        with pytest.raises(TypeError, match="takes a strategy"):
            pf.hub.get_backtest_params(model)
