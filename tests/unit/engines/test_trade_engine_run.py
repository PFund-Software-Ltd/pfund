"""Tests that errors in the trade engine's run() reach the caller, after the engine has ended."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

import pytest

import pfund as pf
from pfund.engines.settings.trade_engine_settings import TradeEngineSettings
from pfund.engines.trade_engine import TradeEngine


class FailingStrategy(pf.Strategy):
    def on_start(self) -> None:
        raise ValueError("start failed")

    def trade(self, X: Any) -> list[Any]:
        return []


@pytest.fixture
def engine() -> TradeEngine:
    # NOTE: PAPER, not the default SANDBOX, ENGINE_SETTINGS has no SANDBOX entry yet
    return TradeEngine(env="PAPER", settings=TradeEngineSettings())


@pytest.mark.parametrize("step", ["_build", "_setup"])
def test_startup_error_is_raised_after_end(
    engine: TradeEngine, mocker: MockerFixture, step: str
):
    mocker.patch.object(engine, step, side_effect=ValueError("startup failed"))
    end = mocker.spy(engine, "end")

    with pytest.raises(ValueError, match="startup failed"):
        engine.run()

    end.assert_called_once_with()


def test_strategy_start_error_is_raised_and_engine_is_stopped(
    engine: TradeEngine, mocker: MockerFixture
):
    # only the start is tested, building and setting up need accounts and data
    mocker.patch.object(engine, "_build")
    mocker.patch.object(engine, "_setup")
    strategy = engine.add_strategy(FailingStrategy(), "1m")

    with pytest.raises(ValueError, match="start failed"):
        engine.run()

    assert not engine.is_running()
    assert not strategy.is_running()


def test_error_in_end_does_not_hide_the_run_error(
    engine: TradeEngine, mocker: MockerFixture
):
    mocker.patch.object(engine, "_setup", side_effect=ValueError("setup failed"))
    mocker.patch.object(engine, "_teardown", side_effect=RuntimeError("end failed"))

    with pytest.raises(ValueError, match="setup failed"):
        engine.run()


def test_keyboard_interrupt_ends_the_engine_normally(
    engine: TradeEngine, mocker: MockerFixture
):
    mocker.patch.object(engine, "_setup", side_effect=KeyboardInterrupt)
    end = mocker.spy(engine, "end")

    engine.run()

    end.assert_called_once_with()


def test_error_in_end_is_raised_if_run_did_not_fail(
    engine: TradeEngine, mocker: MockerFixture
):
    mocker.patch.object(engine, "_setup", side_effect=KeyboardInterrupt)
    mocker.patch.object(engine, "_teardown", side_effect=RuntimeError("end failed"))

    with pytest.raises(RuntimeError, match="end failed"):
        engine.run()
