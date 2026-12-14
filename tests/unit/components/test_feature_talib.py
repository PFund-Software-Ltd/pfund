"""Tests Indicator: TA-Lib function validation, timeperiod/lookback sync, signal cols and transform()."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from unittest.mock import Mock

    from pytest_mock import MockerFixture

import numpy as np
import polars as pl
import pytest
import talib
from talib import abstract as talib_abstract

from pfund.components._mixins.base_mixin import ComponentBaseMixin
from pfund.components.features.feature_talib import Indicator, TALibFunction

CLOSE = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


@pytest.fixture
def X() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "open": CLOSE,
            "high": [c + 1 for c in CLOSE],
            "low": [c - 1 for c in CLOSE],
            "close": CLOSE,
            "volume": [100.0] * len(CLOSE),
        }
    )


@pytest.fixture
def logger(mocker: MockerFixture) -> Mock:
    """Skips the engine part of hydration, so only Indicator's own _hydrate() runs."""
    logger = mocker.Mock()

    def fake_hydrate(self: ComponentBaseMixin, *args, **kwargs) -> None:
        self._logger = logger

    mocker.patch.object(ComponentBaseMixin, "_hydrate", new=fake_hydrate)
    return logger


class TestToTalibFunction:
    def test_function_api_is_converted_to_abstract(self):
        indicator = Indicator(talib.SMA)
        assert isinstance(indicator.indicator, TALibFunction)
        assert indicator.get_talib_name() == "SMA"

    def test_abstract_function_is_kept_as_is(self):
        sma = talib_abstract.SMA
        assert Indicator(sma).indicator is sma

    def test_non_talib_function_is_rejected(self):
        with pytest.raises(ValueError, match="must be a TA-Lib function"):
            Indicator(lambda X: X)

    def test_function_named_like_talib_is_rejected(self):
        def SMA(X):
            return X

        with pytest.raises(ValueError, match="must be a TA-Lib function"):
            Indicator(SMA)

    def test_positional_params_are_rejected(self):
        with pytest.raises(TypeError):
            Indicator(talib.SMA, 30)  # ty: ignore[too-many-positional-arguments]


class TestTalibInfo:
    def test_default_name_is_the_talib_name(self):
        assert Indicator(talib.MACD).name == "MACD"

    def test_kwargs_include_inputs_and_params(self):
        assert Indicator(talib.SMA).get_talib_kwargs() == {
            "price": "close",
            "timeperiod": 30,
        }

    def test_kwargs_of_multi_input_function(self):
        kwargs = Indicator(talib.ATR).get_talib_kwargs()
        assert kwargs["prices"] == ["high", "low", "close"]
        assert "timeperiod" in kwargs


@pytest.mark.usefixtures("logger")
class TestSyncTimeperiodWithLookbackPeriod:
    def test_neither_set_uses_talib_default(self):
        indicator = Indicator(talib.SMA)
        indicator._hydrate()
        assert indicator.config["lookback_period"] == 30
        assert "timeperiod" not in indicator.__pfund_kwargs__

    def test_timeperiod_fills_lookback_period(self):
        indicator = Indicator(talib.SMA, timeperiod=10)
        indicator._hydrate()
        assert indicator.config["lookback_period"] == 10

    def test_lookback_period_fills_timeperiod(self):
        indicator = Indicator(talib.SMA).load_config({"lookback_period": 10})
        indicator._hydrate()
        assert indicator.__pfund_kwargs__["timeperiod"] == 10

    def test_same_values_are_accepted(self):
        indicator = Indicator(talib.SMA, timeperiod=10).load_config(
            {"lookback_period": 10}
        )
        indicator._hydrate()
        assert indicator.config["lookback_period"] == 10
        assert indicator.__pfund_kwargs__["timeperiod"] == 10

    def test_different_values_are_rejected(self):
        indicator = Indicator(talib.SMA, timeperiod=10).load_config(
            {"lookback_period": 20}
        )
        with pytest.raises(ValueError, match="they must be the same"):
            indicator._hydrate()

    def test_function_without_timeperiod_is_left_alone(self):
        indicator = Indicator(talib.BOP)
        indicator._hydrate()
        assert indicator.config["lookback_period"] is None
        assert "timeperiod" not in indicator.__pfund_kwargs__


class TestDefaultKwargsWarning:
    def test_defaults_are_warned_including_inputs(self, logger: Mock):
        Indicator(talib.SMA)._hydrate()
        logger.warning.assert_called_once()
        message = logger.warning.call_args.args[0]
        assert "'price': 'close'" in message
        assert "'timeperiod': 30" in message

    def test_timeperiod_filled_from_lookback_is_not_warned(self, logger: Mock):
        Indicator(talib.SMA, price="close").load_config(
            {"lookback_period": 10}
        )._hydrate()
        logger.warning.assert_not_called()

    def test_all_kwargs_given_is_not_warned(self, logger: Mock):
        Indicator(talib.SMA, price="close", timeperiod=10)._hydrate()
        logger.warning.assert_not_called()


class TestSetSignalCols:
    def test_single_output_accepts_any_name(self):
        indicator = Indicator(talib.SMA)
        indicator.set_signal_cols(["sma_fast"])
        assert indicator.get_signal_cols() == ["sma_fast"]

    def test_single_output_rejects_several_cols(self):
        with pytest.raises(ValueError, match="single output"):
            Indicator(talib.SMA).set_signal_cols(["a", "b"])

    def test_multi_output_accepts_talib_names_in_any_order(self):
        indicator = Indicator(talib.MACD)
        indicator.set_signal_cols(["macdhist", "macd", "macdsignal"])
        assert set(indicator.get_signal_cols()) == {"macd", "macdsignal", "macdhist"}

    def test_multi_output_rejects_custom_names(self):
        with pytest.raises(ValueError, match="can't be customized"):
            Indicator(talib.MACD).set_signal_cols(["a", "b", "c"])


class TestTransform:
    def test_single_output_returns_a_series(self, X: pl.DataFrame):
        indicator = Indicator(talib.SMA, timeperiod=3)
        result = indicator.transform(X)
        assert isinstance(result, pl.Series)
        np.testing.assert_allclose(
            result.to_numpy(), [np.nan, np.nan, 2.0, 3.0, 4.0, 5.0]
        )

    def test_kwargs_are_passed_to_talib(self, X: pl.DataFrame):
        # price="open" reads another column than the default 'close'
        X = X.with_columns(open=pl.Series([10.0] * len(CLOSE)))
        result = Indicator(talib.SMA, price="open", timeperiod=3).transform(X)
        assert isinstance(result, pl.Series)
        np.testing.assert_allclose(result.to_numpy()[2:], [10.0] * 4)

    def test_multi_output_returns_a_dict_of_talib_names(self, X: pl.DataFrame):
        result = Indicator(
            talib.MACD, fastperiod=2, slowperiod=3, signalperiod=2
        ).transform(X)
        assert isinstance(result, dict)
        assert set(result) == {"macd", "macdsignal", "macdhist"}

    def test_multi_output_to_signals(self, X: pl.DataFrame):
        indicator = Indicator(talib.MACD, fastperiod=2, slowperiod=3, signalperiod=2)
        signals = indicator.to_signals(indicator.transform(X))
        assert set(signals) == {"macd", "macdsignal", "macdhist"}
        assert all(len(value) == len(CLOSE) for value in signals.values())

    def test_multi_product_long_single_output_matches_single_product_runs(self):
        btc_close = [100.0, 102.0, 104.0, 108.0, 110.0, 112.0]
        eth_close = [2000.0, 2050.0, 1950.0, 2100.0, 2150.0, 2200.0]
        btc_df = pl.DataFrame(
            {
                "product": ["BTC"] * len(btc_close),
                "resolution": ["5_MINUTE"] * len(btc_close),
                "close": btc_close,
            }
        )
        eth_df = pl.DataFrame(
            {
                "product": ["ETH"] * len(eth_close),
                "resolution": ["5_MINUTE"] * len(eth_close),
                "close": eth_close,
            }
        )
        # Interleave BTC and ETH rows like a date-sorted long bar dataframe
        combined = pl.concat(
            [
                pl.DataFrame(
                    {
                        "product": ["BTC", "ETH"],
                        "resolution": ["5_MINUTE", "5_MINUTE"],
                        "close": [b, e],
                    }
                )
                for b, e in zip(btc_close, eth_close, strict=True)
            ]
        )

        indicator = Indicator(talib.SMA, timeperiod=3)
        expected_btc = indicator.transform(btc_df)
        expected_eth = indicator.transform(eth_df)
        actual = indicator.transform(combined)

        assert isinstance(actual, pl.Series)
        assert isinstance(expected_btc, pl.Series)
        assert isinstance(expected_eth, pl.Series)
        out = combined.with_columns(actual.alias("sma"))
        np.testing.assert_allclose(
            out.filter(pl.col("product") == "BTC")["sma"].to_numpy(),
            expected_btc.to_numpy(),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            out.filter(pl.col("product") == "ETH")["sma"].to_numpy(),
            expected_eth.to_numpy(),
            equal_nan=True,
        )

    def test_multi_product_long_multi_output_matches_single_product_runs(self):
        btc_close = [100.0, 102.0, 101.0, 105.0, 108.0, 107.0, 110.0]
        eth_close = [2000.0, 1980.0, 2030.0, 2010.0, 2090.0, 2120.0, 2080.0]
        btc_df = pl.DataFrame(
            {
                "product": ["BTC"] * len(btc_close),
                "resolution": ["5_MINUTE"] * len(btc_close),
                "close": btc_close,
            }
        )
        eth_df = pl.DataFrame(
            {
                "product": ["ETH"] * len(eth_close),
                "resolution": ["5_MINUTE"] * len(eth_close),
                "close": eth_close,
            }
        )
        combined = pl.concat(
            [
                pl.DataFrame(
                    {
                        "product": ["BTC", "ETH"],
                        "resolution": ["5_MINUTE", "5_MINUTE"],
                        "close": [b, e],
                    }
                )
                for b, e in zip(btc_close, eth_close, strict=True)
            ]
        )

        indicator = Indicator(talib.MACD, fastperiod=2, slowperiod=3, signalperiod=2)
        # MACD has several outputs, so transform() returns a dict of pl.Series
        expected_btc = cast("dict[str, pl.Series]", indicator.transform(btc_df))
        expected_eth = cast("dict[str, pl.Series]", indicator.transform(eth_df))
        actual = cast("dict[str, pl.Series]", indicator.transform(combined))

        assert isinstance(actual, dict)
        assert isinstance(expected_btc, dict)
        assert isinstance(expected_eth, dict)
        out = combined.with_columns([s.alias(col) for col, s in actual.items()])
        for col in ("macd", "macdsignal", "macdhist"):
            np.testing.assert_allclose(
                out.filter(pl.col("product") == "BTC")[col].to_numpy(),
                expected_btc[col].to_numpy(),
                equal_nan=True,
            )
            np.testing.assert_allclose(
                out.filter(pl.col("product") == "ETH")[col].to_numpy(),
                expected_eth[col].to_numpy(),
                equal_nan=True,
            )


@pytest.mark.usefixtures("logger")
class TestDfFormValidation:
    def test_wide_df_form_is_rejected(self):
        with pytest.raises(ValueError, match="df_form='long'"):
            Indicator(talib.SMA)._hydrate(df_form="wide")

    def test_long_df_form_is_accepted(self):
        Indicator(talib.SMA, price="close", timeperiod=3)._hydrate(df_form="long")
