"""Tests BaseFeature.to_signals(): turning transform()'s output into named signals."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest
import torch

from pfund.components.features.feature_base import BaseFeature


class MyFeature(BaseFeature):
    def transform(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> Any:
        return X["close"]


@pytest.fixture
def feature() -> MyFeature:
    return MyFeature()


class TestDefaultSignalCols:
    def test_single_value_is_named_after_the_feature(self, feature: MyFeature):
        signals = feature.to_signals(pl.Series([1.0, 2.0]))
        assert feature.get_signal_cols() == ["MyFeature"]
        assert list(signals) == ["MyFeature"]

    def test_dict_keys_become_the_signal_cols(self, feature: MyFeature):
        feature.to_signals({"a": [1.0], "b": [2.0]})
        assert feature.get_signal_cols() == ["a", "b"]

    def test_signal_cols_set_beforehand_are_kept(self, feature: MyFeature):
        feature.set_signal_cols(["custom"])
        signals = feature.to_signals(pl.Series([1.0]))
        assert list(signals) == ["custom"]


class TestValidation:
    def test_none_is_rejected(self, feature: MyFeature):
        with pytest.raises(ValueError, match="forget the return statement"):
            feature.to_signals(None)  # ty: ignore[invalid-argument-type]

    def test_single_value_with_several_signal_cols_is_rejected(
        self, feature: MyFeature
    ):
        feature.set_signal_cols(["a", "b"])
        with pytest.raises(ValueError, match="Expected a dict"):
            feature.to_signals(pl.Series([1.0]))

    def test_changed_columns_are_rejected(self, feature: MyFeature):
        feature.to_signals({"a": [1.0], "b": [2.0]})
        with pytest.raises(ValueError, match="output columns changed"):
            feature.to_signals({"a": [1.0], "c": [2.0]})

    def test_column_order_may_change(self, feature: MyFeature):
        feature.to_signals({"a": [1.0], "b": [2.0]})
        signals = feature.to_signals({"b": [2.0], "a": [1.0]})
        assert set(signals) == {"a", "b"}

    def test_scalar_is_rejected(self, feature: MyFeature):
        with pytest.raises(ValueError, match="returned a scalar"):
            feature.to_signals({"a": 1.0})  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize(
        "value",
        [np.ones((3, 2)), pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})],
        ids=["ndarray_2d", "polars_df"],
    )
    def test_multi_dim_value_is_rejected(self, feature: MyFeature, value: Any):
        with pytest.raises(ValueError, match="returned a 2D value"):
            feature.to_signals(value)


class TestValueConversion:
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(pl.Series([1.0, 2.0]), id="polars"),
            pytest.param([1.0, 2.0], id="list"),
            pytest.param(np.array([1.0, 2.0]), id="numpy"),
            pytest.param(torch.tensor([1.0, 2.0]), id="torch"),
        ],
    )
    def test_value_is_converted_to_ndarray(self, feature: MyFeature, value: Any):
        signals = feature.to_signals(value)
        assert isinstance(signals["MyFeature"], np.ndarray)
        np.testing.assert_allclose(signals["MyFeature"], [1.0, 2.0])

    def test_tensor_with_grad_is_detached(self, feature: MyFeature):
        value = torch.tensor([1.0, 2.0], requires_grad=True) * 2
        signals = feature.to_signals(value)
        np.testing.assert_allclose(signals["MyFeature"], [2.0, 4.0])

    def test_dict_can_mix_value_types(self, feature: MyFeature):
        signals = feature.to_signals(
            {"a": pl.Series([1.0]), "b": torch.tensor([2.0]), "c": [3.0]}
        )
        assert all(isinstance(value, np.ndarray) for value in signals.values())
