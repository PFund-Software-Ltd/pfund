"""Tests SKLearnModel: predict() on pfund's feature frames, and the joblib encoding."""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from pfund.components.models.sklearn_model import SKLearnModel

FEATURES = {"a": [1.0, 2.0, 3.0], "b": [0.0, 1.0, 0.0]}
Y = [1.0, 2.0, 3.0]


@pytest.fixture
def X() -> pl.DataFrame:
    return pl.DataFrame(FEATURES)


@pytest.fixture
def X_with_keys() -> pl.DataFrame:
    # what pfund passes as model.X: the bar key columns kept for row alignment, then the features
    return pl.DataFrame(
        {
            "date": [datetime.datetime(2026, 1, day) for day in (1, 2, 3)],
            "product": ["BTC_USDT_PERP"] * 3,
            "resolution": ["1d"] * 3,
            **FEATURES,
        }
    )


@pytest.fixture
def model(X: pl.DataFrame) -> SKLearnModel[LinearRegression]:
    return SKLearnModel(LinearRegression().fit(X, Y))


class TestPredict:
    def test_bar_key_columns_are_dropped(
        self, model: SKLearnModel[LinearRegression], X_with_keys: pl.DataFrame
    ):
        # the estimator was fitted on the features only, sklearn rejects unseen feature names
        np.testing.assert_allclose(model.predict(X_with_keys), Y)

    def test_frame_without_key_columns_is_passed_as_is(
        self, model: SKLearnModel[LinearRegression], X: pl.DataFrame
    ):
        np.testing.assert_allclose(model.predict(X), Y)

    def test_only_present_key_columns_are_dropped(
        self, model: SKLearnModel[LinearRegression], X: pl.DataFrame
    ):
        np.testing.assert_allclose(
            model.predict(X.with_columns(product=pl.lit("BTC_USDT_PERP"))), Y
        )

    def test_feature_columns_still_must_match_fit(
        self, model: SKLearnModel[LinearRegression], X: pl.DataFrame
    ):
        # only the bar keys are dropped, any other unseen column is still the estimator's error
        with pytest.raises(ValueError, match="feature names should match"):
            model.predict(X.with_columns(c=pl.lit(1.0)))


class TestEncodeDecode:
    def test_fitted_estimator_round_trips(
        self, model: SKLearnModel[LinearRegression], X: pl.DataFrame
    ):
        target = SKLearnModel(LinearRegression())
        target._restore_state(model._decode(model._encode()))
        assert target.model is not model.model
        np.testing.assert_allclose(target.model.coef_, model.model.coef_)
        np.testing.assert_allclose(target.predict(X), model.predict(X))

    def test_load_restores_the_saved_estimator_whatever_its_class(
        self, model: SKLearnModel[LinearRegression]
    ):
        # load() gives back what was saved, a changed setup is warned by the stale check, not here
        # typed as any estimator: loading another class is the point of this test
        target: SKLearnModel = SKLearnModel(RandomForestRegressor(n_estimators=2))
        target._restore_state(model._decode(model._encode()))
        assert isinstance(target.model, LinearRegression)
