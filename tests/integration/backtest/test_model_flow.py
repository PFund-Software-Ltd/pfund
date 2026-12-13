"""Tests a model's backtesting flow end to end: train, save and load it under the dataset splits."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

    import polars as pl

from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
from numpy.testing import assert_array_equal
from polars.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression

import pfund as pf
from pfund.backtest.cv.dataset_splits import TrainedOn
from pfund.components.bar_dataframe import KEY_COLS
from pfund.errors import InSampleWarning


@dataclass(frozen=True)
class ModelCase:
    """What differs between the model frameworks, the flow under test is the same."""

    make: Callable[[], Any]  # a fresh, untrained underlying model
    fit: Callable[[Any, pl.DataFrame, pl.Series], None]


def _fit_sklearn(model, features: pl.DataFrame, y: pl.Series) -> None:
    model.fit(features, y)


def _fit_pytorch(model, features: pl.DataFrame, y: pl.Series) -> None:
    X = model.to_tensor(features)  # same dtype/device as the model
    target = torch.tensor(y.to_numpy(), dtype=X.dtype).unsqueeze(-1)
    # tiny lr: the fake prices are ~740k, a normal one blows the weights up to inf/nan;
    # the steps only have to change the weights, not learn anything
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-14)
    for _ in range(5):
        optimizer.zero_grad()
        nn.functional.mse_loss(model.model(X), target).backward()
        optimizer.step()


@pytest.fixture(
    params=[
        ModelCase(make=LinearRegression, fit=_fit_sklearn),
        # 6 = the fake data's feature columns (OHLCV + n_data_points)
        ModelCase(make=lambda: nn.Linear(6, 1), fit=_fit_pytorch),
    ],
    ids=["sklearn", "pytorch"],
)
def model_case(request: pytest.FixtureRequest) -> ModelCase:
    return request.param


@pytest.fixture
def setup_engine(fake_data_config: pf.DataConfig, model_case: ModelCase):
    """Builds an engine with one linear regression model on fake 1m BTC_USDT_PERP data, not run yet."""

    def _setup_engine(dataset_splits=None):
        engine = pf.BacktestEngine(
            mode="vectorized",
            data_range=("2026-07-01", "2026-07-08"),
            dataset_splits=dataset_splits,
        )
        model = engine.add_model(model_case.make(), "1m")
        model.add_data(
            "bybit",
            "BTC_USDT_PERP",
            as_features=True,
            config=fake_data_config,
        )
        return engine, model

    return _setup_engine


def train(model, model_case: ModelCase) -> None:
    """Fits the model on its current X (the split in use) to predict the next bar's return."""
    # fit goes straight to the underlying model, so drop the bar keys like the model's predict() does
    features = model.X.drop([col for col in KEY_COLS if col in model.X.columns])
    close = features.get_column("FAKE_BTCUSDT:1_MINUTE:close")
    y = close.shift(-1) / close - 1  # next bar's return
    has_target = y.is_not_null()  # the last bar has no next bar
    model_case.fit(model, features.filter(has_target), y.filter(has_target))


def assert_load_restores_model(model, model_case: ModelCase):
    """Resets the trained model to an untrained one, then load() must bring back the same predictions.

    Returns the predictions, made by the trained model on the current X (the split in use).
    """
    pred = model.predict(model.X)
    model.model = model_case.make()
    model.load()
    assert_array_equal(model.predict(model.X), pred)
    return pred


def assert_save_df_round_trip(model, pred) -> None:
    """Saves the trading df (X + signals from pred) of the split in use, and reads it back unchanged."""
    model.update_df(pred)
    model.save_df()
    assert_frame_equal(model.load_df().collect(), model.get_df(kind="trading"))


def test_train_save_load(setup_engine, model_case: ModelCase):
    engine, model = (
        setup_engine()
    )  # no dataset split: 100% train, no use_split() needed
    engine.run()
    assert not model.X.is_empty()
    train(model, model_case)
    model.save()
    pred = assert_load_restores_model(model, model_case)
    assert_save_df_round_trip(model, pred)


def test_train_save_load_under_holdout(setup_engine, model_case: ModelCase):
    engine, model = setup_engine(dataset_splits=721)
    engine.run()
    with engine.use_split("train"):
        assert not model.X.is_empty()
        train(model, model_case)
        model.save()
    with engine.use_split("test"):
        assert not model.X.is_empty()
        # under test, load() must find the model saved under train
        pred = assert_load_restores_model(model, model_case)
        assert_save_df_round_trip(model, pred)


# a fresh model per fold has no training history, so no split can be in-sample for it
@pytest.mark.filterwarnings("error::pfund.errors.InSampleWarning")
def test_train_save_load_under_cross_validation(setup_engine, model_case: ModelCase):
    # 8 daily grid bars: a 2-day test tail, then 2 walk-forward folds over the 6 days before it
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run()
    assert engine.dataset_splits.num_folds == 2
    for fold in range(engine.dataset_splits.num_folds):
        # a fresh model per fold; before use_split(), which checks the model in memory
        model.reset()
        with engine.use_split("train", fold=fold):
            assert not model.X.is_empty()
            train(model, model_case)
            model.save()
        with engine.use_split("val", fold=fold):
            assert not model.X.is_empty()
            # under val of fold k, load() must find the model saved under train of fold k, not another fold's
            pred = assert_load_restores_model(model, model_case)
            assert_save_df_round_trip(model, pred)
    # refit on everything before test
    model.reset()
    with engine.use_split("trainval"):
        train(model, model_case)
        model.save()
    with engine.use_split("test"):
        assert not model.X.is_empty()
        # under test, load() must find the trainval refit, not a fold's model
        pred = assert_load_restores_model(model, model_case)
        assert_save_df_round_trip(model, pred)


def test_reset_starts_trained_on_afresh(setup_engine, model_case: ModelCase):
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run()
    with engine.use_split("train", fold=0):
        train(model, model_case)
        model.save()
    # without reset(), the next save() assumes fold 1's training continued from fold 0's weights
    model.reset()
    with engine.use_split("train", fold=1):
        train(model, model_case)
        model.save()
    assert model.trained_on == [
        TrainedOn.from_dataset_splits(engine.dataset_splits, "train", fold=1)
    ]


# --- continued training: without reset(), each save() on a new split adds it to trained_on ---
# entering a train split that overlaps what the model was trained on warns (InSampleWarning) though
# it's only trained there, ignored here; the warnings that matter are asserted with pytest.warns


def expected_trained_on(
    engine, *splits: tuple[Literal["train", "trainval"], int | None]
) -> list[TrainedOn]:
    return [
        TrainedOn.from_dataset_splits(engine.dataset_splits, part, fold)
        for part, fold in splits
    ]


@pytest.mark.filterwarnings("ignore::pfund.errors.InSampleWarning")
def test_continued_training_under_holdout(setup_engine, model_case: ModelCase):
    engine, model = setup_engine(dataset_splits=721)
    engine.run()
    with engine.use_split("train"):
        train(model, model_case)
        model.save()
    assert model.trained_on == expected_trained_on(engine, ("train", 0))
    with engine.use_split("trainval"):
        train(model, model_case)
        model.save()
    with engine.use_split("test"):
        # loads the trainval model: its stamp carries the whole history, not only the last split
        assert_load_restores_model(model, model_case)
    assert model.trained_on == expected_trained_on(
        engine, ("train", 0), ("trainval", None)
    )


@pytest.mark.filterwarnings("ignore::pfund.errors.InSampleWarning")
def test_continued_training_under_cross_validation(setup_engine, model_case: ModelCase):
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run()
    for fold in range(engine.dataset_splits.num_folds):
        with engine.use_split("train", fold=fold):
            train(model, model_case)
            model.save()
    with engine.use_split("trainval"):
        train(model, model_case)
        model.save()
    with engine.use_split("test"):
        assert_load_restores_model(model, model_case)
    assert model.trained_on == expected_trained_on(
        engine, ("train", 0), ("train", 1), ("trainval", None)
    )


@pytest.mark.filterwarnings("ignore::pfund.errors.InSampleWarning")
def test_continued_training_from_a_loaded_model(setup_engine, model_case: ModelCase):
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run()
    with engine.use_split("train", fold=0):
        train(model, model_case)
        model.save()
    # nothing trained in memory: the weights to continue from come from the saved file
    model.reset()
    with engine.use_split("train", fold=1):
        model.load(split=("train", 0))
        assert model.trained_on == expected_trained_on(engine, ("train", 0))
        train(model, model_case)
        model.save()
    assert model.trained_on == expected_trained_on(engine, ("train", 0), ("train", 1))


def test_continued_training_on_the_same_split_adds_no_entry(
    setup_engine, model_case: ModelCase
):
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run()
    with engine.use_split("train", fold=0):
        train(model, model_case)
        model.save()
        train(model, model_case)
        model.save()
    assert model.trained_on == expected_trained_on(engine, ("train", 0))


@pytest.mark.filterwarnings("ignore::pfund.errors.InSampleWarning")
def test_continued_training_warns_in_sample_on_earlier_folds(
    setup_engine, model_case: ModelCase
):
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run()
    for fold in range(engine.dataset_splits.num_folds):
        with engine.use_split("train", fold=fold):
            train(model, model_case)
            model.save()
    # expanding windows: fold 1's train covers fold 0's val, which the model has now seen
    with pytest.warns(InSampleWarning), engine.use_split("val", fold=0):
        pass
