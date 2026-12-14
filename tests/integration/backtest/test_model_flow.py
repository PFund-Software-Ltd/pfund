"""Tests a model's backtesting flow end to end: train, save and load it under the dataset splits."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    import polars as pl
    from pytest_mock import MockerFixture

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
from pfund.engines.backtest_engine import BacktestEngine

# 8 daily grid bars each: enough for a holdout (721) to have a test set
D1 = ("2026-07-01", "2026-07-08")
# after D1, no overlap: a model of D1 is never in-sample on it
D2 = ("2026-07-09", "2026-07-16")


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

    def _setup_engine(dataset_splits=None, data_range=D1):
        engine = pf.BacktestEngine(
            mode="vectorized",
            data_range=data_range,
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


def train(model, model_case: ModelCase, target_offset: float = 0.0) -> None:
    """Fits the model on its current X (the split in use) to predict the next bar's return.

    Args:
        target_offset: added to the target, e.g. to train again into other weights;
            other rows won't do, the fake data can give the same weights on any rows.
    """
    # fit goes straight to the underlying model, so drop the bar keys like the model's predict() does
    features = model.X.drop([col for col in KEY_COLS if col in model.X.columns])
    close = features.get_column("BYBIT_BTC_USDT_PERPETUAL:1_MINUTE:close")
    y = close.shift(-1) / close - 1  # next bar's return
    has_target = y.is_not_null()  # the last bar has no next bar
    model_case.fit(
        model, features.filter(has_target), y.filter(has_target) + target_offset
    )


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
    # without reset(), fold 1's save() raises: a model saved without an mtflow run is trained on its split only
    model.reset()
    with engine.use_split("train", fold=1):
        train(model, model_case)
        model.save()
    assert model.trained_on == [
        TrainedOn.from_dataset_splits(engine.dataset_splits, "train", fold=1)
    ]


def _new_session() -> None:
    """Another engine is created next, like a new script or notebook session."""
    BacktestEngine._remove_singleton()


def _save_trainval_on_d1(setup_engine, model_case: ModelCase) -> Any:
    """Trains and saves the model under trainval of D1 (holdout), returns the model."""
    engine, model = setup_engine(dataset_splits=721, data_range=D1)
    engine.run()
    with engine.use_split("trainval"):
        train(model, model_case)
        model.save()
    _new_session()
    return model


# ---------- a model saved without an mtflow run is trained on its split only ----------
@pytest.mark.filterwarnings("ignore::pfund.errors.InSampleWarning")
def test_save_after_training_on_another_fold_raises(
    setup_engine, model_case: ModelCase
):
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run()
    with engine.use_split("train", fold=0):
        train(model, model_case)
        model.save()
    # no reset(): fold 1 is trained on top of fold 0's weights
    with engine.use_split("train", fold=1):
        train(model, model_case, target_offset=1.0)
        with pytest.raises(RuntimeError, match=r"reset\(\)"):
            model.save()
    assert not model._get_model_path(("train", 1)).exists()
    assert model.trained_on == [
        TrainedOn.from_dataset_splits(engine.dataset_splits, "train", fold=0)
    ]


def test_save_after_training_on_another_fold_raises_for_checkpoints(
    setup_engine, model_case: ModelCase
):
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    if not isinstance(model.model, nn.Module):
        pytest.skip("only a pytorch model has checkpoints")
    engine.run()
    with engine.use_split("train", fold=0):
        train(model, model_case)
        model.save()
    with engine.use_split("train", fold=1):
        train(model, model_case, target_offset=1.0)
        with pytest.raises(RuntimeError, match=r"reset\(\)"):
            model.save_checkpoint({"epoch": 1}, step=1)


def test_save_of_a_model_loaded_from_another_data_range_and_trained_raises(
    setup_engine, model_case: ModelCase
):
    d1_model = _save_trainval_on_d1(setup_engine, model_case)
    d1_path = d1_model._get_model_path(("trainval", None))
    d1_bytes = d1_path.read_bytes()
    engine, model = setup_engine(dataset_splits=721, data_range=D2)
    engine.run()
    with engine.use_split("trainval"):
        model.load(artifact_path=d1_path)
        train(model, model_case, target_offset=1.0)
        with pytest.raises(RuntimeError, match=r"reset\(\)"):
            model.save()
    # D2's trainval split dir is D1's: nothing was written over D1's model
    assert d1_path.read_bytes() == d1_bytes
    assert model.trained_on == d1_model.trained_on


def test_training_again_on_the_same_split_keeps_one_trained_on_entry(
    setup_engine, model_case: ModelCase
):
    engine, model = setup_engine(dataset_splits=721)
    engine.run()
    with engine.use_split("trainval"):
        train(model, model_case)
        model.save()
        # e.g. more epochs on the same split
        train(model, model_case, target_offset=1.0)
        model.save()
    assert model.trained_on == [
        TrainedOn.from_dataset_splits(engine.dataset_splits, "trainval")
    ]


# ---------- the model pfund picks from a split dir must be trained on that split of the current data range ----------
def test_load_of_a_model_saved_under_another_data_range_raises(
    setup_engine, model_case: ModelCase
):
    _save_trainval_on_d1(setup_engine, model_case)
    engine, model = setup_engine(dataset_splits=721, data_range=D2)
    engine.run()
    with engine.use_split("train"):
        # trained in memory, not saved: D2's trainval slot still holds D1's model
        train(model, model_case)
    with engine.use_split("test"):
        pred = model.predict(model.X)
        # the trainval split dir is the same for D1 and D2, it holds D1's model
        with pytest.raises(RuntimeError, match="is stale"):
            model.load()
        # checked before its weights replace the model's
        assert_array_equal(model.predict(model.X), pred)
    assert model.trained_on == []


def test_load_split_of_a_model_saved_under_another_data_range_raises(
    setup_engine, model_case: ModelCase
):
    _save_trainval_on_d1(setup_engine, model_case)
    engine, model = setup_engine(dataset_splits=721, data_range=D2)
    engine.run()
    with engine.use_split("train"):
        train(model, model_case)
    with engine.use_split("test"):
        pred = model.predict(model.X)
        with pytest.raises(RuntimeError, match="is stale"):
            model.load(split="trainval")
        assert_array_equal(model.predict(model.X), pred)
    assert model.trained_on == []


def test_load_artifact_path_of_another_data_range_skips_the_check(
    setup_engine, model_case: ModelCase
):
    d1_model = _save_trainval_on_d1(setup_engine, model_case)
    d1_path = d1_model._get_model_path(("trainval", None))
    engine, model = setup_engine(dataset_splits=721, data_range=D2)
    engine.run()
    with engine.use_split("test"):
        # the user's choice: D1's model on D2's test set
        model.load(artifact_path=d1_path)
        assert_array_equal(model.predict(model.X), d1_model.predict(model.X))
    assert model.trained_on == d1_model.trained_on


def test_load_after_retraining_on_the_current_data_range(
    setup_engine, model_case: ModelCase
):
    _save_trainval_on_d1(setup_engine, model_case)
    engine, model = setup_engine(dataset_splits=721, data_range=D2)
    engine.run()
    with engine.use_split("trainval"):
        train(model, model_case)
        # overwrites D1's model in the trainval split dir
        model.save()
    with engine.use_split("test"):
        assert_load_restores_model(model, model_case)
    assert model.trained_on == [
        TrainedOn.from_dataset_splits(engine.dataset_splits, "trainval")
    ]


def test_load_checkpoint_saved_under_another_data_range_raises(
    setup_engine, model_case: ModelCase
):
    engine, d1_model = setup_engine(dataset_splits=721, data_range=D1)
    if not isinstance(d1_model.model, nn.Module):
        pytest.skip("only a pytorch model has checkpoints")
    engine.run()
    with engine.use_split("trainval"):
        train(d1_model, model_case)
        d1_model.save_checkpoint({"epoch": 1}, step=1)
        d1_ckpt_path = d1_model._get_artifact_location("checkpoint", checkpoint_step=1)
    _new_session()

    engine, model = setup_engine(dataset_splits=721, data_range=D2)
    engine.run()
    with engine.use_split("trainval"):
        train(model, model_case, target_offset=1.0)
        pred_before = model.predict(model.X)
        # implicit step=1 points at D1's checkpoint in the shared split dir: refused before weights change
        with pytest.raises(RuntimeError, match="is stale"):
            model.load_checkpoint(step=1)
        assert_array_equal(model.predict(model.X), pred_before)
        # explicit artifact_path loads D1's checkpoint on purpose
        ckpt = model.load_checkpoint(artifact_path=d1_ckpt_path)
        assert ckpt == {"epoch": 1}
        assert model.trained_on == d1_model.trained_on


def _make_mtflow_run(mocker: MockerFixture, name: str) -> Any:
    from pfund_blocks.enums import Environment

    run = mocker.Mock(env=Environment.BACKTEST, project="demo", metadata={})
    run.name = name
    return run


@pytest.mark.filterwarnings("ignore::pfund.errors.InSampleWarning")
def test_save_after_training_on_another_fold_raises_under_mtflow_run(
    setup_engine, model_case: ModelCase, mocker: MockerFixture
):
    run = _make_mtflow_run(mocker, "run_001")
    engine, model = setup_engine(
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)}
    )
    engine.run(run=run)
    with engine.use_split("train", fold=0):
        train(model, model_case)
        model.save()
    # same run, different split without reset(): still raises even with an mtflow run
    with engine.use_split("train", fold=1):
        train(model, model_case, target_offset=1.0)
        with pytest.raises(RuntimeError, match=r"reset\(\)"):
            model.save()


def test_incremental_training_across_runs_appends_trained_on(
    setup_engine, model_case: ModelCase, mocker: MockerFixture
):
    run_1 = _make_mtflow_run(mocker, "run_001")
    engine_1, model_1 = setup_engine(dataset_splits=721, data_range=D1)
    engine_1.run(run=run_1)
    with engine_1.use_split("trainval"):
        train(model_1, model_case)
        model_1.save()
        d1_path = model_1._get_model_path(("trainval", None))
        d1_trained_on = model_1.trained_on[0]
    _new_session()

    run_2 = _make_mtflow_run(mocker, "run_002")
    engine_2, model_2 = setup_engine(dataset_splits=721, data_range=D2)
    engine_2.run(run=run_2)
    with engine_2.use_split("trainval"):
        model_2.load(artifact_path=d1_path)
        train(model_2, model_case, target_offset=1.0)
        model_2.save()
        d2_trained_on = TrainedOn.from_dataset_splits(
            engine_2.dataset_splits, "trainval"
        )
    assert model_2.trained_on == [d1_trained_on, d2_trained_on]

    # implicit load under test accepts the incrementally trained model whose last entry is D2's trainval
    with engine_2.use_split("test"):
        assert_load_restores_model(model_2, model_case)
    assert model_2.trained_on == [d1_trained_on, d2_trained_on]

    # once saved in run_002, training on another split of run_002 without reset() raises
    with (
        pytest.warns(pf.errors.InSampleWarning),
        engine_2.use_split("train"),
    ):
        train(model_2, model_case, target_offset=2.0)
        with pytest.raises(RuntimeError, match=r"reset\(\)"):
            model_2.save()


def test_default_run_rejects_incremental_training_from_mtflow_run(
    setup_engine, model_case: ModelCase, mocker: MockerFixture
):
    run_1 = _make_mtflow_run(mocker, "run_001")
    engine_1, model_1 = setup_engine(dataset_splits=721, data_range=D1)
    engine_1.run(run=run_1)
    with engine_1.use_split("trainval"):
        train(model_1, model_case)
        model_1.save()
        d1_path = model_1._get_model_path(("trainval", None))
    _new_session()

    # default_run keeps 1-entry trained_on per split dir even when loading an mtflow run's model
    engine_2, model_2 = setup_engine(dataset_splits=721, data_range=D2)
    engine_2.run()
    with engine_2.use_split("trainval"):
        model_2.load(artifact_path=d1_path)
        train(model_2, model_case, target_offset=1.0)
        with pytest.raises(RuntimeError, match=r"without an mtflow run.*reset\(\)"):
            model_2.save()


def test_load_checkpoint_raises_when_child_model_is_retrained(
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """An implicit load_checkpoint(step=...) refuses a checkpoint trained on an older child model's signals."""

    def train_child(*, target_offset: float = 0.0) -> None:
        engine = pf.BacktestEngine(mode="vectorized", data_range=D1)
        child = engine.add_model(
            LinearRegression(), "1m", name="child_model", df_form="wide"
        )
        child.add_data(
            "bybit", "BTC_USDT_PERP", as_features=True, config=fake_data_config
        )
        engine.run()
        train(
            child,
            ModelCase(make=LinearRegression, fit=_fit_sklearn),
            target_offset=target_offset,
        )
        child.save()
        child.update_df(child.predict(child.X))
        child.save_df()
        _new_session()

    train_child()

    # 7 = 6 fake OHLCV/count features + 1 signal column from child_model
    pytorch_case = ModelCase(make=lambda: nn.Linear(7, 1), fit=_fit_pytorch)
    engine_1 = pf.BacktestEngine(mode="vectorized", data_range=D1)
    parent_1 = engine_1.add_model(
        pytorch_case.make(), "1m", name="parent_torch", df_form="wide"
    )
    parent_1.add_data(
        "bybit", "BTC_USDT_PERP", as_features=True, config=fake_data_config
    )
    child_1 = parent_1.add_model(
        LinearRegression(), "1m", name="child_model", df_form="wide"
    )
    child_1.add_data(
        "bybit", "BTC_USDT_PERP", as_features=True, config=fake_data_config
    )
    engine_1.run()
    train(parent_1, pytorch_case)
    parent_1.save_checkpoint({"epoch": 1}, step=1)
    ckpt_path = parent_1._get_artifact_location("checkpoint", checkpoint_step=1)
    _new_session()

    # retrain child_model and save it
    train_child(target_offset=1.0)

    engine_2 = pf.BacktestEngine(mode="vectorized", data_range=D1)
    parent_2 = engine_2.add_model(
        pytorch_case.make(), "1m", name="parent_torch", df_form="wide"
    )
    parent_2.add_data(
        "bybit", "BTC_USDT_PERP", as_features=True, config=fake_data_config
    )
    child_2 = parent_2.add_model(
        LinearRegression(), "1m", name="child_model", df_form="wide"
    )
    child_2.add_data(
        "bybit", "BTC_USDT_PERP", as_features=True, config=fake_data_config
    )
    engine_2.run()
    train(parent_2, pytorch_case, target_offset=2.0)
    pred_before = parent_2.predict(parent_2.X)

    # implicit step=1 raises before weights change
    with pytest.raises(RuntimeError, match=r"child_model.*signals have changed"):
        parent_2.load_checkpoint(step=1)
    assert_array_equal(parent_2.predict(parent_2.X), pred_before)

    # explicit artifact_path warns and loads the checkpoint
    warn_spy = mocker.spy(parent_2.logger, "warning")
    ckpt = parent_2.load_checkpoint(artifact_path=ckpt_path)
    assert ckpt == {"epoch": 1}
    assert any(
        "is stale" in str(c.args[0]) and "child_model" in str(c.args[0])
        for c in warn_spy.call_args_list
    )

    # retraining child_model without save() blocks parent_torch.save_checkpoint()
    train(
        child_2,
        ModelCase(make=LinearRegression, fit=_fit_sklearn),
        target_offset=3.0,
    )
    with pytest.raises(
        RuntimeError, match=r"child_model.*unsaved or unloaded.*save\(\)"
    ):
        parent_2.save_checkpoint({"epoch": 2}, step=2)
