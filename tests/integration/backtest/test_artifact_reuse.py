"""Tests whether a later backtest reuses, recomputes or refuses the artifacts saved by an earlier one.

A model backtest saves the model and its trading df in default_run, which keeps them across backtests,
one of each per split: a later save, e.g. on another data range, replaces them.
A later strategy backtest using the model must find it, and reuse its trading df only if the df's stamps
(setup, code, data range, the model that predicted it) still match; else it recomputes the df,
or raises if there's nothing valid to recompute it from.
The model auto-loaded (load=True) must have been trained on the strategy's data range, else it raises:
a model of another range is only used when its file is given (load=<artifact_path>).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

    from pfund.backtest.cv.recipe import DatasetSplitsDict

import hashlib
import warnings
from dataclasses import dataclass

import pytest
from numpy.testing import assert_array_equal
from sklearn.linear_model import LinearRegression

import pfund as pf
from pfund._pfeed_source.component.data_handler import DataArtifactMetadata
from pfund.backtest._mixins.backtest_mixin import BacktestMixin
from pfund.components.bar_dataframe import KEY_COLS
from pfund.components.models.sklearn_model import SKLearnModel
from pfund.engines.backtest_engine import BacktestEngine
from pfund.errors import InSampleWarning, StaleArtifactError

MODEL_RANGE = ("2026-07-01", "2026-07-05")
OTHER_RANGE = ("2026-07-10", "2026-07-15")
# overlaps MODEL_RANGE on 07-03..07-05
OVERLAPPING_RANGE = ("2026-07-03", "2026-07-08")
# the model file _run_model_backtest() saves (100% train): used on another range only when given explicitly,
# load=True only loads a model trained on the current range, see BacktestModelMixin._load_from_slot()
MODEL_PATH = "split=100_1d/train/model.joblib"
# 8 daily grid bars: a holdout (721) needs enough days for its test set
SPLIT_RANGE = ("2026-07-01", "2026-07-08")


class MyStrategy(pf.Strategy):
    def trade(self, X: Any) -> list[Any]:
        return []


def _add_data(component: Any, data_config: pf.DataConfig) -> None:
    component.add_data("bybit", "BTC_USDT_PERP", as_features=True, config=data_config)


def _train(model: Any, target_offset: float = 0.0) -> None:
    """Fits the model on its X to predict the next bar's return.

    Args:
        target_offset: added to the target, e.g. to train again into other weights;
            fewer rows won't do, the fake data gives the same weights on any rows.
    """
    features = model.X.drop([col for col in KEY_COLS if col in model.X.columns])
    close = features.get_column("BYBIT_BTC_USDT_PERPETUAL:1_MINUTE:close")
    y = close.shift(-1) / close - 1
    has_target = y.is_not_null()
    model.fit(features.filter(has_target), y.filter(has_target) + target_offset)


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
    data_config: pf.DataConfig,
    data_range: tuple[str, str],
    *,
    dataset_splits: Any = None,
    load: bool | str = True,
    before_run: Callable[[Any], None] | None = None,
    after_run: Callable[[BacktestEngine], None] | None = None,
) -> Any:
    """Runs a strategy using the same (untrained) model in default_run, returns the model, its weights auto-loaded.

    Args:
        dataset_splits: passed to the engine.
        load: passed to add_model(), False skips auto-loading the model, a path loads that model file.
        before_run: called with the model before engine.run(), e.g. to change its setup.
        after_run: called with the engine after engine.run(), e.g. to use a split.
    """
    engine = pf.BacktestEngine(
        mode="vectorized", data_range=data_range, dataset_splits=dataset_splits
    )
    strategy = engine.add_strategy(MyStrategy(), "1m")
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_data(strategy, data_config)
    model = strategy.add_model(LinearRegression(), "1m", df_form="wide", load=load)
    _add_data(model, data_config)
    if before_run is not None:
        before_run(model)
    engine.run()
    if after_run is not None:
        after_run(engine)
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


def test_strategy_backtest_on_another_range_with_the_model_file_given_recomputes_trading_df(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    trained_model, _ = _run_model_backtest(fake_data_config)

    model = _run_strategy_backtest(fake_data_config, OTHER_RANGE, load=MODEL_PATH)

    # the model file given is loaded and predicts as the trained model does
    assert_array_equal(model.predict(model.X), trained_model.predict(model.X))
    # the saved trading df was computed on the model backtest's range, so it's stale and recomputed
    recompute_spy.assert_called_once()
    assert "data range" in recompute_spy.call_args.kwargs["reason"]
    # the recomputed trading df is saved stamped with the new range, so a rerun on it reuses it
    model.load_df()


def test_strategy_backtest_on_another_range_refuses_to_auto_load_the_model(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    trained_model, _ = _run_model_backtest(fake_data_config)
    saved_model_sha256 = _saved_model_sha256(trained_model)

    # the split dir doesn't name the data range: the model in it was trained on MODEL_RANGE, not OTHER_RANGE
    with pytest.raises(RuntimeError, match="is stale"):
        _run_strategy_backtest(fake_data_config, OTHER_RANGE)

    # refused before any signal was computed, and the model file is left as is
    recompute_spy.assert_not_called()
    assert _saved_model_sha256(trained_model) == saved_model_sha256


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


def test_load_df_is_stale_without_a_data_selection_stamp(
    fake_data_config: pf.DataConfig, mocker: MockerFixture
):
    model, _ = _run_model_backtest(fake_data_config)
    data, metadata = model._feed.load_artifact(model, "data", include_metadata=True)
    # a trading df written before the data selection was stamped
    unstamped = metadata.model_dump(exclude={"data_selection"})
    mocker.patch.object(
        model._feed,
        "load_artifact",
        return_value=(data, DataArtifactMetadata.model_validate(unstamped)),
    )

    with pytest.raises(StaleArtifactError, match="no data selection stamp"):
        model.load_df()


# ----- Flows: a model session's steps, then strategy runs, then reuse or recompute -----
# Each flow is a story a user may really go through, e.g. retrain and forget save_df().
# Already covered above: train, save, save_df then a strategy on the same range (reuse) or on another range
# (recompute), and a strategy without a saved model (raise).


def _save_df(model: Any) -> None:
    model.update_df(model.predict(model.X))
    model.save_df()


def _saved_model_sha256(model: Any) -> str | None:
    """The hash of the model file in default_run, None if no model is saved."""
    try:
        data = model._feed.load_artifact(model, "model")
    except FileNotFoundError:
        return None
    assert isinstance(data, bytes)
    return hashlib.sha256(data).hexdigest()


def _assert_saved_df_stamp(
    model: Any, data_range: tuple[str, str], model_sha256: str | None
) -> None:
    """The trading df in default_run is stamped with the data selection and the model file that predicted it."""
    _, metadata = model._feed.load_artifact(model, "data", include_metadata=True)
    assert metadata is not None
    assert metadata.data_selection is not None
    assert (
        str(metadata.data_selection.data_start),
        str(metadata.data_selection.data_end),
    ) == data_range
    assert metadata.model_sha256 == model_sha256


def _train_step(model: Any, target_offset: float = 0.0) -> None:
    weights_before = model._weights_sha256()
    _train(model, target_offset=target_offset)
    assert model._weights_sha256() != weights_before, (
        "training didn't change the weights"
    )


def _save_step(model: Any) -> None:
    saved_before = _saved_model_sha256(model)
    model.save()
    # the file holds the weights in memory, and replaced the one saved before
    assert _saved_model_sha256(model) == model._weights_sha256()
    assert _saved_model_sha256(model) != saved_before


def _save_df_step(model: Any) -> None:
    _save_df(model)
    saved_model_sha256 = _saved_model_sha256(model)
    assert saved_model_sha256 is not None
    _assert_saved_df_stamp(model, MODEL_RANGE, saved_model_sha256)


# what a user does in a model session, in order, each step checks its own effect;
# "retrain" gives other weights, like training more epochs
MODEL_STEPS: dict[str, Callable[[Any], None]] = {
    "train": _train_step,
    "retrain": lambda model: _train_step(model, target_offset=1.0),
    "save": _save_step,
    "save_df": _save_df_step,
}


def _run_model_session(data_config: pf.DataConfig, steps: list[str]) -> None:
    """Runs a model backtest on MODEL_RANGE, then runs the steps on its model in order."""
    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    model = engine.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config)
    engine.run()
    for step in steps:
        MODEL_STEPS[step](model)
    BacktestEngine._remove_singleton()


@dataclass(frozen=True)
class StrategyRun:
    data_range: tuple[str, str]
    # None: reuses the model's saved trading df; else recomputes it for a reason matching this
    recompute_reason: str | None
    # passed to add_model(), a model of another range must be given by its file
    load: bool | str = True


@dataclass(frozen=True)
class Flow:
    id: str
    model_steps: list[str]
    # each in a new session, in order
    strategy_runs: list[StrategyRun]


FLOWS = [
    Flow(
        id="retrain_save_forgot_save_df",
        model_steps=["train", "save", "save_df", "retrain", "save"],
        strategy_runs=[StrategyRun(MODEL_RANGE, "another model")],
    ),
    Flow(
        id="retrain_save_save_df",
        model_steps=["train", "save", "save_df", "retrain", "save", "save_df"],
        strategy_runs=[StrategyRun(MODEL_RANGE, None)],
    ),
    Flow(
        # the other range's recomputed df replaced the model range's one: a split keeps one trading df
        id="other_range_then_back",
        model_steps=["train", "save", "save_df"],
        strategy_runs=[
            StrategyRun(OTHER_RANGE, "data range", load=MODEL_PATH),
            StrategyRun(MODEL_RANGE, "data range"),
        ],
    ),
    Flow(
        # the first strategy run recomputed and saved the df, a rerun on the same range reuses it
        id="forgot_save_df_then_rerun",
        model_steps=["train", "save"],
        strategy_runs=[
            StrategyRun(MODEL_RANGE, "no saved trading df"),
            StrategyRun(MODEL_RANGE, None),
        ],
    ),
]


@pytest.mark.parametrize("flow", FLOWS, ids=lambda flow: flow.id)
def test_flow(flow: Flow, fake_data_config: pf.DataConfig, recompute_spy: Any):
    _run_model_session(fake_data_config, flow.model_steps)

    for i, run in enumerate(flow.strategy_runs):
        recompute_spy.reset_mock()
        model = _run_strategy_backtest(fake_data_config, run.data_range, load=run.load)

        if run.recompute_reason is None:
            recompute_spy.assert_not_called()
        else:
            recompute_spy.assert_called_once()
            assert run.recompute_reason in recompute_spy.call_args.kwargs["reason"]
        # reused or recomputed, the df in default_run is now this run's: its range, predicted by the loaded model
        assert model._model_sha256 == _saved_model_sha256(model)
        _assert_saved_df_stamp(model, run.data_range, model._model_sha256)
        if i < len(flow.strategy_runs) - 1:
            BacktestEngine._remove_singleton()


# ----- Flows that change something outside the model steps -----


def test_model_code_changed_recomputes_trading_df(
    fake_data_config: pf.DataConfig, recompute_spy: Any, mocker: MockerFixture
):
    _run_model_backtest(fake_data_config)

    def edit_code(model: Any) -> None:
        # like editing the model's class between the sessions
        mocker.patch.object(
            SKLearnModel,
            "_source_sha256",
            new_callable=mocker.PropertyMock,
            return_value="edited code",
        )

    _run_strategy_backtest(fake_data_config, MODEL_RANGE, before_run=edit_code)

    recompute_spy.assert_called_once()
    assert "code has changed" in recompute_spy.call_args.kwargs["reason"]


def test_model_setup_changed_recomputes_trading_df(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _run_model_backtest(fake_data_config)

    _run_strategy_backtest(
        fake_data_config,
        MODEL_RANGE,
        before_run=lambda model: model.load_params({"threshold": 0.5}),
    )

    recompute_spy.assert_called_once()
    assert "setup" in recompute_spy.call_args.kwargs["reason"]


def test_child_model_not_loaded_raises_before_its_trading_df_is_reused(
    fake_data_config: pf.DataConfig,
):
    _run_model_backtest(fake_data_config)

    # load=False and no model.load(): the saved df can't be checked against the saved model
    with pytest.raises(RuntimeError, match="has not been loaded"):
        _run_strategy_backtest(fake_data_config, MODEL_RANGE, load=False)


def test_save_df_on_unsaved_trained_model_raises(fake_data_config: pf.DataConfig):
    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    model = engine.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config=fake_data_config)
    engine.run()

    # freshly trained without save(): save_df() refuses rather than writing model_sha256=None
    _train_step(model)
    model.update_df(model.predict(model.X))
    with pytest.raises(RuntimeError, match=r"call save\(\) on the model first"):
        model.save_df()

    # save() + save_df() succeeds, then retrain without save(): save_df() raises and leaves saved df intact
    _save_step(model)
    saved_sha = _saved_model_sha256(model)
    _save_df_step(model)
    _train_step(model, target_offset=1.0)
    model.update_df(model.predict(model.X))
    with pytest.raises(RuntimeError, match=r"call save\(\) on the model first"):
        model.save_df()
    _assert_saved_df_stamp(model, MODEL_RANGE, saved_sha)


def test_load_df_after_retraining_in_session_without_saving_raises(
    fake_data_config: pf.DataConfig,
):
    _run_model_backtest(fake_data_config)

    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    model = engine.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config=fake_data_config)
    engine.run()

    # unloaded model cannot validate the saved df against its weights
    with pytest.raises(StaleArtifactError, match="not a saved model"):
        model.load_df()

    # once loaded, the saved df matches
    model.load()
    model.load_df()

    # retrain in-session without saving: weights diverge from the loaded file, so load_df() must go stale
    _train_step(model, target_offset=1.0)
    with pytest.raises(StaleArtifactError, match="not a saved model"):
        model.load_df()


# ----- Splits: a model saved under a split, used by a strategy -----
# A model is saved under its split, e.g. split=721_1d/trainval/model.joblib. A strategy's child model is built
# before any split is in use, so its trading df has its own slot (split=<recipe>/nosplit): a df the model backtest
# saved under a split (e.g. test) is never the strategy's, the strategy's df spans the whole data range.

HOLDOUT = 721
TRAIN_PATH = "split=721_1d/train/model.joblib"
TRAINVAL_PATH = "split=721_1d/trainval/model.joblib"


def _run_holdout_model_backtest(data_config: pf.DataConfig) -> None:
    """Trains under train, evaluates under test (saving its trading df), refits under trainval, on SPLIT_RANGE."""
    engine = pf.BacktestEngine(
        mode="vectorized", data_range=SPLIT_RANGE, dataset_splits=HOLDOUT
    )
    model = engine.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config)
    engine.run()
    with engine.use_split("train"):
        _train(model)
        model.save()
    with engine.use_split("test"):
        _save_df(model)
    # a refit from scratch, before use_split(), which checks the model in memory
    model.reset()
    with engine.use_split("trainval"):
        _train(model)
        model.save()
    BacktestEngine._remove_singleton()


def _retrain_trainval(data_config: pf.DataConfig) -> None:
    """A new holdout model backtest that trains the trainval model again into other weights, and saves it."""
    engine = pf.BacktestEngine(
        mode="vectorized", data_range=SPLIT_RANGE, dataset_splits=HOLDOUT
    )
    model = engine.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config)
    engine.run()
    with engine.use_split("trainval"):
        _train(model, target_offset=1.0)
        model.save()
    BacktestEngine._remove_singleton()


def _assert_recomputed(recompute_spy: Any, reason: str) -> None:
    recompute_spy.assert_called_once()
    assert reason in recompute_spy.call_args.kwargs["reason"]
    recompute_spy.reset_mock()


def test_split_strategy_cant_auto_load_a_model(
    fake_data_config: pf.DataConfig,
):
    _run_model_backtest(fake_data_config)

    # no split is in use during build: pfund can't pick train or trainval for the user
    with pytest.raises(RuntimeError, match="pass load=<artifact_path>"):
        _run_strategy_backtest(fake_data_config, SPLIT_RANGE, dataset_splits=HOLDOUT)


def test_no_split_strategy_doesnt_find_a_model_saved_under_a_split(
    fake_data_config: pf.DataConfig,
):
    _run_holdout_model_backtest(fake_data_config)

    with pytest.raises(
        FileNotFoundError,
        match="found no trained model in run 'default_run' under split=100_1d",
    ):
        _run_strategy_backtest(fake_data_config, SPLIT_RANGE)


@pytest.mark.parametrize(
    ("load", "part"), [(TRAINVAL_PATH, "trainval"), (TRAIN_PATH, "train")]
)
def test_split_strategy_loads_the_model_file_it_is_given(
    load: str, part: str, fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _run_holdout_model_backtest(fake_data_config)

    model = _run_strategy_backtest(
        fake_data_config, SPLIT_RANGE, dataset_splits=HOLDOUT, load=load
    )

    assert model.trained_on[-1].part == part
    # the df the model backtest saved under test isn't the strategy's
    _assert_recomputed(recompute_spy, "no saved trading df")
    BacktestEngine._remove_singleton()

    _run_strategy_backtest(
        fake_data_config, SPLIT_RANGE, dataset_splits=HOLDOUT, load=load
    )

    recompute_spy.assert_not_called()


def test_split_strategy_warns_in_sample_only_on_the_rows_the_model_saw(
    fake_data_config: pf.DataConfig,
):
    _run_holdout_model_backtest(fake_data_config)

    def use_splits(engine: BacktestEngine) -> None:
        # the trainval refit never saw the test rows
        with warnings.catch_warnings():
            warnings.simplefilter("error", InSampleWarning)
            with engine.use_split("test"):
                pass
        with (
            pytest.warns(InSampleWarning, match="'train' set"),
            engine.use_split("train"),
        ):
            pass

    _run_strategy_backtest(
        fake_data_config,
        SPLIT_RANGE,
        dataset_splits=HOLDOUT,
        load=TRAINVAL_PATH,
        after_run=use_splits,
    )


def test_split_strategy_recomputes_after_its_model_file_is_retrained(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _run_holdout_model_backtest(fake_data_config)
    _run_strategy_backtest(
        fake_data_config, SPLIT_RANGE, dataset_splits=HOLDOUT, load=TRAINVAL_PATH
    )
    BacktestEngine._remove_singleton()
    recompute_spy.reset_mock()

    _retrain_trainval(fake_data_config)  # save_df() forgotten
    _run_strategy_backtest(
        fake_data_config, SPLIT_RANGE, dataset_splits=HOLDOUT, load=TRAINVAL_PATH
    )

    _assert_recomputed(recompute_spy, "another model")


def test_split_strategy_switching_model_files_recomputes(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _run_holdout_model_backtest(fake_data_config)

    # both model files share the strategy's one df slot, a switch makes its signals another model's
    for i, (load, reason) in enumerate(
        [
            (TRAINVAL_PATH, "no saved trading df"),
            (TRAIN_PATH, "another model"),
            (TRAINVAL_PATH, "another model"),
        ]
    ):
        if i > 0:
            BacktestEngine._remove_singleton()
        _run_strategy_backtest(
            fake_data_config, SPLIT_RANGE, dataset_splits=HOLDOUT, load=load
        )
        _assert_recomputed(recompute_spy, reason)


def test_model_saved_under_a_split_leaves_the_no_split_one_as_is(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _, pred = _run_model_backtest(fake_data_config)
    _run_holdout_model_backtest(fake_data_config)

    model = _run_strategy_backtest(fake_data_config, MODEL_RANGE)

    assert_array_equal(model.predict(model.X), pred)
    recompute_spy.assert_not_called()


def test_split_strategy_loads_a_model_of_another_split_recipe(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _, pred = _run_model_backtest(fake_data_config)

    model = _run_strategy_backtest(
        fake_data_config,
        SPLIT_RANGE,
        dataset_splits=HOLDOUT,
        load="split=100_1d/train/model.joblib",
    )

    assert model.trained_on[-1].split_recipe.label == "100"
    _assert_recomputed(recompute_spy, "no saved trading df")


def test_split_strategy_loads_a_cross_validation_fold(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    dataset_splits: DatasetSplitsDict = {
        "test": 0.25,
        "folds": pf.WalkForward(n_splits=2),
    }
    engine = pf.BacktestEngine(
        mode="vectorized", data_range=SPLIT_RANGE, dataset_splits=dataset_splits
    )
    model = engine.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, fake_data_config)
    engine.run()
    for fold in range(engine.dataset_splits.num_folds):
        model.reset()
        with engine.use_split("train", fold=fold):
            _train(model)
            model.save()
    BacktestEngine._remove_singleton()

    model = _run_strategy_backtest(
        fake_data_config,
        SPLIT_RANGE,
        dataset_splits=dataset_splits,
        load="split=WalkForward_1d/train/fold=1/model.joblib",
    )

    assert (model.trained_on[-1].part, model.trained_on[-1].fold) == ("train", 1)
    _assert_recomputed(recompute_spy, "no saved trading df")


def test_strategy_on_an_overlapping_range_warns_in_sample(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _run_model_backtest(fake_data_config)

    with pytest.warns(InSampleWarning, match="'train' set"):
        _run_strategy_backtest(fake_data_config, OVERLAPPING_RANGE, load=MODEL_PATH)

    _assert_recomputed(recompute_spy, "data range")


# ----- Child features and parents of models: their trading df is reused or recomputed by their stamps, a child's included -----


class CloseFeature(pf.Feature):
    def transform(self, X: Any, *args: Any, **kwargs: Any) -> Any:
        return X.get_column("BYBIT_BTC_USDT_PERPETUAL:1_MINUTE:close")


def _run_strategy_with_feature(
    data_config: pf.DataConfig, data_range: tuple[str, str]
) -> None:
    engine = pf.BacktestEngine(mode="vectorized", data_range=data_range)
    strategy = engine.add_strategy(MyStrategy(), "1m")
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_data(strategy, data_config)
    feature = strategy.add_feature(CloseFeature(), "1m")
    _add_data(feature, data_config)
    engine.run()
    BacktestEngine._remove_singleton()


def test_child_feature_trading_df_is_reused_on_its_data_range(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _run_strategy_with_feature(fake_data_config, MODEL_RANGE)
    _assert_recomputed(recompute_spy, "no saved trading df")

    _run_strategy_with_feature(fake_data_config, MODEL_RANGE)
    recompute_spy.assert_not_called()

    _run_strategy_with_feature(fake_data_config, OTHER_RANGE)
    _assert_recomputed(recompute_spy, "data range")


def _add_model_with_feature(parent: Any, data_config: pf.DataConfig) -> tuple[Any, Any]:
    model = parent.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config)
    feature = model.add_feature(CloseFeature(), "1m")
    _add_data(feature, data_config)
    return model, feature


def test_model_df_is_recomputed_when_its_child_feature_changes(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    model, _ = _add_model_with_feature(engine, fake_data_config)
    engine.run()
    _train(model)
    model.save()
    _save_df(model)
    BacktestEngine._remove_singleton()
    recompute_spy.reset_mock()

    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    strategy = engine.add_strategy(MyStrategy(), "1m")
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_data(strategy, fake_data_config)
    model, feature = _add_model_with_feature(strategy, fake_data_config)
    feature.load_params({"window": 2})
    engine.run()

    # the feature's own df is stale, and the model's too: a parent's setup stamps its children's
    reasons = {
        call.args[0].name: call.kwargs["reason"]
        for call in recompute_spy.call_args_list
    }
    assert reasons.keys() == {feature.name, model.name}
    assert "setup" in reasons[feature.name]
    assert "setup" in reasons[model.name]


def _run_strategy_with_feature_over_model(
    data_config: pf.DataConfig, data_range: tuple[str, str]
) -> tuple[str, str]:
    """Runs strategy -> feature (a non-backtestee child) -> model, returns the feature's and the model's names."""
    engine = pf.BacktestEngine(mode="vectorized", data_range=data_range)
    strategy = engine.add_strategy(MyStrategy(), "1m")
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_data(strategy, data_config)
    feature = strategy.add_feature(CloseFeature(), "1m")
    _add_data(feature, data_config)
    model = feature.add_model(LinearRegression(), "1m", df_form="wide")
    _add_data(model, data_config)
    engine.run()
    BacktestEngine._remove_singleton()
    return feature.name, model.name


def test_parent_df_is_recomputed_when_its_child_model_is_retrained(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    _run_model_session(fake_data_config, ["train", "save", "save_df"])
    # the feature's df is computed from the first model's signals and saved
    _run_strategy_with_feature_over_model(fake_data_config, MODEL_RANGE)
    recompute_spy.reset_mock()

    # save_df() forgotten: the model's df is caught by its own stamp, the feature's only via its child's
    _run_model_session(fake_data_config, ["retrain", "save"])
    feature_name, model_name = _run_strategy_with_feature_over_model(
        fake_data_config, MODEL_RANGE
    )

    reasons = {
        call.args[0].name: call.kwargs["reason"]
        for call in recompute_spy.call_args_list
    }
    assert reasons.keys() == {feature_name, model_name}
    assert "another model" in reasons[model_name]
    # the feature's df holds signals derived from the old model, its stamp tracks its direct child's df digest
    assert "child" in reasons[feature_name]
    assert model_name in reasons[feature_name]


def test_parent_df_is_recomputed_under_mtflow_run_when_child_model_is_retrained(
    fake_data_config: pf.DataConfig,
    recompute_spy: Any,
    mocker: MockerFixture,
):
    """_prepare_run() freezes static _component_sha256 before child models auto-load;
    the dynamic trading df stamp must still detect a retrained child model under an mtflow run.
    """
    from pfund_blocks.enums import Environment

    model_session, _ = _run_model_backtest(fake_data_config)
    model_path = model_session._get_model_path(("train", 0))

    fake_run = mocker.Mock(
        env=Environment.BACKTEST,
        project="demo",
        metadata={},
    )
    fake_run.name = "run_001"

    def run_tracked_strategy() -> tuple[str, str]:
        engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
        strategy = engine.add_strategy(MyStrategy(), "1m")
        strategy.add_account(
            pf.SimulatedAccount("bybit", name="acct", balances={"USDT": 10_000})
        )
        _add_data(strategy, fake_data_config)
        feature = strategy.add_feature(CloseFeature(), "1m")
        _add_data(feature, fake_data_config)
        model = feature.add_model(
            LinearRegression(), "1m", df_form="wide", load=model_path
        )
        _add_data(model, fake_data_config)
        engine.run(run=fake_run)
        BacktestEngine._remove_singleton()
        return feature.name, model.name

    run_tracked_strategy()
    recompute_spy.reset_mock()

    # same model, same tracked run: both model and feature reuse their saved trading dfs
    run_tracked_strategy()
    recompute_spy.assert_not_called()

    # retrain and save the model (save_df() forgotten), then rerun the tracked strategy
    _run_model_session(fake_data_config, ["retrain", "save"])
    feature_name, model_name = run_tracked_strategy()

    reasons = {
        call.args[0].name: call.kwargs["reason"]
        for call in recompute_spy.call_args_list
    }
    assert reasons.keys() == {feature_name, model_name}
    assert "another model" in reasons[model_name]
    assert "child" in reasons[feature_name]
    assert model_name in reasons[feature_name]


def test_grandparent_df_is_recomputed_when_grandchild_model_is_retrained(
    fake_data_config: pf.DataConfig, recompute_spy: Any
):
    """Staleness propagates one hop at a time through arbitrary DAG depth: strategy -> outer -> inner -> model."""

    def run_deep_strategy() -> tuple[str, str, str]:
        engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
        strategy = engine.add_strategy(MyStrategy(), "1m")
        strategy.add_account(
            pf.SimulatedAccount("bybit", name="acct", balances={"USDT": 10_000})
        )
        _add_data(strategy, fake_data_config)
        outer = strategy.add_feature(CloseFeature(), "1m", name="outer_feature")
        _add_data(outer, fake_data_config)
        inner = outer.add_feature(CloseFeature(), "1m", name="inner_feature")
        _add_data(inner, fake_data_config)
        model = inner.add_model(LinearRegression(), "1m", df_form="wide")
        _add_data(model, fake_data_config)
        engine.run()
        BacktestEngine._remove_singleton()
        return outer.name, inner.name, model.name

    _run_model_session(fake_data_config, ["train", "save", "save_df"])
    run_deep_strategy()
    recompute_spy.reset_mock()

    # unchanged rerun: all three reuse
    run_deep_strategy()
    recompute_spy.assert_not_called()

    # retrain model (with save_df() called too): inner and outer still recompute
    _run_model_session(fake_data_config, ["retrain", "save", "save_df"])
    outer_name, inner_name, _ = run_deep_strategy()

    reasons = {
        call.args[0].name: call.kwargs["reason"]
        for call in recompute_spy.call_args_list
    }
    assert reasons.keys() == {outer_name, inner_name}
    assert "child" in reasons[inner_name]
    assert inner_name in reasons[outer_name]


def _train_stacked_child(
    data_config: pf.DataConfig,
    *,
    name: str = "child_model",
    target_offset: float = 0.0,
) -> Any:
    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    child = engine.add_model(LinearRegression(), "1m", name=name, df_form="wide")
    _add_data(child, data_config)
    engine.run()
    _train(child, target_offset=target_offset)
    child.save()
    _save_df(child)
    child_path = child._get_model_path(("train", 0))
    BacktestEngine._remove_singleton()
    return child_path


def test_stacked_model_implicit_load_raises_when_child_model_is_retrained(
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """A parent model's weights record its direct children's signal digests (without data_range):
    loading on another data range passes with no warning, while retraining the child model makes
    implicit/auto loads raise before touching weights and explicit artifact_path loads warn.
    """
    child_path = _train_stacked_child(fake_data_config)

    # train and save parent_model -> child_model on MODEL_RANGE
    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    parent = engine.add_model(
        LinearRegression(), "1m", name="parent_model", df_form="wide"
    )
    _add_data(parent, fake_data_config)
    child = parent.add_model(
        LinearRegression(), "1m", name="child_model", df_form="wide"
    )
    _add_data(child, fake_data_config)
    engine.run()
    _train(parent)
    parent.save()
    _save_df(parent)
    parent_path = parent._get_model_path(("train", 0))
    BacktestEngine._remove_singleton()

    # Case A: another data range with the same child weights -> explicit load succeeds with no stale warning
    engine_other = pf.BacktestEngine(mode="vectorized", data_range=OTHER_RANGE)
    parent_other = engine_other.add_model(
        LinearRegression(), "1m", name="parent_model", df_form="wide"
    )
    _add_data(parent_other, fake_data_config)
    child_other = parent_other.add_model(
        LinearRegression(), "1m", name="child_model", df_form="wide", load=child_path
    )
    _add_data(child_other, fake_data_config)
    engine_other.run()
    warn_spy = mocker.spy(parent_other.logger, "warning")
    parent_other.load(artifact_path=parent_path)
    assert not any("is stale" in str(c.args[0]) for c in warn_spy.call_args_list)
    BacktestEngine._remove_singleton()

    # Case B: retrain child_model and save it; parent_model is NOT retrained
    _train_stacked_child(fake_data_config, target_offset=1.0)

    # B1: implicit slot load on parent_model raises before touching weights
    engine_reload = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    parent_reload = engine_reload.add_model(
        LinearRegression(), "1m", name="parent_model", df_form="wide"
    )
    _add_data(parent_reload, fake_data_config)
    child_reload = parent_reload.add_model(
        LinearRegression(), "1m", name="child_model", df_form="wide"
    )
    _add_data(child_reload, fake_data_config)
    engine_reload.run()
    _train(parent_reload, target_offset=5.0)
    pred_before = parent_reload.predict(parent_reload.X)
    with pytest.raises(RuntimeError, match=r"child_model.*signals have changed"):
        parent_reload.load()
    assert_array_equal(parent_reload.predict(parent_reload.X), pred_before)

    # B2: explicit artifact_path warns and loads parent_model's weights anyway
    warn_spy.reset_mock()
    parent_reload.load(artifact_path=parent_path)
    assert any(
        "is stale" in str(c.args[0]) and "child_model" in str(c.args[0])
        for c in warn_spy.call_args_list
    )
    BacktestEngine._remove_singleton()

    # B3: strategy auto-loading parent_model raises before running predictions on the new child
    engine_strat = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    strategy = engine_strat.add_strategy(MyStrategy(), "1m")
    strategy.add_account(pf.SimulatedAccount("bybit", balances={"USDT": 10_000}))
    _add_data(strategy, fake_data_config)
    strat_parent = strategy.add_model(
        LinearRegression(), "1m", name="parent_model", df_form="wide"
    )
    _add_data(strat_parent, fake_data_config)
    strat_child = strat_parent.add_model(
        LinearRegression(), "1m", name="child_model", df_form="wide"
    )
    _add_data(strat_child, fake_data_config)
    with pytest.raises(RuntimeError, match=r"child_model.*signals have changed"):
        engine_strat.run()
    BacktestEngine._remove_singleton()


def test_stacked_model_through_feature_detects_retrained_grandchild_model(
    fake_data_config: pf.DataConfig,
):
    """Retraining a grandchild model propagates through a middle feature's signal digest to the parent model."""
    _train_stacked_child(fake_data_config, name="leaf_model")

    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    parent = engine.add_model(
        LinearRegression(), "1m", name="top_model", df_form="wide"
    )
    _add_data(parent, fake_data_config)
    bridge = parent.add_feature(CloseFeature(), "1m", name="bridge_feature")
    _add_data(bridge, fake_data_config)
    leaf = bridge.add_model(LinearRegression(), "1m", name="leaf_model", df_form="wide")
    _add_data(leaf, fake_data_config)
    engine.run()
    _train(parent)
    parent.save()
    BacktestEngine._remove_singleton()

    # retrain leaf_model; top_model's direct child is bridge_feature
    _train_stacked_child(fake_data_config, name="leaf_model", target_offset=1.0)

    engine_reload = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    parent_reload = engine_reload.add_model(
        LinearRegression(), "1m", name="top_model", df_form="wide"
    )
    _add_data(parent_reload, fake_data_config)
    bridge_reload = parent_reload.add_feature(
        CloseFeature(), "1m", name="bridge_feature"
    )
    _add_data(bridge_reload, fake_data_config)
    leaf_reload = bridge_reload.add_model(
        LinearRegression(), "1m", name="leaf_model", df_form="wide"
    )
    _add_data(leaf_reload, fake_data_config)
    engine_reload.run()
    with pytest.raises(RuntimeError, match=r"bridge_feature.*signals have changed"):
        parent_reload.load()
    BacktestEngine._remove_singleton()


def test_save_and_save_df_raise_when_child_model_is_unsaved(
    fake_data_config: pf.DataConfig,
):
    """Saving a parent model or parent feature df refuses to stamp an unsaved child/grandchild model."""
    _train_stacked_child(fake_data_config, name="leaf_model")

    engine = pf.BacktestEngine(mode="vectorized", data_range=MODEL_RANGE)
    parent = engine.add_model(
        LinearRegression(), "1m", name="top_model", df_form="wide"
    )
    _add_data(parent, fake_data_config)
    bridge = parent.add_feature(CloseFeature(), "1m", name="bridge_feature")
    _add_data(bridge, fake_data_config)
    leaf = bridge.add_model(LinearRegression(), "1m", name="leaf_model", df_form="wide")
    _add_data(leaf, fake_data_config)
    engine.run()

    # retrain leaf_model in-session without saving -> None propagates through bridge_feature
    _train(leaf, target_offset=3.0)
    assert leaf.get_signal_digest() is None
    assert bridge.get_signal_digest() is None

    _train(parent)
    with pytest.raises(
        RuntimeError, match=r"bridge_feature.*unsaved or unloaded.*save\(\)"
    ):
        parent.save()

    with pytest.raises(
        RuntimeError, match=r"leaf_model.*unsaved or unloaded.*save\(\)"
    ):
        bridge.save_df()
    BacktestEngine._remove_singleton()


def test_cv_load_df_is_stale_when_cv_recipe_differs(
    fake_data_config: pf.DataConfig,
):
    """Different WalkForward recipes share split_WalkForward_1d table keys; load_df() must reject mismatched recipes."""
    eng1 = pf.BacktestEngine(
        mode="vectorized",
        data_range=SPLIT_RANGE,
        dataset_splits={"test": 0.25, "folds": pf.WalkForward(n_splits=2)},
    )
    f1 = eng1.add_feature(CloseFeature(), "1m", name="cv_feat")
    _add_data(f1, fake_data_config)
    eng1.run()
    with eng1.use_split("test"):
        f1.update_df(f1.transform(f1.X))
        f1.save_df()
    with eng1.use_split("train", fold=0):
        f1.update_df(f1.transform(f1.X))
        f1.save_df()
    BacktestEngine._remove_singleton()

    eng2 = pf.BacktestEngine(
        mode="vectorized",
        data_range=SPLIT_RANGE,
        dataset_splits={"test": 0.5, "folds": pf.WalkForward(n_splits=3)},
    )
    f2 = eng2.add_feature(CloseFeature(), "1m", name="cv_feat")
    _add_data(f2, fake_data_config)
    eng2.run()
    with (
        eng2.use_split("test"),
        pytest.raises(StaleArtifactError, match="dataset_splits"),
    ):
        f2.load_df()
    with (
        eng2.use_split("train", fold=0),
        pytest.raises(StaleArtifactError, match="dataset_splits"),
    ):
        f2.load_df()
    BacktestEngine._remove_singleton()


def test_mtflow_data_artifact_digest_differs_across_splits(
    fake_data_config: pf.DataConfig,
    mocker: MockerFixture,
):
    """Logging ArtifactType.data under different splits produces distinct mtflow artifact digests."""
    from pfund_blocks.enums import Environment

    fake_run = mocker.Mock(env=Environment.BACKTEST, project="demo", metadata={})
    fake_run.name = "run_split_digests"
    eng = pf.BacktestEngine(
        mode="vectorized", data_range=SPLIT_RANGE, dataset_splits=HOLDOUT
    )
    feat = eng.add_feature(CloseFeature(), "1m", name="split_digest_feat")
    _add_data(feat, fake_data_config)
    eng.run(run=fake_run)

    with eng.use_split("train"):
        feat.update_df(feat.transform(feat.X))
        feat.save_df()
        train_digest = feat._get_artifact_spec("data")["digest"]
    with eng.use_split("test"):
        feat.update_df(feat.transform(feat.X))
        feat.save_df()
        test_digest = feat._get_artifact_spec("data")["digest"]
    assert train_digest != test_digest
    BacktestEngine._remove_singleton()


@pytest.mark.parametrize(
    ("load", "split_name"),
    [(TRAIN_PATH, "train"), (TRAINVAL_PATH, "trainval")],
)
def test_child_model_warns_in_sample_on_its_exact_training_split(
    load: str,
    split_name: Literal["train", "trainval"],
    fake_data_config: pf.DataConfig,
):
    """A child model inside a strategy must warn InSampleWarning even on the exact split it was trained on."""
    _run_holdout_model_backtest(fake_data_config)

    def check_split(engine: BacktestEngine) -> None:
        with (
            pytest.warns(InSampleWarning, match=f"'{split_name}' set"),
            engine.use_split(split_name),
        ):
            pass

    _run_strategy_backtest(
        fake_data_config,
        SPLIT_RANGE,
        dataset_splits=HOLDOUT,
        load=load,
        after_run=check_split,
    )
