"""Tests BaseModel: delegation to the underlying model, to_signals(), load() and the model swap."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from pfund.backtest.cv.dataset_splits import TrainedOn

import hashlib
import json

import numpy as np
import polars as pl
import pytest
import torch
from sklearn.linear_model import LinearRegression

from pfund.components.models.model_base import BaseModel
from pfund.components.models.sklearn_model import SKLearnModel
from pfund.signals import Signals


class Net:
    """A minimal underlying model: its state is a list of weights."""

    def __init__(self, weights: list[float] | None = None):
        self.weights = weights or [1.0, 2.0]

    def forward(self, x: float) -> float:
        return x * self.weights[0]

    @property
    def broken(self) -> Any:
        # an AttributeError raised from inside the property
        raise AttributeError("missing_inside_property")


class DummyModel(BaseModel[Any]):
    def predict(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> np.ndarray:
        return X.to_numpy()

    def _encode(self) -> bytes:
        return json.dumps(self.model.weights).encode()

    def _decode(self, data: bytes) -> list[float]:
        return json.loads(data)

    def _restore_state(self, state: list[float]) -> None:
        self.model.weights = state


# stand-ins for TrainedOn entries, BaseModel only carries them around
TRAINED_ON = cast("list[TrainedOn]", ["first", "second"])


@pytest.fixture
def model() -> DummyModel:
    return DummyModel(Net())


class TestModelMethodCollisions:
    def test_shared_public_method_is_rejected(self):
        class CollidingNet(Net):
            def to_signals(self) -> None: ...

        with pytest.raises(TypeError, match="to_signals"):
            DummyModel(CollidingNet())

    def test_predict_is_allowed(self):
        class PredictingNet(Net):
            def predict(self) -> None: ...

        DummyModel(PredictingNet())


class TestGetattr:
    def test_delegates_to_the_underlying_model(self, model: DummyModel):
        assert model.forward(3.0) == 3.0
        assert model.weights == [1.0, 2.0]

    def test_underscore_names_are_not_delegated(self, model: DummyModel):
        model.model._secret = 1
        with pytest.raises(AttributeError):
            _ = model._secret

    def test_missing_attribute_names_both(self, model: DummyModel):
        with pytest.raises(AttributeError, match="both have no attribute 'nope'"):
            _ = model.nope

    def test_error_inside_a_model_property_is_chained(self, model: DummyModel):
        with pytest.raises(AttributeError) as exc_info:
            _ = model.broken
        assert isinstance(exc_info.value.__cause__, AttributeError)
        assert "missing_inside_property" in str(exc_info.value.__cause__)

    def test_unset_model_does_not_recurse(self):
        # e.g. mid-unpickle, before __init__ has set anything
        bare = DummyModel.__new__(DummyModel)
        with pytest.raises(AttributeError, match="has no attribute 'forward'"):
            _ = bare.forward


class TestModelSetter:
    def test_swapping_the_model_clears_what_load_recorded(self, model: DummyModel):
        model._last_weights_sha256 = "abc"
        model._trained_on = TRAINED_ON
        new_net = Net([5.0])
        model.model = new_net
        assert model.model is new_net
        assert model._last_weights_sha256 is None
        assert model.trained_on == []


class TestToSignals:
    def test_1d_prediction_uses_the_model_name(self, model: DummyModel):
        signals = model.to_signals(np.array([1.0, 2.0]))
        assert isinstance(signals, Signals)
        assert list(signals) == ["DummyModel"]
        np.testing.assert_array_equal(signals["DummyModel"], [1.0, 2.0])

    def test_2d_prediction_gets_one_column_per_last_dim(self, model: DummyModel):
        signals = model.to_signals(np.array([[1.0, 10.0], [2.0, 20.0]]))
        assert list(signals) == ["DummyModel-0", "DummyModel-1"]
        np.testing.assert_array_equal(signals["DummyModel-1"], [10.0, 20.0])

    def test_middle_dims_are_packed_into_cells(self, model: DummyModel):
        pred = np.arange(12.0).reshape(2, 3, 2)
        signals = model.to_signals(pred)
        np.testing.assert_array_equal(signals["DummyModel-0"], pred[..., 0])
        assert signals["DummyModel-0"].shape == (2, 3)

    def test_torch_tensor_is_converted(self, model: DummyModel):
        signals = model.to_signals(torch.tensor([1.0, 2.0], requires_grad=True))
        assert isinstance(signals["DummyModel"], np.ndarray)
        np.testing.assert_array_equal(signals["DummyModel"], [1.0, 2.0])

    def test_bfloat16_tensor_is_converted(self, model: DummyModel):
        # numpy has no bfloat16, a bf16 model's predictions must still become signals
        signals = model.to_signals(torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
        np.testing.assert_array_equal(signals["DummyModel"], [1.0, 2.0])

    def test_scalar_is_rejected(self, model: DummyModel):
        with pytest.raises(ValueError, match="scalar"):
            model.to_signals(np.array(1.0))

    def test_set_signal_cols_are_used(self, model: DummyModel):
        model.set_signal_cols(["up", "down"])
        signals = model.to_signals(np.array([[1.0, 0.0]]))
        assert list(signals) == ["up", "down"]

    def test_1d_prediction_with_several_signal_cols_is_rejected(
        self, model: DummyModel
    ):
        model.set_signal_cols(["up", "down"])
        with pytest.raises(ValueError, match="prediction is 1D"):
            model.to_signals(np.array([1.0, 2.0]))

    def test_last_dim_must_match_signal_cols(self, model: DummyModel):
        model.set_signal_cols(["up", "down"])
        with pytest.raises(ValueError, match="Expected 2 signal columns"):
            model.to_signals(np.ones((2, 3)))

    def test_default_signal_cols_are_kept_for_later_calls(self, model: DummyModel):
        model.to_signals(np.ones((1, 2)))
        with pytest.raises(ValueError, match="prediction is 1D"):
            model.to_signals(np.ones(2))


class TestSourceProvenance:
    def test_source_classes_include_the_underlying_model(self, model: DummyModel):
        source_classes = model._get_source_classes()
        assert DummyModel in source_classes
        assert Net in source_classes

    def test_builtin_adapter_records_the_callers_file(self):
        model = SKLearnModel(LinearRegression())
        assert model._source_file_path_provided is not None
        assert model._source_file_path_provided.resolve().samefile(__file__)

    def test_caller_not_on_disk_records_nothing(self):
        # e.g. a notebook cell: its file isn't on disk, the frames above it are the notebook's own code
        namespace: dict[str, Any] = {
            "SKLearnModel": SKLearnModel,
            "LinearRegression": LinearRegression,
        }
        cell = compile(
            "model = SKLearnModel(LinearRegression())",
            "/nonexistent/ipykernel_1/cell.py",
            "exec",
        )
        exec(cell, namespace)
        assert namespace["model"]._source_file_path_provided is None

    def test_user_defined_model_keeps_its_class_file(self, model: DummyModel):
        assert model._source_file_path_provided is None


class TestLoad:
    @pytest.fixture(autouse=True)
    def built(self, model: DummyModel, mocker: MockerFixture) -> None:
        """Gives the model the artifact storage engine.run() builds, load() needs it."""
        model.store._blob_io = mocker.Mock()

    def test_raises_before_build(self, model: DummyModel, mocker: MockerFixture):
        model.store._blob_io = None
        load_artifact = mocker.patch.object(model._feed, "load_artifact")

        with pytest.raises(
            RuntimeError, match=r"can't be loaded before engine\.run\(\)"
        ):
            model.load()

        load_artifact.assert_not_called()

    @pytest.fixture
    def saved(self, model: DummyModel, mocker: MockerFixture) -> Any:
        """Makes the feed return weights [7, 8] stamped with two trained_on entries."""
        metadata = mocker.Mock(trained_on=TRAINED_ON, child_signal_digests={})
        mocker.patch.object(
            model._feed,
            "load_artifact",
            return_value=(json.dumps([7.0, 8.0]).encode(), metadata),
        )
        mocker.patch.object(model, "_get_stale_reason", return_value=None)
        return metadata

    def test_restores_the_state_and_records_metadata(
        self, model: DummyModel, saved: Any
    ):
        model.load()
        assert model.model.weights == [7.0, 8.0]
        assert model._last_weights_sha256 == hashlib.sha256(model._encode()).hexdigest()
        assert model.trained_on == TRAINED_ON

    def test_artifact_path_is_passed_to_the_feed(
        self, model: DummyModel, mocker: MockerFixture
    ):
        load_artifact = mocker.patch.object(
            model._feed, "load_artifact", return_value=(b"[3.0]", None)
        )
        mocker.patch.object(model, "_get_stale_reason", return_value=None)
        model.load(artifact_path="split=x/train/model.bin")
        assert (
            load_artifact.call_args.kwargs["artifact_path"] == "split=x/train/model.bin"
        )

    def test_unstamped_model_has_no_trained_on(
        self, model: DummyModel, mocker: MockerFixture
    ):
        mocker.patch.object(model._feed, "load_artifact", return_value=(b"[3.0]", None))
        mocker.patch.object(model, "_get_stale_reason", return_value=None)
        model.load()
        assert model.model.weights == [3.0]
        assert model._last_weights_sha256 is not None
        assert model.trained_on == []

    def test_stale_model_is_warned_but_loaded(
        self, model: DummyModel, saved: Any, mocker: MockerFixture
    ):
        mocker.patch.object(
            model, "_get_stale_reason", return_value="its code has changed"
        )
        model._logger = mocker.Mock()
        model.load()
        model._logger.warning.assert_called_once()
        assert "its code has changed" in model._logger.warning.call_args.args[0]
        assert model.model.weights == [7.0, 8.0]

    def test_implicit_load_raises_when_child_signals_changed(
        self, model: DummyModel, saved: Any
    ):
        saved.child_signal_digests = {"child_model": "old_digest"}
        with pytest.raises(RuntimeError, match=r"child_model.*signals have changed"):
            model.load()
        # weights are untouched on raise
        assert model.model.weights == [1.0, 2.0]

    def test_non_bytes_artifact_is_rejected(
        self, model: DummyModel, mocker: MockerFixture
    ):
        mocker.patch.object(model._feed, "load_artifact", return_value=("text", None))
        with pytest.raises(TypeError, match="expected bytes"):
            model.load()

    def test_split_is_backtest_only(self, model: DummyModel):
        with pytest.raises(RuntimeError, match="only available in backtesting"):
            model.load(split="train")


class TestAutoLoad:
    @pytest.mark.parametrize(
        ("load_path", "expected_artifact_path"),
        [
            pytest.param(True, None, id="default"),
            pytest.param(
                "split=x/train/model.bin", "split=x/train/model.bin", id="path"
            ),
        ],
    )
    def test_loads(
        self,
        model: DummyModel,
        mocker: MockerFixture,
        load_path: bool | str,
        expected_artifact_path: str | None,
    ):
        load = mocker.patch.object(model, "load")
        model._load_path = load_path
        model._auto_load()
        load.assert_called_once_with(artifact_path=expected_artifact_path)

    def test_false_skips_loading(self, model: DummyModel, mocker: MockerFixture):
        load = mocker.patch.object(model, "load")
        model._load_path = False
        model._auto_load()
        load.assert_not_called()


class TestBacktestOnlyMethods:
    @pytest.mark.parametrize(
        ("method", "args"),
        [
            pytest.param("reset", (), id="reset"),
            pytest.param("save", (), id="save"),
            pytest.param("save_checkpoint", ({}, 1), id="save_checkpoint"),
            pytest.param("load_checkpoint", (), id="load_checkpoint"),
        ],
    )
    def test_raises_outside_backtesting(
        self, model: DummyModel, method: str, args: tuple[Any, ...]
    ):
        with pytest.raises(RuntimeError, match=rf"'DummyModel'\.{method}\(\)"):
            getattr(model, method)(*args)

    def test_init_does_not_eagerly_encode_initial_weights(self, mocker: MockerFixture):
        encode = mocker.spy(DummyModel, "_encode")
        DummyModel(Net([1.0, 2.0]))
        encode.assert_not_called()
