from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast, override

if TYPE_CHECKING:
    from pathlib import Path

    import equinox as eqx
    import polars as pl
    import torch.nn as nn
    from flax import linen
    from jax import Array
    from numpy.typing import NDArray
    from pfund_blocks.resolution import Resolution
    from sklearn.base import BaseEstimator
    from torch import Tensor

    from pfund._pfeed_source.component.data_handler import ModelArtifactMetadata
    from pfund.backtest.cv.dataset_splits import FoldNum, SplitPart, TrainedOn
    from pfund.engines.contexts.base_engine_context import BaseEngineContext
    from pfund.enums import RunMode
    from pfund.typing import ComponentName

    type UnderlyingModel = nn.Module | BaseEstimator | linen.Module | eqx.Module
    # what predict() returns, converted to signals by to_signals()
    type Prediction = NDArray[Any] | Tensor | Array

import hashlib
import sys
from abc import ABC, abstractmethod

import numpy as np

from pfund.components._mixins.component_mixin import ComponentMixin
from pfund.components.models.model_meta import MetaModel
from pfund.enums import ArtifactType, ComponentType
from pfund.signals import Signals


def _get_caller_source_file_path() -> str | None:
    """Walks up the call stack and returns the file of the first caller outside `pfund/`.

    Used when a built-in adapter is instantiated directly (e.g. `pf.PyTorchModel(net)`) or via
    auto-wrapping (`engine.add_model(LinearRegression())`), where `inspect.getsourcefile(type(self))`
    would otherwise resolve to pfund's own adapter file instead of the user's script.
    Returns None if that caller's file isn't on disk (e.g. a REPL or notebook cell):
    the walk stops there, frames above it are the REPL's / notebook's own code, not the user's.
    """
    import inspect
    from pathlib import Path

    pfund_package_path = Path(__file__).resolve().parents[2]
    frame = inspect.currentframe()
    try:
        frame = frame.f_back if frame is not None else None
        while frame is not None:
            source_file_path = Path(frame.f_code.co_filename).resolve()
            if not source_file_path.is_relative_to(pfund_package_path):
                return str(source_file_path) if source_file_path.is_file() else None
            frame = frame.f_back
    finally:
        del frame
    return None


class BaseModel[UnderlyingModelT: UnderlyingModel = Any](
    ComponentMixin, ABC, metaclass=MetaModel
):
    """Wraps an underlying ML model, e.g. a torch nn.Module or an sklearn estimator.

    Generic over the underlying model's type, so `self.model` keeps it,
    e.g. self.model is TorchLinearRegression in PyTorchModel[TorchLinearRegression].

    The default is Any, not UnderlyingModel: BaseModel is invariant in it (self.model is writable),
    so a bare BaseModel annotation, e.g. a [ModelT: BaseModel] bound, must accept any BaseModel[...].

    Two hashes, set by load() and save(), both None until one of them runs:
    - _last_weights_sha256: hash of _encode() of the model in memory, i.e. the weights as they are now.
      Compared with a fresh _weights_sha256() to tell whether the weights changed since, i.e. it was trained,
      e.g. save() adds a trained_on entry only then, see BacktestModelMixin._resolve_trained_on_for_save().
    - _model_sha256: hash of the saved model file's bytes, i.e. which saved model the weights are.
      Stamped on the trading df by save_df() (see _get_signals_model_sha256()) and compared on load_df(),
      to tell whether the df was predicted by the loaded model, see DataFrameMixin._get_trading_df_stale_reason().
    They're equal after save(), and after load() for torch. Not after load() for sklearn: joblib.dump() of the
    loaded copy gives other bytes than the file the trained object was dumped to, though it's the same model, e.g.
        F = joblib.dump(trained)        # the file, save() writes it: _model_sha256 = hash(F)
        loaded = joblib.load(F)         # load(): same model, a new Python object
        X = joblib.dump(loaded)         # X != F: _last_weights_sha256 = hash(X), _model_sha256 = hash(F)
    So neither can do the other's job: the df's stamp hash(F) never equals hash(X),
    and a fresh dump of the loaded model, hash(X), never equals hash(F).
    """

    _allowed_model_method_collisions: ClassVar[frozenset[str]] = frozenset({"predict"})
    # file extensions of the bytes _encode() / _encode_checkpoint() produce, e.g. model.safetensors in storage.
    # adapters set their format's extension, a user model subclassing BaseModel directly can override them
    _artifact_extension: ClassVar[str] = ".bin"
    _checkpoint_extension: ClassVar[str] = ".bin"
    # the checkpoint dict's key of the model's state, saved by _encode_checkpoint() and loaded by load_checkpoint(), not the user's
    _checkpoint_model_key: ClassVar[str] = "model"

    def __init__(self, model: UnderlyingModelT, *args: Any, **kwargs: Any):
        self.__mixin_post_init__(ComponentType.model, model, *args, **kwargs)
        # what the saved model was trained on, oldest first, set by load() and save(), see trained_on
        self._trained_on: list[TrainedOn] = []
        # sha256 of the model's weights at the last load/save, None if never loaded or saved
        self._last_weights_sha256: str | None = None
        # sha256 of the saved model file the weights came from (load) or went to (save), None if neither;
        # the file's bytes, unlike _last_weights_sha256: e.g. joblib doesn't reproduce an sklearn model's bytes after a load
        self._model_sha256: str | None = None
        # whether _materialize() auto-loads the model (True), skips loading (False), or loads an artifact_path
        self._load_path: bool | str | Path = True
        self.model = model
        # Built-in adapters otherwise resolve their source artifact to this
        # pfund file. Capture the user's construction site here so both
        # PyTorchModel(model) and automatic wrapping retain user provenance.
        # User-defined wrapper classes keep their class file as the artifact.
        if type(self).__module__.startswith("pfund.") and (
            source_file_path := _get_caller_source_file_path()
        ):
            self._set_source_file_path(source_file_path)
        self._assert_no_model_method_collisions()

    @property
    def model(self) -> UnderlyingModelT:
        return self._model

    @model.setter
    def model(self, model: UnderlyingModelT) -> None:
        """Swaps the underlying model, e.g. a fresh one per fold: pfund knows nothing of its training,
        so what a load() / load_checkpoint() recorded is cleared, the next save() starts its trained_on afresh.

        Those loads set their metadata after putting the model in, so it isn't cleared by them.
        """
        self._model: UnderlyingModelT = model
        self._reset_weight_state()

    def _reset_weight_state(self) -> None:
        """Clears the model's loaded/saved weight hashes and training history."""
        self._last_weights_sha256 = None
        self._model_sha256 = None
        self._trained_on = []

    def _assert_no_model_method_collisions(self) -> None:
        import inspect

        component_methods = {
            name
            for name, _ in inspect.getmembers(type(self), predicate=callable)
            if not name.startswith("_")
        }
        underlying_model_methods = {
            name
            for name, _ in inspect.getmembers(type(self.model), predicate=callable)
            if not name.startswith("_")
        }
        collisions = (
            component_methods & underlying_model_methods
        ) - self._allowed_model_method_collisions
        if collisions:
            raise TypeError(
                f"'{self.__class__.__name__}' and its underlying model "
                + f"'{self.model.__class__.__name__}' define the same public "
                + f"method(s): {', '.join(sorted(collisions))}"
            )

    @abstractmethod
    def predict(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> Prediction:
        pass

    def __getattr__(self, name: str):
        """
        __getattr__ only fires when the attribute isn't found via normal lookup,
        so we only reach here for methods/attrs not defined on the wrapper.
        """
        # Skip underscore names:
        # (1) dunders like __reduce__/__getstate__ have
        # pickle-protocol meaning and must not silently resolve to self.model,
        # (2) single-underscore names are pfund-internal state — delegating them
        # risks silent collisions if the underlying model grows a same-named attr,
        # (3) avoids recursion during __init__/unpickle when private attrs may be
        # accessed before they're set on self.
        if name.startswith("_"):
            raise AttributeError(name)
        model = self.__dict__.get("_model")
        if model is None:
            # NOT self.name: _name may be unset too (e.g. mid-unpickle), and self.name would recurse back here
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
        try:
            return getattr(model, name)
        except AttributeError as err:
            # from err, not from None: the AttributeError may come from inside a property of the model
            raise AttributeError(
                f"'{self.name}' and its underlying model '{self.model.__class__.__name__}' both have no attribute '{name}'"
            ) from err

    def update_df(self, data: Prediction) -> None:
        """Stores the signals converted from predict()'s output, only available in backtesting.

        BacktestEngine puts BacktestModelMixin first in the MRO, which overrides this.
        """
        raise NotImplementedError(
            f"{self.name}.update_df() is only available in backtesting"
        )

    def to_signals(self, pred: Prediction) -> Signals:
        """Converts the output of predict() to signals

        Args:
            pred: the prediction returned by predict()

        Returns:
            Signals: The predicted signals.
        """
        torch = sys.modules.get("torch")
        is_tensor = torch is not None and isinstance(pred, torch.Tensor)
        if is_tensor:
            pred = pred.detach().cpu()
            # numpy has no bfloat16, .numpy() raises on it
            if pred.dtype == torch.bfloat16:
                pred = pred.float()
            pred = pred.numpy()
        else:
            # np.asarray() normalizes JAX/other array-likes; no copy if already ndarray
            pred = np.asarray(pred)
        if pred.ndim == 0:
            raise ValueError(
                f"{self.name} predict() returned a scalar; "
                + "expected one value per row"
            )
        if not self._signal_cols:
            num_cols = pred.shape[-1] if pred.ndim > 1 else 1
            signal_cols = self._get_default_signal_cols(num_cols)
            self.set_signal_cols(signal_cols)

        signal_cols = self._signal_cols
        num_signal_cols = len(signal_cols)
        if pred.ndim == 1:
            if num_signal_cols != 1:
                raise ValueError(
                    f"prediction is 1D but {self.name} has {num_signal_cols} signal columns: {signal_cols}"
                )
            signals = Signals({signal_cols[0]: pred})
        else:
            # last dimension = signal columns, everything in between is packed into cells
            if num_signal_cols != pred.shape[-1]:
                raise ValueError(
                    f"Expected {num_signal_cols} signal columns for {self.name}, but prediction has shape {pred.shape}"
                )
            signals = Signals()
            for i, col in enumerate(signal_cols):
                signals[col] = pred[..., i]
        return signals

    @override
    def _get_source_classes(self) -> list[type]:
        # the underlying model is code too, e.g. the user's nn.Module wrapped by pf.PyTorchModel
        return [*super()._get_source_classes(), *type(self.model).__mro__]

    @override
    def _hydrate(
        self,
        name: ComponentName,
        run_mode: RunMode,
        resolution: Resolution | str,
        engine_context: BaseEngineContext[Any],
        df_form: Literal["wide", "long"],
        load: bool | str | Path = True,
    ) -> None:
        """
        Args:
            load: Whether _materialize() auto-loads the model (True), skips loading (False),
                or loads from an explicit artifact_path. Passed through hydration so that an
                ActorProxy applies it only when its actor is created.
        """
        super()._hydrate(
            name=name,
            run_mode=run_mode,
            resolution=resolution,
            engine_context=engine_context,
            df_form=df_form,
        )
        self._load_path = load

    def _auto_load(self) -> None:
        if self._load_path is not False:
            artifact_path = None if self._load_path is True else self._load_path
            self.load(artifact_path=artifact_path)

    def _assert_loadable(self) -> None:
        """Raises if load() runs before engine.run() builds the model, its artifact storage doesn't exist yet.

        The storage is set up right before _materialize(), where _auto_load() loads the model,
        see ComponentMixin._build().
        """
        is_before_build = self.store._blob_io is None
        if is_before_build:
            raise RuntimeError(
                f"'{self.name}' can't be loaded before engine.run(): "
                + "pass load=True or load=<artifact_path> when adding it"
            )

    def _assert_loaded(self) -> None:
        """Raises if the model's weights didn't come from a saved model, i.e. neither load() nor save() ran.

        pfund only calls predict() on loaded weights: an untrained model gives signals without any error,
        e.g. a backtest child model added with load=False. Trained but unsaved weights count as not loaded.

        Raises:
            RuntimeError: the model hasn't been loaded.
        """
        if self._last_weights_sha256 is None:
            raise RuntimeError(
                f"'{self.name}' has not been loaded: pass load=True or load=<artifact_path> when adding it"
            )

    def _has_unchanged_weights(self, weights_sha256: str | None = None) -> bool:
        """True if the weights were loaded or saved and have not changed since."""
        return self._last_weights_sha256 is not None and self._last_weights_sha256 == (
            self._weights_sha256() if weights_sha256 is None else weights_sha256
        )

    def _record_saved_weights(
        self, weights_sha256: str, *, is_model_artifact: bool
    ) -> None:
        """Records weight hashes after save() (is_model_artifact=True) or save_checkpoint() (False)."""
        self._last_weights_sha256 = weights_sha256
        # a saved model file sets _model_sha256; a checkpoint is not a saved model artifact
        self._model_sha256 = weights_sha256 if is_model_artifact else None

    def _get_signals_model_sha256(self) -> str | None:
        """The saved model the current weights are, stamped on the trading df, see DataArtifactMetadata.model_sha256.

        None if the weights changed since the last load/save, e.g. trained again, they're no saved model.
        """
        return self._model_sha256 if self._has_unchanged_weights() else None

    @override
    def _get_signal_stamp(self) -> dict[str, Any]:
        # the saved model too: a retrained model changes this model's signal digest,
        # which propagates one hop at a time into every ancestor's child_signal_digests
        return {
            **super()._get_signal_stamp(),
            "model_sha256": self._get_signals_model_sha256(),
        }

    @override
    def _get_artifact_digest_stamp(self, artifact_type: ArtifactType) -> dict[str, Any]:
        stamp = super()._get_artifact_digest_stamp(artifact_type)
        if artifact_type == ArtifactType.model:
            stamp["model_sha256"] = self._model_sha256
        return stamp

    @override
    def save_df(self) -> None:
        """Saves the model's trading df, requiring the current weights to be a saved model first.

        Raises:
            RuntimeError: the model hasn't been loaded/saved, or its weights changed since the last load/save.
        """
        if self._get_signals_model_sha256() is None:
            raise RuntimeError(
                f"cannot save '{self.name}' trading df: its weights are not a saved model "
                + "(not loaded, or changed since the last load/save); call save() on the model first"
            )
        super().save_df()

    @override
    def start(self) -> None:
        # once before the first bar: a raise inside the per-bar forward() is only logged, trading would go on
        self._assert_loaded()
        super().start()

    @override
    def _materialize(self):
        self._auto_load()
        super()._materialize()

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "model": self.model.__class__.__name__,
        }

    @abstractmethod
    def _encode(self) -> bytes: ...

    def _weights_sha256(self, artifact: bytes | None = None) -> str:
        """Hashes the model's current weights (its _encode()), e.g. to tell whether it was trained since the last load or save."""
        return hashlib.sha256(
            self._encode() if artifact is None else artifact
        ).hexdigest()

    @abstractmethod
    def _decode(self, data: bytes) -> Any:
        """The model's state from the bytes _encode() produced, e.g. a state_dict, without loading it."""

    @abstractmethod
    def _restore_state(self, state: Any) -> None:
        """Restores a decoded state into the model, e.g. load_state_dict()."""

    def _get_initial_weights(self) -> bytes | None:
        """The model's weights as added, snapshotted for backtestee models by BacktestModelMixin; None if they can't be encoded yet."""
        return self._encode()

    def load(
        self,
        artifact_path: str | Path | None = None,
        *,
        split: SplitPart | tuple[SplitPart, FoldNum | None] | None = None,
    ) -> None:
        """Loads the saved model's weights and what it was trained on, the loaded file is logged by load_artifact().

        WARNING: only load an sklearn model (.joblib) from a source you trust. The file is a pickle,
        which can run any code when it's loaded, see SKLearnModel._decode().

        Args:
            artifact_path: the model file to load, e.g. one trained on another data selection.
                An absolute path, or one relative to the component's dir (<...>/runs/<env>/<project>/<run>/models/<name>),
                e.g. "split=721_1d/train/model.safetensors". None loads the model saved under the current split.
            split: backtest-only, see BacktestModelMixin.load(). Raises RuntimeError outside the BacktestEngine.

        Raises:
            RuntimeError: split was passed outside the BacktestEngine, or load() runs before engine.run().
            FileNotFoundError: no model is stored at the path, with its full path.
        """
        if split is not None:
            raise self._backtest_only_error(
                "load(split=...)",
                reason="dataset splits only exist in backtesting; pass artifact_path=... instead",
            )
        self._assert_loadable()
        data, metadata = self._feed.load_artifact(
            self, ArtifactType.model, artifact_path=artifact_path, include_metadata=True
        )
        metadata = cast("ModelArtifactMetadata | None", metadata)
        if artifact_path is None:
            self._assert_child_signals_match(metadata, artifact_kind="model")
        self._restore_saved_model(data, metadata)

    def _assert_child_signals_match(
        self,
        metadata: ModelArtifactMetadata | None,
        *,
        artifact_kind: Literal["model", "checkpoint"] = "model",
        artifact_path: str | Path | None = None,
    ) -> None:
        """Raises if a saved model/checkpoint's child signal digests no longer match current children.

        Called on implicit/slot loads before weights are restored so old weights are never silently
        applied to a retrained child model's signals; explicit artifact_path loads skip this and
        warn via _get_stale_reason().
        """
        if metadata is None:
            return
        if reason := self._get_child_signals_stale_reason(metadata):
            location = f" at {artifact_path}" if artifact_path is not None else ""
            loader = (
                "model.load(artifact_path=...)"
                if artifact_kind == "model"
                else "model.load_checkpoint(artifact_path=...)"
            )
            raise RuntimeError(
                f"'{self.name}' saved {artifact_kind}{location} is stale: {reason}; "
                + f"retrain and save it, or pass {loader} to use it anyway"
            )

    def _restore_saved_model(
        self, data: Any, metadata: ModelArtifactMetadata | None
    ) -> None:
        """Puts the saved model read by load() in place: its weights and what it was trained on."""
        if not isinstance(data, bytes):
            raise TypeError(
                f"saved model for '{self.name}' returned {type(data).__name__}, expected bytes"
            )
        # warn only: the trained weights are still valid data, the user decides whether to retrain
        if reason := self._get_stale_reason(metadata):
            self.logger.warning(
                f"'{self.name}' saved model is stale: {reason}; "
                + "retrain and save() it if the change affects the model"
            )
        self._restore_state(self._decode(data))
        # re-encoded, not the file's bytes: e.g. joblib doesn't reproduce an sklearn model's bytes after a load
        self._last_weights_sha256 = self._weights_sha256()
        self._model_sha256 = hashlib.sha256(data).hexdigest()
        self._trained_on = list(metadata.trained_on) if metadata else []

    def _restore_checkpoint_state(
        self, state: Any, metadata: ModelArtifactMetadata | None
    ) -> None:
        """Restores a checkpoint's model state and training history; a checkpoint's weights are no saved model."""
        self._restore_state(state)
        self._last_weights_sha256 = self._weights_sha256()
        self._model_sha256 = None
        self._trained_on = list(metadata.trained_on) if metadata else []

    @property
    def trained_on(self) -> list[TrainedOn]:
        """What the saved model was trained on, oldest first, one entry per training on a split, e.g. its split part and time intervals.

        More than one entry if a loaded model was trained again (incremental training), see BacktestModelMixin.save().
        Read from the model artifact's stamp by load(), set before each save in backtesting,
        see BacktestModelMixin._resolve_trained_on_for_save(), and stamped on the model and checkpoint artifacts.
        Empty if the model hasn't been loaded or saved.
        """
        return self._trained_on

    # -------Methods for backtesting only, defined only for better type hinting-------
    def reset(self) -> None:
        """Restores the model to its initial weights with a fresh training history, see BacktestModelMixin.reset()."""
        raise self._backtest_only_error("reset()")

    def save(self) -> None:
        """Persists the trained model, see BacktestModelMixin.save()."""
        raise self._backtest_only_error("save()")

    def save_checkpoint(self, checkpoint: dict[str, Any], step: int) -> None:
        """Persists a training checkpoint, see BacktestModelMixin.save_checkpoint()."""
        raise self._backtest_only_error("save_checkpoint()")

    def load_checkpoint(
        self,
        step: int | None = None,
        *,
        artifact_path: str | Path | None = None,
        weights_only: bool = True,
    ) -> dict[str, Any]:
        """Reads back a training checkpoint, see BacktestModelMixin.load_checkpoint()."""
        raise self._backtest_only_error("load_checkpoint()")

    def _backtest_only_error(
        self, method: str, reason: str | None = None
    ) -> RuntimeError:
        default_reason = (
            "models are trained there, where what they are trained on is recorded; "
            + "other engines only load them"
        )
        return RuntimeError(
            f"'{self.name}'.{method} is only available in backtesting: {reason or default_reason}"
        )
