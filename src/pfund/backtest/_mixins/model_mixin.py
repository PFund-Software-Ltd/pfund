from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast, override

if TYPE_CHECKING:
    from pfund._pfeed_source.component.data_handler import ModelArtifactMetadata
    from pfund.components.models.model_base import BaseModel

import datetime
import hashlib
from pathlib import Path

from pydantic import BaseModel as PydanticModel

from pfund.backtest._mixins.backtest_mixin import BacktestMixin
from pfund.backtest.cv.dataset_splits import DatasetSplits, FoldNum
from pfund.backtest.cv.recipe import SplitRecipe
from pfund.enums import ArtifactType


class TrainedOn(PydanticModel):
    """The rows a model was trained on, stamped on its model and checkpoint artifacts, enough to rebuild them.

    The engine's data range alone doesn't say it: a model trained on the train set of
    T1-T100 only saw e.g. T1-T70, see BacktestModelMixin._get_trained_on().
    The data range and the split recipe rebuild the split, see build_dataset_splits(),
    part and fold pick the rows in it, intervals is a snapshot of those rows.
    """

    # the data selection the rows came from, i.e. the model's data=<data_sha256> dir
    data_sha256: str
    # the engine's data range the split was cut over, data_end inclusive
    data_start: datetime.date
    data_end: datetime.date
    # how the data range was split
    split_recipe: SplitRecipe
    # the split part in use, set by engine.use_split() or the default 100% train
    part: Literal["train", "trainval"]
    # the cross-validation fold, None under holdout
    fold: FoldNum | None = None
    # [start, end) of each contiguous run of the rows, a cross-validation fold may have gaps.
    # derivable from the fields above, stored as what the split code produced when the model was trained
    intervals: list[tuple[datetime.datetime, datetime.datetime]]

    def build_dataset_splits(self) -> DatasetSplits:
        """Rebuilds the split the model was trained under, e.g. to find the val set of its fold."""
        return DatasetSplits(
            self.split_recipe, data_start=self.data_start, data_end=self.data_end
        )

    def __str__(self) -> str:
        # e.g. "train set (fold 2) on a 1d grid, [2026-07-01 00:00:00, 2026-07-05 00:00:00)"
        fold = f" (fold {self.fold})" if self.fold is not None else ""
        intervals = ", ".join(f"[{start}, {end})" for start, end in self.intervals)
        return f"{self.part} set{fold} on a {self.split_recipe.split_resolution} grid, {intervals}"


class BacktestModelMixin(BacktestMixin):
    """Backtest behavior specific to models, including training provenance and checkpoints.

    Adopted onto a model via ``BacktestModelMixin._adopt(model)``.
    """

    @override
    def _materialize(self):
        # Child models may need their weights to generate signals during build.
        if not self._is_backtestee:
            try:
                cast("BaseModel", self).load()
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"No trained model found for model '{self.name}'. "
                ) from None
        super()._materialize()

    def save(self) -> None:
        """Persists the trained model, stamped with what it was trained on, see _get_trained_on().

        A loaded model trained again (incremental training) is stamped with the loaded model's trained_on
        followed by the current split. Saved with its weights unchanged, e.g. under another data selection,
        it keeps the loaded trained_on: it wasn't trained on the current split.
        """
        model = cast("BaseModel", self)
        artifact = model._encode()
        loaded = model._loaded
        loaded_trained_on = list(loaded.trained_on) if loaded else []
        is_untrained_since_load = (
            loaded is not None and loaded.sha256 == hashlib.sha256(artifact).hexdigest()
        )
        if is_untrained_since_load:
            self._trained_on = loaded_trained_on
        else:
            # raises if what the model was trained on is unknown, before anything is written
            self._trained_on = [*loaded_trained_on, self._get_trained_on()]
        self._feed.save_artifact(model, ArtifactType.model, artifact=artifact)

    def _get_trained_on(self) -> TrainedOn:
        """What the model was trained on (BaseModel.trained_on), from the split set by engine.use_split(),
        set before it's stamped on a model or checkpoint artifact.

        pfund doesn't see what fit() receives, so with dataset_splits beyond 100% train on the engine,
        the model must be trained and saved under engine.use_split(), with engine.apply_split() for its target etc.
        With 100% train (the default), the train set is in use without use_split().

        Raises:
            RuntimeError: no split is in use.
            ValueError: the split in use is the val or test set.
        """
        dataset_splits = self.dataset_splits
        part, fold = self.active_split
        if part in ("val", "test"):
            raise ValueError(
                f"'{self.name}' is saved under engine.use_split({part!r}), "
                + f"a model must not be trained on the {part} set, use 'train' or 'trainval'"
            )
        context = self.context
        assert context.data_start is not None and context.data_end is not None
        return TrainedOn(
            data_sha256=self._data_sha256,
            data_start=context.data_start,
            data_end=context.data_end,
            split_recipe=dataset_splits.recipe,
            part=part,
            fold=fold,
            intervals=dataset_splits.intervals(part, fold),
        )

    def load_checkpoint(
        self,
        step: int | None = None,
        *,
        artifact_path: str | Path | None = None,
        weights_only: bool = True,
    ) -> dict[str, Any]:
        """Read back the checkpoint written by save_checkpoint(). Returns the user's
        own dict (weights, optimizer, epoch, ...) so they can resume their loop.

        Args:
            step: the step the checkpoint was saved at, under the current data selection.
            artifact_path: the checkpoint file to load instead, e.g. one of another data selection, its step is
                read from its step= dir. An absolute path, or one relative to the component's dir, see BaseModel.load(),
                e.g. "data=<data_sha256>/checkpoints/step=10/checkpoint.pth".
            weights_only: load with a restricted unpickler that can't run code, see
                PyTorchModel._decode_checkpoint(). Set False only for a trusted checkpoint
                holding objects it rejects.

        Raises:
            FileNotFoundError: no checkpoint is stored at the step or path, with its full path.
        """
        if not hasattr(self, "_decode_checkpoint"):
            raise NotImplementedError(
                "load_checkpoint is not implemented for this model"
            )
        if artifact_path is not None:
            # e.g. .../checkpoints/step=10/checkpoint.pth, the layout itself is validated when it's read
            step_dir = Path(artifact_path).parent.name
            path_step = step_dir.removeprefix("step=")
            if path_step == step_dir or not path_step.isdigit():
                raise ValueError(
                    f"{artifact_path} is not a checkpoint file, expected .../step=<step>/<file name>"
                )
            if step is not None and step != int(path_step):
                raise ValueError(
                    f"step={step} doesn't match the checkpoint at {artifact_path}, pass only one of them"
                )
            step = int(path_step)
        elif step is None:
            raise ValueError("pass the checkpoint's step or its artifact_path")
        model = cast("BaseModel", self)
        data, metadata = self._feed.load_artifact(
            model,
            ArtifactType.checkpoint,
            checkpoint_step=step,
            artifact_path=artifact_path,
            include_metadata=True,
        )
        if not isinstance(data, bytes):
            raise TypeError(
                f"checkpoint for '{self.name}' at step {step} returned "
                + f"{type(data).__name__}, expected bytes"
            )
        metadata = cast("ModelArtifactMetadata | None", metadata)
        # warn only, like BaseModel.load(): the user decides whether to resume from it
        if reason := self._get_stale_reason(metadata):
            self.logger.warning(
                f"'{self.name}' checkpoint at step {step} is stale: {reason}"
            )
        return cast("Any", self)._decode_checkpoint(data, weights_only=weights_only)

    def save_checkpoint(self, checkpoint: dict[str, Any], step: int) -> None:
        """Persist a training checkpoint the user built (weights, optimizer, epoch,
        ... — their dict, their content). Written under the same model storage as
        save(), but keyed by `step` so checkpoints coexist without clobbering the
        final model or each other.
        """
        if not hasattr(self, "_encode_checkpoint"):
            raise NotImplementedError(
                "save_checkpoint is not implemented for this model"
            )
        model = cast("BaseModel", self)
        # a checkpoint is saved while training on the current split, after what a loaded model was trained on
        loaded_trained_on = model._loaded.trained_on if model._loaded else ()
        self._trained_on = [*loaded_trained_on, self._get_trained_on()]
        self._feed.save_artifact(
            model,
            ArtifactType.checkpoint,
            checkpoint_step=step,
            # _encode_checkpoint is optional, defined only by models that support checkpoints (e.g. PyTorchModel)
            artifact=cast("Any", self)._encode_checkpoint(checkpoint),
        )
