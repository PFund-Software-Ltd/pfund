from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Self, cast, override

if TYPE_CHECKING:
    from pfund._pfeed_source.component.data_handler import ModelArtifactMetadata
    from pfund.backtest.cv.dataset_splits import SplitPart
    from pfund.components.models.model_base import BaseModel, Prediction

import datetime
import hashlib
import os
import warnings
from pathlib import Path

from pydantic import BaseModel as PydanticModel, ConfigDict, model_validator

from pfund.backtest._mixins.backtest_mixin import BacktestMixin
from pfund.backtest.cv.dataset_splits import DatasetSplits, FoldNum
from pfund.backtest.cv.recipe import SplitRecipe
from pfund.enums import ArtifactType
from pfund.errors import InSampleWarning


class TrainedOn(PydanticModel):
    """The rows a model was trained on, stamped on its model and checkpoint artifacts, enough to rebuild them.

    The engine's data range alone doesn't say it: a model trained on the train set of
    T1-T100 only saw e.g. T1-T70, see BacktestModelMixin._get_trained_on().
    The data range and the split recipe rebuild the split, see build_dataset_splits(),
    part and fold pick the rows in it, intervals is a snapshot of those rows.
    """

    model_config = ConfigDict(frozen=True)

    # the engine's data range the split was cut over, data_end inclusive
    data_start: datetime.date
    data_end: datetime.date
    # how the data range was split
    split_recipe: SplitRecipe
    # the split part in use, set by engine.use_split() or the default 100% train
    part: Literal["train", "trainval"]
    # the fold of a train set, 0 under holdout (its only fold), None for trainval, see DatasetSplits.normalize_split()
    fold: FoldNum | None = None
    # [start, end) of each contiguous run of the rows, a cross-validation fold may have gaps.
    # derivable from the fields above, stored as what the split code produced when the model was trained
    intervals: tuple[tuple[datetime.datetime, datetime.datetime], ...]

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.data_start > self.data_end:
            raise ValueError(
                f"data_start ({self.data_start}) must be <= data_end ({self.data_end})"
            )
        if self.part == "trainval" and self.fold is not None:
            raise ValueError(f"'trainval' takes no fold, got fold={self.fold}")
        if self.part == "train" and (self.fold is None or self.fold < 0):
            raise ValueError(
                f"'train' requires a non-negative fold, got fold={self.fold}"
            )
        for start, end in self.intervals:
            if start >= end:
                raise ValueError(
                    f"interval start ({start}) must be < end ({end})"
                )
        return self

    def build_dataset_splits(self) -> DatasetSplits:
        """Rebuilds the split the model was trained under, e.g. to find the val set of its fold."""
        return DatasetSplits(
            self.split_recipe, data_start=self.data_start, data_end=self.data_end
        )

    def __str__(self) -> str:
        # e.g. "train set (fold 2) [2026-07-01 00:00:00, 2026-07-05 00:00:00) of data range [2026-07-01 00:00:00, 2026-07-08 00:00:00), split on a 1d grid"
        show_fold = self.fold is not None and not self.split_recipe.is_holdout
        fold = f" (fold {self.fold})" if show_fold else ""
        intervals = ", ".join(f"[{start}, {end})" for start, end in self.intervals)
        data_start = datetime.datetime.combine(self.data_start, datetime.time())
        data_end = datetime.datetime.combine(
            self.data_end, datetime.time()
        ) + datetime.timedelta(days=1)
        return (
            f"{self.part} set{fold} {intervals} "
            + f"of data range [{data_start}, {data_end}), split on a {self.split_recipe.split_resolution} grid"
        )


class BacktestModelMixin(BacktestMixin):
    """Backtest behavior specific to models, including training provenance and checkpoints.

    Adopted onto a model via ``BacktestModelMixin._adopt(model)``.
    """

    @override
    def _materialize(self):
        # Child models may need their weights to generate signals during build.
        if not self._is_backtestee:
            cast("BaseModel", self)._auto_load()
        super()._materialize()

    @override
    def update_df(self, data: Prediction) -> None:  # ty: ignore[incompatible-method-override]
        """Sets the trading df to X + the signals converted from predict()'s output, see BaseModel.to_signals().

        pred = model.predict(model.X)
        model.update_df(pred)
        """
        super().update_df(data)

    def load(
        self,
        artifact_path: str | Path | None = None,
        *,
        split: SplitPart | tuple[SplitPart, FoldNum | None] | None = None,
    ) -> None:
        """Loads the saved model, see BaseModel.load(), and warns if the split in use overlaps what it was trained on.

        Without artifact_path or split, loads the model trained for the split in use, see _find_trained_model().

        Args:
            artifact_path: the model file to load, see BaseModel.load().
            split: the split the model was saved under, of the current data setup, instead of its artifact_path,
                e.g. "trainval", ("train", 2), or "train" under holdout (fold 0).
        """
        if split is not None:
            if artifact_path is not None:
                raise ValueError("pass only one of artifact_path and split")
            part, fold = (split, None) if isinstance(split, str) else split
            part, fold = self.dataset_splits.normalize_split(part, fold)
            if part not in ("train", "trainval"):
                raise ValueError(
                    f"a model is only saved under 'train' or 'trainval', got split={split!r}"
                )
            num_folds = self.dataset_splits.num_folds
            is_valid_fold = (
                fold is None if part == "trainval" else fold in range(num_folds)
            )
            if not is_valid_fold:
                expected = (
                    "no fold" if part == "trainval" else f"a fold in 0..{num_folds - 1}"
                )
                raise ValueError(f"{part!r} takes {expected}, got split={split!r}")
            artifact_path = self._get_model_path((part, fold))
        # like X (see BacktestMixin.get_df()), not during build: child models are loaded there before any split can be chosen
        is_loading_without_split_after_built = (
            artifact_path is None
            and self._is_built
            and self.context._active_split is None
        )
        if is_loading_without_split_after_built:
            raise RuntimeError(
                f"{self.name}.load() needs a dataset split, call engine.use_split() first, "
                + "or pass model.load(split=...) or model.load(artifact_path=...)"
            )
        if artifact_path is None and self.context._active_split is not None:
            artifact_path = self._find_trained_model(self.context._active_split)
        cast("BaseModel", super()).load(artifact_path)
        self._use_artifact(ArtifactType.model, artifact_path)
        self._warn_if_in_sample(self.context._active_split)

    def _get_model_path(self, split: tuple[SplitPart, FoldNum | None]) -> Path:
        """Where the model saved under `split` of the current data setup is stored, whether or not it exists."""
        current_path = self._get_artifact_location(ArtifactType.model)
        # the model of another split differs only by its split path
        component_dir = current_path.parents[len(self._get_split_relative_path().parts)]
        return component_dir / self._get_split_relative_path(split) / current_path.name

    def _find_trained_model(self, split: tuple[SplitPart, FoldNum | None]) -> Path:
        """The saved model to load under `split`, a model that never saw its rows unless it's a train set.

        A model is only saved under train or trainval (see save()), so pfund checks those splits' dirs:
        - test: trainval, otherwise train under holdout (both out-of-sample, trainval is the refit)
        - val of fold k: train of fold k
        - train of fold k / trainval: the same split, e.g. to resume training

        Raises:
            FileNotFoundError: if none of them is saved, listing the models trained under the current data setup.
        """
        part, fold = split
        loadable_splits: list[tuple[SplitPart, FoldNum | None]]
        if part == "test":
            loadable_splits = [("trainval", None)]
            if self.dataset_splits.is_holdout:
                loadable_splits.append(("train", 0))
        elif part == "val":
            loadable_splits = [("train", fold)]
        else:
            loadable_splits = [split]
        for loadable_split in loadable_splits:
            if (model_path := self._get_model_path(loadable_split)).exists():
                return model_path

        def _format(split: tuple[SplitPart, FoldNum | None]) -> str:
            part, fold = split
            return repr(part) if fold is None else f"{part!r} (fold {fold})"

        saveable_splits: list[tuple[SplitPart, FoldNum | None]] = [
            *(("train", k) for k in range(self.dataset_splits.num_folds)),
            ("trainval", None),
        ]
        trained_splits = [
            saveable_split
            for saveable_split in saveable_splits
            if self._get_model_path(saveable_split).exists()
        ]
        trained = (
            "found models trained on " + ", ".join(map(_format, trained_splits))
            if trained_splits
            else "found no trained model under the current data setup (data range, dataset_splits, declared data), "
            + "if it changed since training, find the model with `pfund model list`"
        )
        raise FileNotFoundError(
            f"'{self.name}' under engine.use_split({_format(split)}) loads a model trained on "
            + " or ".join(map(_format, loadable_splits))
            + f", none is saved; {trained}, or pass model.load(split=...) or model.load(artifact_path=...)"
        )

    @override
    def _use_split(self, part: SplitPart, fold: FoldNum | None = None) -> None:
        super()._use_split(part, fold)
        self._warn_if_in_sample((part, fold))

    def _warn_if_in_sample(
        self, split: tuple[SplitPart, FoldNum | None] | None
    ) -> None:
        """Warns if the split's intervals overlap the loaded model's trained_on intervals, i.e. its signals there are in-sample.

        Not if the split is exactly the model's last trained_on entry (same data, recipe, part, fold),
        i.e. its training continues, e.g. resumed from a checkpoint.
        Checked when a model is loaded and when a split is used, either can come first.
        """
        model_metadata = cast("BaseModel", self)._model_metadata
        if split is None or model_metadata is None or not model_metadata.trained_on:
            return
        part, fold = split
        # the split is exactly what the model was last trained on, i.e. training continues, e.g. from a checkpoint
        is_resumed_training = part in (
            "train",
            "trainval",
        ) and model_metadata.trained_on[-1] == self._build_trained_on(part, fold)
        if is_resumed_training:
            return
        # the trained_on entries' intervals merged, i.e. every time range the model has seen
        seen: list[tuple[datetime.datetime, datetime.datetime]] = []
        for start, end in sorted(
            interval
            for entry in model_metadata.trained_on
            for interval in entry.intervals
        ):
            if seen and start <= seen[-1][1]:
                seen[-1] = (seen[-1][0], max(seen[-1][1], end))
            else:
                seen.append((start, end))
        overlaps = [
            (max(seen_start, start), min(seen_end, end))
            for seen_start, seen_end in seen
            for start, end in self.dataset_splits.intervals(part, fold)
            if max(seen_start, start) < min(seen_end, end)
        ]
        if not overlaps:
            return
        import pfund_kit

        import pfund

        in_fold = "" if fold is None else f" (fold {fold})"
        intervals = ", ".join(f"[{start}, {end})" for start, end in overlaps)
        warnings.warn(
            f"'{self.name}' was trained on rows of the {part!r} set{in_fold}: {intervals}, "
            + "its signals there are in-sample",
            InSampleWarning,
            # point at the user's code, past pfund's frames
            skip_file_prefixes=(
                os.path.dirname(pfund.__file__),
                os.path.dirname(pfund_kit.__file__),
            ),
        )

    def save(self) -> None:
        """Persists the trained model, stamped with what it was trained on, see _get_trained_on().

        A loaded model trained again (incremental training) is stamped with the loaded model's trained_on
        followed by the current split, unless it's the loaded one's last, e.g. resumed from a checkpoint.
        Saved with its weights unchanged, e.g. under another data selection,
        it keeps the loaded trained_on: it wasn't trained on the current split.
        """
        # raises if what the model was trained on is unknown, before anything is written
        self._trained_on = self._get_trained_on()
        model = cast("BaseModel", self)
        self._feed.save_artifact(model, ArtifactType.model, artifact=model._encode())
        self._log_artifact(ArtifactType.model)

    def _is_untrained_since_load(self, artifact: bytes) -> bool:
        """Whether the model's weights (`artifact`, its _encode()) are the loaded model's or checkpoint's, i.e. not trained since."""
        model_metadata = cast("BaseModel", self)._model_metadata
        return (
            model_metadata is not None
            and model_metadata.sha256 == hashlib.sha256(artifact).hexdigest()
        )

    def _get_trained_on(self) -> list[TrainedOn]:
        """What the model was trained on (BaseModel.trained_on), set before it's stamped on a model or checkpoint artifact:
        what a loaded model was trained on, followed by the split set by engine.use_split(),
        unless it's already the last, e.g. a resumed checkpoint's.
        Untrained since a load, e.g. saved under another data selection, it's only the loaded model's.

        pfund doesn't see what fit() receives, so with dataset_splits beyond 100% train on the engine,
        the model must be trained and saved under engine.use_split(), with model.apply_split() for its target etc.
        With 100% train (the default), the train set is in use without use_split().

        Raises:
            RuntimeError: no split is in use.
            ValueError: the split in use is the val or test set.
        """
        model = cast("BaseModel", self)
        trained_on = (
            list(model._model_metadata.trained_on) if model._model_metadata else []
        )
        if self._is_untrained_since_load(model._encode()):
            return trained_on
        part, fold = self.active_split
        if part in ("val", "test"):
            raise ValueError(
                f"cannot save '{self.name}' under engine.use_split({part!r}): "
                + f"a model must not be trained on the {part} set, use 'train' or 'trainval'"
            )
        current = self._build_trained_on(part, fold)
        is_same_as_last = bool(trained_on) and trained_on[-1] == current
        return trained_on if is_same_as_last else [*trained_on, current]

    def _build_trained_on(
        self, part: Literal["train", "trainval"], fold: FoldNum | None
    ) -> TrainedOn:
        """The TrainedOn entry of training on `part` (and `fold`) of the engine's current data range and split recipe."""
        dataset_splits = self.dataset_splits
        context = self.context
        assert context.data_start is not None and context.data_end is not None
        return TrainedOn(
            data_start=context.data_start,
            data_end=context.data_end,
            split_recipe=dataset_splits.recipe,
            part=part,
            fold=fold,
            intervals=tuple(dataset_splits.intervals(part, fold)),
        )

    def load_checkpoint(
        self,
        step: int | None = None,
        *,
        artifact_path: str | Path | None = None,
        weights_only: bool = True,
    ) -> dict[str, Any]:
        """Read back the checkpoint written by save_checkpoint(): restores the model's weights,
        returns the rest of the user's dict (optimizer, epoch, ...) so they can resume their loop.

        Args:
            step: the step the checkpoint was saved at, under the current split.
            artifact_path: the checkpoint file to load instead, e.g. one of another data selection, its step is
                read from its step= dir. An absolute path, or one relative to the component's dir, see BaseModel.load(),
                e.g. "split=721_1d/train/checkpoints/step=10/checkpoint.pth".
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
        self._use_artifact(ArtifactType.checkpoint, artifact_path, checkpoint_step=step)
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
        checkpoint = cast("Any", self)._decode_checkpoint(
            data, weights_only=weights_only
        )
        # like BaseModel.load(): the model's state goes into the model (load_state_dict copies it onto its device),
        # the user gets the rest, and a save() continues from the checkpoint's trained_on
        model._restore_state(checkpoint.pop(model._checkpoint_model_key))
        from pfund.components.models.model_base import LoadedModelMetadata

        model._model_metadata = LoadedModelMetadata(
            sha256=hashlib.sha256(model._encode()).hexdigest(),
            trained_on=tuple(metadata.trained_on) if metadata else (),
        )
        model._trained_on = list(model._model_metadata.trained_on)
        self._warn_if_in_sample(self.context._active_split)
        return checkpoint

    def save_checkpoint(self, checkpoint: dict[str, Any], step: int) -> None:
        """Persist a training checkpoint: the model's weights, saved by pfund, plus the user's dict
        (optimizer, epoch, ... — their content, without the weights). Written under the same model storage as
        save(), but keyed by `step` so checkpoints coexist without clobbering the
        final model or each other.
        """
        if not hasattr(self, "_encode_checkpoint"):
            raise NotImplementedError(
                "save_checkpoint is not implemented for this model"
            )
        model = cast("BaseModel", self)
        # a checkpoint is saved while training on the current split, after what a loaded model was trained on
        self._trained_on = self._get_trained_on()
        self._feed.save_artifact(
            model,
            ArtifactType.checkpoint,
            checkpoint_step=step,
            # _encode_checkpoint is optional, defined only by models that support checkpoints (e.g. PyTorchModel)
            artifact=cast("Any", self)._encode_checkpoint(checkpoint),
        )
        self._log_artifact(ArtifactType.checkpoint, checkpoint_step=step)
