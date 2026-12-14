from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast, override

if TYPE_CHECKING:
    import datetime

    from pfund._pfeed_source.component.data_handler import ModelArtifactMetadata
    from pfund.backtest.cv.dataset_splits import FoldNum, SplitPart
    from pfund.components.models.model_base import BaseModel, Prediction
    from pfund.typing import Component

import os
import warnings
from pathlib import Path

from pfund.backtest._mixins.backtest_mixin import BacktestMixin
from pfund.backtest.cv.dataset_splits import TrainedOn
from pfund.enums import ArtifactType, BacktestMode
from pfund.errors import InSampleWarning


class BacktestModelMixin(BacktestMixin):
    """Backtest behavior specific to models, including training provenance and checkpoints.

    Adopted onto a model via ``BacktestModelMixin._adopt(model)``.
    """

    @override
    def _init_backtest_state(self) -> None:
        super()._init_backtest_state()
        # the weights when added as a backtestee, restored by reset(); None for child models or lazy torch modules
        self._initial_weights: bytes | None = None
        # True when the current weights were loaded via artifact_path from another run (allows incremental training)
        self._loaded_from_other_run: bool = False

    @override
    def set_as_backtestee(self) -> None:
        super().set_as_backtestee()
        self._initial_weights = cast("BaseModel", self)._get_initial_weights()

    def _reset_weight_state(self) -> None:
        cast("BaseModel", super())._reset_weight_state()
        self._loaded_from_other_run = False

    def reset(self) -> None:
        """Puts a backtestee model back to its weights when added, with no training history (trained_on).

        Call it to train from scratch, e.g. per cross-validation fold: without it, a save() after training
        on another split of the same run raises.
        Unlike torch's reset_parameters(), the weights aren't re-randomized, they're the same as when added.
        A torch module's weights are restored in place, so references to it (e.g. an optimizer) stay valid,
        though an optimizer's own state (e.g. momentum) isn't reset.
        Until it's trained and saved again, the model counts as not loaded, predict() raises.

        Raises:
            RuntimeError: the model is not a top-level backtestee, or its weights couldn't be encoded
                when added (e.g. a lazy torch module).
        """
        if not self._is_backtestee:
            raise RuntimeError(
                f"cannot reset '{self.name}': only a top-level model added via engine.add_model() can be reset"
            )
        if self._initial_weights is None:
            raise RuntimeError(
                f"cannot reset '{self.name}': its weights weren't initialized when it was added (e.g. a lazy torch module), "
                + "set a fresh model instead, model.model = ..."
            )
        model = cast("BaseModel", self)
        model._restore_state(model._decode(self._initial_weights))
        # after _restore_state(): an sklearn model is restored through the model setter, which clears state too
        self._reset_weight_state()

    @override
    def _materialize(self):
        # Child models may need their weights to generate signals during build.
        if not self._is_backtestee:
            model = cast("BaseModel", self)
            model._auto_load()
            # before its saved trading df is reused: without a loaded model, the df can't be checked
            # against the saved model, its signals may be another model's, see DataFrameMixin._get_trading_df_stale_reason()
            if self.backtest_mode == BacktestMode.VECTORIZED:
                model._assert_loaded()
        super()._materialize()

    def _assert_loaded(self) -> None:
        # event-driven: a child whose signals are reused never calls predict(), see BacktestMixin.step()
        # NOTE: not in vectorized, reuse_signals (default True) is event-driven only, there predict() runs in every recompute
        is_signals_reused = (
            self.backtest_mode == BacktestMode.EVENT_DRIVEN
            and self._reuse_child_component_signals
        )
        if not is_signals_reused:
            cast("BaseModel", super())._assert_loaded()

    def _assert_loadable(self) -> None:
        # the backtestee is built without weights and has no load= to pass, it is loaded after engine.run()
        is_backtestee_before_build = self._is_backtestee and self.store._blob_io is None
        if is_backtestee_before_build:
            raise RuntimeError(
                f"'{self.name}' can't be loaded before engine.run(): call model.load() after engine.run()"
            )
        cast("BaseModel", super())._assert_loadable()

    @override
    def _compute_signals_on_the_fly(self, reason: str):
        # before predict() runs on untrained weights and its signals are saved
        cast("BaseModel", self)._assert_loaded()
        super()._compute_signals_on_the_fly(reason=reason)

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

        Without artifact_path or split, loads the model trained for the split in use, see _find_trained_split().
        A model picked by split, or for the split in use, must have been trained on exactly that split
        of the current data setup, see _load_from_slot().

        Args:
            artifact_path: the model file to load, see BaseModel.load().
            split: the split the model was saved under, of the current data setup, instead of its artifact_path,
                e.g. "trainval", ("train", 2), or "train" under holdout (fold 0).
        """
        # before the split checks below, whose errors assume the model is being built
        cast("BaseModel", self)._assert_loadable()
        # the split dir pfund picks the model from, None for an explicit artifact_path
        slot: tuple[SplitPart, FoldNum | None] | None = None
        if split is not None:
            if artifact_path is not None:
                raise ValueError("pass only one of artifact_path and split")
            slot = self._resolve_model_split(split)
            artifact_path = self._get_model_path(slot)
        is_loading_without_split = (
            artifact_path is None and self.context._active_split is None
        )
        if is_loading_without_split:
            # during build, e.g. a child model's auto-load: no split can be in use yet, and pfund can't pick
            # train or trainval for the user, the wrong one leaks val/test rows into the parent's features
            if not self._is_built:
                example_path = (
                    self._get_split_relative_path(("trainval", None))
                    / self._get_artifact_location(ArtifactType.model).name
                )
                raise RuntimeError(
                    f"'{self.name}' is loaded during build under dataset_splits "
                    + f"'{self.dataset_splits.recipe.label}', before any split is in use: "
                    + "pass load=<artifact_path> when adding it, "
                    + f'e.g. load="{example_path.as_posix()}"'
                )
            raise RuntimeError(
                f"{self.name}.load() needs a dataset split, call engine.use_split() first, "
                + "or pass model.load(split=...) or model.load(artifact_path=...)"
            )
        if artifact_path is None:
            slot = self._find_trained_split(self.context.active_split)
            artifact_path = self._get_model_path(slot)
        if slot is None:
            # an explicit artifact_path is the user's choice, e.g. a model trained on another data range
            cast("BaseModel", super()).load(artifact_path)
            self._loaded_from_other_run = self._is_artifact_from_other_run(
                ArtifactType.model, artifact_path
            )
        else:
            self._load_from_slot(slot, artifact_path)
            self._loaded_from_other_run = False
        self._use_artifact(ArtifactType.model, artifact_path)
        self._warn_if_in_sample(self.context._active_split)

    def _is_artifact_from_other_run(
        self,
        artifact_type: ArtifactType,
        artifact_path: str | Path | None,
        checkpoint_step: int | None = None,
    ) -> bool:
        """True if `artifact_path` points to a bytes artifact written by another (env, project, run) than this run."""
        if artifact_path is None or self.store._blob_io is None:
            return False
        producer = self._get_artifact_producer(
            artifact_type, artifact_path, checkpoint_step
        )
        current = self._feed.create_data_model(
            cast("Component", self), artifact_type, checkpoint_step=checkpoint_step
        )
        return (producer["env"], producer["project"], producer["run"]) != (
            str(current.env),
            current.project,
            current.run,
        )

    def _resolve_model_split(
        self, split: SplitPart | tuple[SplitPart, FoldNum | None]
    ) -> tuple[SplitPart, FoldNum | None]:
        """Normalizes and validates a `split=` arg for loading a saved model ('train' or 'trainval')."""
        part, fold = (split, None) if isinstance(split, str) else split
        part, fold = self.dataset_splits.normalize_split(part, fold)
        if part not in ("train", "trainval"):
            raise ValueError(
                f"a model is only saved under 'train' or 'trainval', got split={split!r}"
            )
        num_folds = self.dataset_splits.num_folds
        is_valid_fold = fold is None if part == "trainval" else fold in range(num_folds)
        if not is_valid_fold:
            expected = (
                "no fold" if part == "trainval" else f"a fold in 0..{num_folds - 1}"
            )
            raise ValueError(f"{part!r} takes {expected}, got split={split!r}")
        return part, fold

    def _format_split(self, split: tuple[SplitPart, FoldNum | None]) -> str:
        """Formats a split for user-facing messages, hiding fold 0 under holdout."""
        part, fold = split
        show_fold = fold is not None and not self.dataset_splits.is_holdout
        return f"{part!r} (fold {fold})" if show_fold else repr(part)

    def _get_model_path(self, split: tuple[SplitPart, FoldNum | None]) -> Path:
        """Where the model saved under `split` of the current data setup is stored, whether or not it exists."""
        current_path = self._get_artifact_location(ArtifactType.model)
        # the model of another split differs only by its split path
        component_dir = current_path.parents[len(self._get_split_relative_path().parts)]
        return component_dir / self._get_split_relative_path(split) / current_path.name

    def _assert_slot_trained_on(
        self,
        slot: tuple[SplitPart, FoldNum | None],
        artifact_path: str | Path,
        metadata: ModelArtifactMetadata | None,
        *,
        artifact_kind: Literal["model", "checkpoint"] = "model",
    ) -> None:
        """Checks that the artifact saved under `slot` was last trained on that split of the current data setup.

        A split dir doesn't name the data range, e.g. split=721_1d/train holds the artifact of whichever range
        saved it last, like the trading df's table, see DataFrameMixin.load_df(). Checked before weights are restored.

        Raises:
            RuntimeError: the saved artifact was trained on something else, e.g. the same split of another data range.
        """
        trained_on = list(metadata.trained_on) if metadata else []
        part, fold = slot
        # a model/checkpoint is only saved under train or trainval, see save()/save_checkpoint()
        assert part in ("train", "trainval"), (
            f"no {artifact_kind} is saved under {part!r}"
        )
        expected = TrainedOn.from_dataset_splits(self.dataset_splits, part, fold)
        is_default_run = self.context.mtflow_run is None
        is_match = (
            trained_on == [expected]
            if is_default_run
            else bool(trained_on) and trained_on[-1] == expected
        )
        if not is_match:
            loader = (
                "model.load(artifact_path=...)"
                if artifact_kind == "model"
                else "model.load_checkpoint(artifact_path=...)"
            )
            raise RuntimeError(
                f"'{self.name}' saved {artifact_kind} at {artifact_path} is stale: it was trained on {trained_on}, "
                + f"not on {expected} of the current data setup, e.g. it was saved under another data range; "
                + f"retrain and save it, or pass {loader} to use it anyway"
            )

    def _assert_slot_valid(
        self,
        slot: tuple[SplitPart, FoldNum | None],
        artifact_path: str | Path,
        metadata: ModelArtifactMetadata | None,
        *,
        artifact_kind: Literal["model", "checkpoint"] = "model",
    ) -> None:
        """Checks a slot-loaded model or checkpoint before restoring weights: trained_on and child signals."""
        self._assert_slot_trained_on(
            slot, artifact_path, metadata, artifact_kind=artifact_kind
        )
        cast("BaseModel", self)._assert_child_signals_match(
            metadata, artifact_kind=artifact_kind, artifact_path=artifact_path
        )

    def _load_from_slot(
        self, slot: tuple[SplitPart, FoldNum | None], artifact_path: str | Path
    ) -> None:
        """Loads the model saved under the split dir `slot`, if it was last trained on that split of the current data setup."""
        model = cast("BaseModel", self)
        data, metadata = self._feed.load_artifact(
            model,
            ArtifactType.model,
            artifact_path=artifact_path,
            include_metadata=True,
        )
        metadata = cast("ModelArtifactMetadata | None", metadata)
        self._assert_slot_valid(slot, artifact_path, metadata, artifact_kind="model")
        model._restore_saved_model(data, metadata)

    def _find_trained_split(
        self, split: tuple[SplitPart, FoldNum | None]
    ) -> tuple[SplitPart, FoldNum | None]:
        """The split dir of the saved model to load under `split`, a model that never saw its rows unless it's a train set.

        A model is only saved under train or trainval (see save()), so pfund checks those splits' dirs:
        - test: trainval, otherwise train under holdout (both out-of-sample, trainval is the refit)
        - val of fold k: train of fold k
        - train of fold k / trainval: the same split, e.g. to resume training

        Raises:
            FileNotFoundError: if none of them is saved, listing the models trained in the run under the current dataset_splits.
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
            if self._get_model_path(loadable_split).exists():
                return loadable_split

        saveable_splits: list[tuple[SplitPart, FoldNum | None]] = [
            *(("train", k) for k in range(self.dataset_splits.num_folds)),
            ("trainval", None),
        ]
        trained_splits = [
            saveable_split
            for saveable_split in saveable_splits
            if self._get_model_path(saveable_split).exists()
        ]
        # <run>/models/<name>/<split dirs>/<file>: the model's path depends only on the run, its name and the split
        split_parts = self._get_split_relative_path(split).parts
        split_dir = split_parts[0]
        run_name = self._get_model_path(split).parents[len(split_parts) + 2].name
        trained = (
            "found models trained on "
            + ", ".join(map(self._format_split, trained_splits))
            if trained_splits
            else f"found no trained model in run '{run_name}' under {split_dir}: it was never saved, "
            + "or saved in another run or under other dataset_splits, find it with `pfund model list`"
        )
        raise FileNotFoundError(
            f"'{self.name}' under engine.use_split({self._format_split(split)}) loads a model trained on "
            + " or ".join(map(self._format_split, loadable_splits))
            + f", none is saved; {trained}, or pass model.load(split=...) or model.load(artifact_path=...)"
        )

    @override
    def _use_split(
        self,
        part: SplitPart,
        fold: FoldNum | None = None,
        *,
        _visited: set[int] | None = None,
    ) -> None:
        if _visited is not None and id(self) in _visited:
            return
        super()._use_split(part, fold, _visited=_visited)
        self._warn_if_in_sample((part, fold))

    def _warn_if_in_sample(
        self, split: tuple[SplitPart, FoldNum | None] | None
    ) -> None:
        """Warns if the split's intervals overlap the model's trained_on intervals, i.e. its signals there are in-sample.

        Not if the split is exactly the model's last trained_on entry (same data, recipe, part, fold),
        i.e. its training continues, e.g. resumed from a checkpoint.
        Checked when a model is loaded and when a split is used, either can come first.
        """
        trained_on = cast("BaseModel", self).trained_on
        if split is None or not trained_on:
            return
        part, fold = split
        # the split is exactly what a top-level model was last trained on, i.e. training continues
        # (e.g. from a checkpoint); a child model is never resuming training, its signals are evaluated
        is_resumed_training = (
            self._is_backtestee
            and part in ("train", "trainval")
            and trained_on[-1]
            == TrainedOn.from_dataset_splits(self.dataset_splits, part, fold)
        )
        if is_resumed_training:
            return
        # the trained_on entries' intervals merged, i.e. every time range the model has seen
        seen: list[tuple[datetime.datetime, datetime.datetime]] = []
        for start, end in sorted(
            interval for entry in trained_on for interval in entry.intervals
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

        show_fold = fold is not None and not self.dataset_splits.is_holdout
        in_fold = f" (fold {fold})" if show_fold else ""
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

    def _save_model_artifact(
        self,
        artifact_type: Literal[ArtifactType.model, ArtifactType.checkpoint],
        *,
        checkpoint: dict[str, Any] | None = None,
        checkpoint_step: int | None = None,
    ) -> None:
        """Validates child signals and trained_on, writes the model or checkpoint artifact, and updates weight state."""
        model = cast("BaseModel", self)
        is_model_artifact = artifact_type == ArtifactType.model
        self._assert_child_signals_saved("model" if is_model_artifact else "checkpoint")
        if is_model_artifact:
            artifact = model._encode()
            weights_sha256 = model._weights_sha256(artifact)
        else:
            artifact = None
            weights_sha256 = model._weights_sha256()
        # raises if the split is missing or val/test, before anything is written
        trained_on = self._resolve_trained_on_for_save(weights_sha256=weights_sha256)
        previous_trained_on = model._trained_on
        model._trained_on = trained_on
        try:
            encoded: bytes = (
                artifact
                if artifact is not None
                # _encode_checkpoint is optional, defined only by models that support checkpoints (e.g. PyTorchModel)
                else cast("Any", self)._encode_checkpoint(checkpoint)
            )
            self._feed.save_artifact(
                model,
                artifact_type,
                checkpoint_step=checkpoint_step,
                artifact=encoded,
            )
        except Exception:
            model._trained_on = previous_trained_on
            raise
        model._record_saved_weights(weights_sha256, is_model_artifact=is_model_artifact)
        self._loaded_from_other_run = False
        self._log_artifact(artifact_type, checkpoint_step=checkpoint_step)

    def save(self) -> None:
        """Persists the trained model, stamped with what it was trained on, see _resolve_trained_on_for_save().

        A loaded or previously saved model trained again on the same split, e.g. resumed from a checkpoint,
        keeps its trained_on. Trained again on another split (incremental training) is only allowed across
        mtflow runs (when running under an mtflow run and loaded from another run via artifact_path).
        Saved with its weights unchanged, e.g. under another data selection,
        it keeps its trained_on: it wasn't trained on the current split.
        """
        self._save_model_artifact(ArtifactType.model)

    def _resolve_trained_on_for_save(
        self, *, weights_sha256: str | None = None
    ) -> list[TrainedOn]:
        """What the model was trained on (BaseModel.trained_on), set before it's stamped on a model or checkpoint artifact:
        its existing trained_on, followed by the split set by engine.use_split(),
        unless it's already the last, e.g. a resumed checkpoint's.
        Untrained since the last load or save, e.g. saved under another data selection, it keeps its trained_on.

        pfund doesn't see what fit() receives, so with dataset_splits beyond 100% train on the engine,
        the model must be trained and saved under engine.use_split(), with model.apply_split() for its target etc.
        With 100% train (the default), the train set is in use without use_split().

        Raises:
            RuntimeError: no split is in use; or the model was trained on another split before this one,
                e.g. trained on fold 0 then on fold 1 without reset(), or in default_run, or loaded from
                the same run: incremental training is only allowed across mtflow runs.
            ValueError: the split in use is the val or test set.
        """
        part, fold = self.active_split
        if part in ("val", "test"):
            raise ValueError(
                f"cannot save '{self.name}' under engine.use_split({part!r}): "
                + f"a model must not be trained on the {part} set, use 'train' or 'trainval'"
            )
        model = cast("BaseModel", self)
        trained_on = list(model.trained_on)
        # the weights haven't changed since the last load or save
        if model._has_unchanged_weights(weights_sha256):
            return trained_on
        current = TrainedOn.from_dataset_splits(self.dataset_splits, part, fold)
        if not trained_on:
            return [current]
        if trained_on[-1] == current:
            return trained_on
        is_default_run = self.context.mtflow_run is None
        if is_default_run or not self._loaded_from_other_run:
            reason = (
                "without an mtflow run, a saved model must be trained on its split only"
                if is_default_run
                else "within a run, a saved model must be trained on its split only"
            )
            hint = (
                f"call {self.name}.reset() before training it from scratch"
                if is_default_run
                else f"call {self.name}.reset() before training it from scratch, "
                + "or load a model from another run via artifact_path for incremental training"
            )
            raise RuntimeError(
                f"cannot save '{self.name}' trained on {self._format_split((part, fold))}"
                + f" on top of what it was already trained on ({trained_on[-1]}): "
                + f"{reason}; {hint}"
            )
        return [*trained_on, current]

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
        if artifact_path is None and self.context._active_split is None:
            raise RuntimeError(
                f"{self.name}.load_checkpoint() needs a dataset split, call engine.use_split() first, "
                + "or pass model.load_checkpoint(artifact_path=...)"
            )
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
        if artifact_path is None:
            resolved_path = self._get_artifact_location(
                ArtifactType.checkpoint, checkpoint_step=step
            )
            self._assert_slot_valid(
                self.active_split,
                resolved_path,
                metadata,
                artifact_kind="checkpoint",
            )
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
        model._restore_checkpoint_state(
            checkpoint.pop(model._checkpoint_model_key), metadata
        )
        self._loaded_from_other_run = self._is_artifact_from_other_run(
            ArtifactType.checkpoint, artifact_path, checkpoint_step=step
        )
        self._use_artifact(ArtifactType.checkpoint, artifact_path, checkpoint_step=step)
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
        self._save_model_artifact(
            ArtifactType.checkpoint, checkpoint=checkpoint, checkpoint_step=step
        )
