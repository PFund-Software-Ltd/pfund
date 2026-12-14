from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, assert_never, cast

if TYPE_CHECKING:
    from pfund._pfeed_source.component.data_handler import DatasetArtifactMetadata
    from pfund.components._mixins.component_mixin import ComponentMixin
    from pfund.typing import Component

import hashlib
from functools import cached_property
from pathlib import Path

from pfund_kit.utils.json import stable_dumps

from pfund.enums import ArtifactType


def _normalize_source(source: str) -> str:
    """The class source without what can't change behavior: comments, formatting and docstrings.

    Dumps the source's AST, which keeps no comments, whitespace or line numbers, with every docstring removed.
    Falls back to the raw source if it doesn't parse on its own (e.g. a nested class whose
    multi-line string breaks the dedent), so a change is never missed, only possibly over-reported.
    NOTE: ast.dump()'s output can change across Python versions, so upgrading Python can mark artifacts stale once.
    """
    import ast
    import textwrap

    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return source
    for node in ast.walk(tree):
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # same rule as ast.get_docstring(): a string literal as the first statement of the body
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            node.body = node.body[1:]
    return ast.dump(tree)


class ArtifactMixin:
    """What a component stamps on its artifacts and checks them against.

    Every artifact (trading df, model, checkpoint, source) is stamped with the component's setup and
    source hashes when written, and compared with them on load, see _get_stale_reason().
    """

    def _get_source_classes(self) -> list[type]:
        """The classes whose source is the component's code, hashed by _source_sha256.

        The component's MRO, so editing a user-defined base class (e.g. MyBase subclassed by Alpha) counts too.
        Overridden by BaseModel to add the underlying model's classes, e.g. a torch nn.Module.
        """
        return list(type(self).__mro__)

    # Frozen at first use like _component_sha256, every artifact of the run is stamped with the same hash
    @cached_property
    def _source_sha256(self) -> str:
        """Hashes the source of every user-written class in _get_source_classes().

        Each artifact is stamped with it when written, and compared on load, see _component_sha256.
        Only the classes' source, not their whole files: editing a script that defines a component
        (e.g. uncommenting a line that runs it) must not mark the component's artifacts as stale.
        Comments, formatting and docstrings inside a class don't count either, see _normalize_source().
        Classes from pfund, the standard library and installed packages are skipped.
        Module-level helpers a class uses are not covered.
        """
        import inspect
        import sysconfig

        excluded_dirs = [
            Path(sysconfig.get_paths()[key]).resolve()
            for key in ("stdlib", "platstdlib", "purelib", "platlib")
        ]
        sources: list[str] = []
        for klass in dict.fromkeys(self._get_source_classes()):
            if klass.__module__.split(".")[0] == "pfund":
                continue
            try:
                source_file = inspect.getsourcefile(klass)
            except TypeError:  # built-in classes, e.g. object
                continue
            if source_file is not None and any(
                Path(source_file).resolve().is_relative_to(d) for d in excluded_dirs
            ):
                continue
            try:
                source = _normalize_source(inspect.getsource(klass))
            # e.g. a class created dynamically, it has no source
            except (OSError, TypeError):
                continue
            if source not in sources:
                sources.append(source)

        digest = hashlib.sha256()
        for source in sources:
            digest.update(source.encode())
        return digest.hexdigest()

    # Frozen at first use, so the component keeps one component hash for its lifetime: runtime work
    # can mutate objects in the setup (e.g. a PyTorch LazyLinear materializing on its first
    # forward pass), and rehashing it would stamp the component's artifacts with different hashes.
    @cached_property
    def _component_sha256(self) -> str:
        """Hashes the component's setup, see _component_fields().

        The artifacts are found by the component's name (its dir, unique across the engine, see
        PFundComponentDataModel.component_path), then validated by stamps written on each of them:
        - `_component_sha256` answers "were these produced by this component as it is set up now?",
          i.e. the same params, config and children.
        - `_source_sha256` answers "were these produced by the code that's running now?"
        - the data selection isn't in these hashes: the split is in the artifact's relative path,
          see _get_artifact_relative_path(); the trading df stamps the data range it was computed on,
          see DataArtifactMetadata; a model may be loaded under another data selection on purpose
          (artifact_path), what it was trained on is its trained_on.
        See _get_stale_reason().
        """
        try:
            payload = stable_dumps(cast("ComponentMixin", self)._component_fields())
        except TypeError as err:
            # stable_dumps() only allows encodings that are the same in every run,
            # otherwise the same setup would get a new hash each run and its artifacts would always be stale
            raise TypeError(f"{self} setup: {err}") from err
        return hashlib.sha256(payload.encode()).hexdigest()

    def _get_artifact_relative_path(self, artifact_type: ArtifactType) -> Path:
        from pfund._pfeed_source.component.data_model import (
            CheckpointArtifact,
            DataArtifact,
        )

        match artifact_type:
            case ArtifactType.source | ArtifactType.model:
                return Path()
            case ArtifactType.checkpoint:
                return Path(CheckpointArtifact.CHECKPOINTS_DIR_NAME)
            case ArtifactType.data:
                return Path(DataArtifact.TRADING_DF_DIR_NAME)
            case _:
                assert_never(artifact_type)

    def get_artifact_stamp(self) -> dict[str, str]:
        """Return the component's static definition hashes (setup and code), also callable through ActorProxy.

        A parent hashes its children's static stamps into its own _component_sha256, see BaseMixin._component_fields(),
        so a change in a child's setup or code makes the parent's artifacts stale too.

        Purely static (no data range, split or loaded model weights), so it is safe to freeze before
        materialization, e.g. for an mtflow run's identity in BacktestEngine._prepare_run().
        Dynamic signal-producer state (loaded model weights, direct children's signal digests) is stamped
        separately by _get_signal_stamp(), and DataFrameMixin._get_trading_df_stamp() adds the data range.
        """
        return {
            "component_sha256": self._component_sha256,
            "source_sha256": self._source_sha256,
        }

    def _get_child_signal_digests(self) -> dict[str, str | None]:
        """Each direct child's signal digest by name, computed fresh from live state.

        A value is None when that child is an unsaved/unloaded model or has one in its subtree.
        """
        component = cast("ComponentMixin", self)
        return {
            child.name: child.get_signal_digest()
            for child in sorted(component.components, key=lambda c: c.name)
        }

    def _get_signal_stamp(self) -> dict[str, Any]:
        """Dynamic (runtime-only) stamp of this component as a signal producer: direct children's signal digests.

        Orthogonal to static `get_artifact_stamp()` (which already hashes the subtree's code and setup into
        `_component_sha256`) and to `data_start`/`data_end`: this tracks only runtime model weight state
        propagating one hop at a time up the component DAG, so static setup edits still follow the static
        staleness policy and models remain loadable on another data range.
        Overridden by BaseModel to include `model_sha256`.
        """
        return {
            "child_signal_digests": self._get_child_signal_digests(),
        }

    def get_signal_digest(self) -> str | None:
        """Deterministic digest of this component's signal stamp, also callable through ActorProxy.

        Returns None if this component is an unsaved/unloaded model or any child in its subtree is,
        so callers cannot stamp an unmatchable signal digest onto a parent artifact.
        """
        stamp = self._get_signal_stamp()
        if "model_sha256" in stamp and stamp["model_sha256"] is None:
            return None
        child_digests: dict[str, str | None] = stamp["child_signal_digests"]
        if any(digest is None for digest in child_digests.values()):
            return None
        return hashlib.sha256(stable_dumps(stamp).encode()).hexdigest()

    def _assert_child_signals_saved(
        self, artifact_kind: Literal["model", "checkpoint", "trading df"]
    ) -> None:
        """Raises if any direct child has unsaved or unloaded model weights in its subtree."""
        unsaved = [
            name
            for name, digest in self._get_child_signal_digests().items()
            if digest is None
        ]
        if unsaved:
            component = cast("ComponentMixin", self)
            raise RuntimeError(
                f"cannot save '{component.name}' {artifact_kind}: "
                + f"child component(s) {unsaved} have unsaved or unloaded model weights; "
                + "call save() on the child model(s) first"
            )

    def _get_artifact_digest_stamp(self, artifact_type: ArtifactType) -> dict[str, Any]:
        """The stamp hashed into _get_artifact_spec()'s digest for `artifact_type`.

        Data artifacts use the dynamic trading df stamp; model and checkpoint artifacts include
        child_signal_digests (and BaseModel adds model_sha256 for model artifacts).
        Source artifacts use only the static stamp.
        """
        if artifact_type == ArtifactType.data:
            return cast("ComponentMixin", self)._get_trading_df_stamp()
        if artifact_type in (ArtifactType.model, ArtifactType.checkpoint):
            return {
                **self.get_artifact_stamp(),
                "child_signal_digests": self._get_child_signal_digests(),
            }
        return dict(self.get_artifact_stamp())

    def _get_artifact_location(
        self, artifact_type: ArtifactType | str, checkpoint_step: int | None = None
    ) -> Path:
        """Where the component's artifact is stored, also callable through ActorProxy.

        Its file for a bytes artifact (source, model, checkpoint), its datalake's dir for the data artifact.
        The model, checkpoint and data artifacts are of the current split, source.py of the run.

        Args:
            checkpoint_step: the checkpoint's step, only for artifact_type='checkpoint'.
        """
        component = cast("ComponentMixin", self)
        artifact_type = ArtifactType(artifact_type.lower())
        if artifact_type == ArtifactType.data:
            return Path(component.store.datalake.base_path)
        return component._feed.resolve_artifact_path(
            cast("Component", self), artifact_type, checkpoint_step=checkpoint_step
        )

    def _get_artifact_spec(
        self, artifact_type: ArtifactType | str, checkpoint_step: int | None = None
    ) -> dict[str, Any]:
        """What to log for the artifact to an mtflow run, the kwargs of MTFlowRun.log_artifact(), also callable through ActorProxy.

        Named e.g. "models.lgbm.model", referenced by its path, see _get_artifact_location().
        Its digest is the artifact's stamp, so it gets a new version exactly when pfund would consider it stale.
        The source artifact carries the component's metadata.json, shown on its version's page.

        Args:
            checkpoint_step: the checkpoint's step, only for artifact_type='checkpoint'.
        """
        import inspect

        component = cast("ComponentMixin", self)
        artifact_type = ArtifactType(artifact_type.lower())
        stamp: dict[str, Any] = self._get_artifact_digest_stamp(artifact_type)
        metadata = None
        # source.py and metadata.json are per run; other artifacts may be scoped into subdirs (e.g. per split)
        if artifact_type == ArtifactType.source:
            metadata = component._feed.load_metadata(cast("Component", self))
        elif (rel_path := self._get_artifact_relative_path(artifact_type)) != Path():
            stamp["artifact_relative_path"] = rel_path.as_posix()
        # the first line of the user's class docstring, the class stored by BacktestMixin._adopt() in backtesting;
        # not of a pfund class used as is, e.g. pf.SKLearnModel(LinearRegression())
        source_class: type = getattr(type(self), "__wrapped__", type(self))
        is_user_class = source_class.__module__.split(".")[0] != "pfund"
        docstring = (
            inspect.cleandoc(source_class.__doc__ or "") if is_user_class else ""
        )
        return {
            "name": f"{component.component_type.to_plural()}.{component.name}.{artifact_type}",
            "type": str(artifact_type),
            "path": self._get_artifact_location(artifact_type, checkpoint_step),
            "description": docstring.split("\n", 1)[0],
            "metadata": metadata,
            "digest": hashlib.sha256(stable_dumps(stamp).encode()).hexdigest(),
        }

    def _get_artifact_producer(
        self,
        artifact_type: ArtifactType | str,
        artifact_path: str | Path,
        checkpoint_step: int | None = None,
    ) -> dict[str, str]:
        """Who wrote the bytes artifact file at `artifact_path` (e.g. a model of another run), also callable through ActorProxy.

        Its name in an mtflow run and the run that wrote it, read from the file's location, e.g.
        {"name": "models.lgbm.model", "env": "BACKTEST", "project": "demo", "run": "run_001"}.

        Args:
            checkpoint_step: the checkpoint's step, only for artifact_type='checkpoint'.
        """
        component = cast("ComponentMixin", self)
        artifact_type = ArtifactType(artifact_type.lower())
        key = component._feed.resolve_artifact_key(
            cast("Component", self),
            artifact_type,
            artifact_path,
            checkpoint_step=checkpoint_step,
        )
        return {
            "name": f"{key.name['component_type']}.{key.name['component_name']}.{artifact_type}",
            **key.namespace,  # env, project, run
        }

    # FIXME: in live trading, Ray actor components have context.mtflow_run=None (stripped by __getstate__),
    # so TradeEngine will need to pull _get_artifact_spec() over ActorProxy / ZMQ and log from the main process.
    def _log_artifact(
        self, artifact_type: ArtifactType, checkpoint_step: int | None = None
    ) -> None:
        """Logs the artifact just written to the engine's mtflow run, see _get_artifact_spec().

        A no-op without an mtflow run, e.g. in a Ray worker, see BaseEngineContext.mtflow_run.
        """
        component = cast("ComponentMixin", self)
        if (run := component.context.mtflow_run) is not None:
            run.log_artifact(**self._get_artifact_spec(artifact_type, checkpoint_step))

    # FIXME: for live trading: (1) Ray actor components have context.mtflow_run=None (needs TradeEngine to handle
    # logging/linking in the main process); (2) producer["env"] == str(run.env) skips cross-env links (e.g. a
    # LIVE/PAPER run loading a model trained in BACKTEST).
    def _use_artifact(
        self,
        artifact_type: ArtifactType,
        artifact_path: str | Path | None,
        checkpoint_step: int | None = None,
    ) -> None:
        """Links the engine's mtflow run to the run that logged the bytes artifact loaded from `artifact_path`,
        e.g. a model trained in run_001, see _get_artifact_producer() and MTFlowRun.use_artifact().

        A no-op without an mtflow run or artifact_path, or if the file is of another env or project, or of this run.
        """
        component = cast("ComponentMixin", self)
        run = component.context.mtflow_run
        if run is None or artifact_path is None:
            return
        producer = self._get_artifact_producer(
            artifact_type, artifact_path, checkpoint_step
        )
        # a run is only linked to another run of its own env and project, see MTFlowRun.use_artifact()
        is_other_run_of_project = (
            producer["env"],
            producer["project"],
        ) == (str(run.env), run.project) and producer["run"] != run.name
        if is_other_run_of_project:
            run.use_artifact(producer["name"], producer["run"])

    def _get_child_signals_stale_reason(
        self,
        metadata: DatasetArtifactMetadata,
        *,
        current_child_digests: dict[str, str | None] | None = None,
    ) -> str | None:
        """Why the artifact's direct children's signal digests no longer match, None if they do."""
        if current_child_digests is None:
            current_child_digests = self._get_child_signal_digests()
        if unsaved := sorted(
            name for name, digest in current_child_digests.items() if digest is None
        ):
            return f"its child component(s) {unsaved} have unsaved or unloaded model weights"
        if metadata.child_signal_digests != current_child_digests:
            changed = sorted(
                name
                for name in metadata.child_signal_digests.keys()
                | current_child_digests.keys()
                if name not in metadata.child_signal_digests
                or name not in current_child_digests
                or metadata.child_signal_digests[name] != current_child_digests[name]
            )
            return f"its child component(s) {changed} signals have changed"
        return None

    def _get_stale_reason(
        self,
        metadata: DatasetArtifactMetadata | None,
        *,
        current_child_digests: dict[str, str | None] | None = None,
    ) -> str | None:
        """Why an artifact stamped with `metadata` doesn't belong to the component as it runs now, None if it does.

        Checks static identity (setup and code) and direct children's signal digests (range-independent, so a
        retrained child model makes both parent dfs and parent model weights stale, without invalidating models
        loaded on another data range).
        The data selection (incl. the data range and the split) isn't checked here: a model's weights may be
        loaded under another range on purpose. The trading df's data range and own model hash are checked by
        DataFrameMixin._get_trading_df_stale_reason() instead.
        Whether a loaded model is used on the rows it was trained on is warned by BacktestModelMixin._warn_if_in_sample().

        Args:
            metadata: the artifact's per-partition metadata, None if it has none.
            current_child_digests: optional pre-computed `_get_child_signal_digests()` to avoid recomputing it.
        """
        if metadata is None:
            return "it has no stamp"
        if metadata.component_sha256 != self._component_sha256:
            return "its setup (declared data, params, config, signal columns or child components) has changed"
        if metadata.source_sha256 != self._source_sha256:
            return "its code has changed"
        return self._get_child_signals_stale_reason(
            metadata, current_child_digests=current_child_digests
        )
