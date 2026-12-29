# ty: ignore[incompatible-attribute-override,incompatible-mutable-override]
from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

if TYPE_CHECKING:
    from pathlib import Path

    from pfeed.io.base_io import BaseIO, DatasetKey
    from pfeed.io.blob_io import BlobIO

    from pfund._pfeed_source.component.artifact_component import ArtifactComponent
    from pfund._pfeed_source.component.data_handler import (
        ArtifactMetadata,
        PFundComponentDataHandler,
    )

import polars as pl
from pfeed.base.requests.base_request import BaseRequest
from pfeed.config import setup_logging
from pfund_blocks.enums import Environment

from pfund._pfeed_source.base.feed import PFundBaseFeed
from pfund._pfeed_source.component.data_model import PFundComponentDataModel
from pfund._pfeed_source.data_category import PFundDataCategory
from pfund.enums import ArtifactType


# TODO: add StreamingMixin
class PFundComponentFeed[PipelineT: bool = Literal[False]](
    PFundBaseFeed[
        BaseRequest,
        PFundComponentDataModel,
        PipelineT,
    ]
):
    DataModel: ClassVar[type[PFundComponentDataModel]] = PFundComponentDataModel
    data_domain: ClassVar[PFundDataCategory] = PFundDataCategory.COMPONENT_DATA

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # where the component's artifacts are stored, i.e. runs/<env>/<project>/<run>/, see set_run()
        self._project: str | None = None
        self._run: str | None = None

    def set_run(self, *, project: str | None, run: str | None) -> None:
        """Sets the project and run the component's artifacts are stored under, e.g. an mtflow run's.

        None means PFundBaseDataModel's defaults, i.e. default_project/default_run.
        """
        self._project, self._run = project, run

    # NOTE: an instance method (unlike pfeed's classmethod), it falls back to the project/run set by set_run()
    def create_data_model(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType | str,
        checkpoint_step: int | None = None,
        project: str | None = None,
        run: str | None = None,
    ) -> PFundComponentDataModel:
        """Create the data model of a component's artifact.

        Args:
            component: the component the artifact belongs to.
            artifact_type: the artifact, e.g. 'data', 'model'.
            checkpoint_step: step of the checkpoint artifact, only for artifact_type='checkpoint'.
            project: the project the artifact is stored under, the one set by set_run() if None.
            run: the run the artifact is stored under, the one set by set_run() if None.
        """
        artifact_type = ArtifactType(artifact_type.lower())
        return self.DataModel.from_component(
            component=component,
            artifact_type=artifact_type,
            data_source=self.DataSource.metadata.name,
            project=project if project is not None else self._project,
            run=run if run is not None else self._run,
            checkpoint_step=checkpoint_step,
        )

    def _validate_inputs(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType,
        checkpoint_step: int | None,
    ):
        if (
            artifact_type in (ArtifactType.model, ArtifactType.checkpoint)
            and not component.is_model()
        ):
            raise ValueError(
                f"{component.name} must be a model for model/checkpoint artifacts"
            )
        if artifact_type == ArtifactType.checkpoint:
            if component.env != Environment.BACKTEST:
                raise ValueError(
                    "checkpoint artifacts are only available in backtesting"
                )
            if checkpoint_step is None:
                raise ValueError("checkpoint_step is required for a checkpoint")
        elif checkpoint_step is not None:
            raise ValueError("checkpoint_step is only valid for checkpoints")

    @staticmethod
    def _resolve_artifact_io(data_model: PFundComponentDataModel) -> BaseIO | BlobIO:
        component = data_model.component
        match data_model.artifact_type:
            case ArtifactType.data:
                # NOTE: the store's datalake, not settings.datalake, which is only the user's template (or None)
                return component.store.datalake
            case _:
                # the store builds the blob IO in the same lakehouse as the datalakes, so they share its storage
                return component.store.blob_io

    def load_metadata(
        self,
        component: ArtifactComponent,
        *,
        project: str | None = None,
        run: str | None = None,
    ) -> dict[str, Any] | None:
        """Read pfund's metadata.json of the component, None if it isn't stored.

        metadata.json describes the component (one per run per component), not an artifact,
        so it is read here instead of being returned by load_artifact().
        Values come back as JSON types, e.g. dates as ISO strings.
        """
        # metadata.json's key doesn't depend on the artifact type, any artifact's handler locates it,
        # source is used since every component has one
        handler = self._create_data_handler(
            component,
            ArtifactType.source,
            project=project,
            run=run,
            checkpoint_step=None,
        )
        return handler._read_component_metadata()

    def save_artifact(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType | str,
        *,
        artifact: pl.DataFrame | pl.LazyFrame | bytes,
        project: str | None = None,
        run: str | None = None,
        checkpoint_step: int | None = None,
    ) -> None:
        """Write a component artifact to storage, eagerly.

        The artifact is always passed in, it is never extracted from the component.

        The storage is decided by the artifact, see _resolve_artifact_io().
        Errors raise, nothing is recorded and swallowed like in a dataflow.

        Args:
            component: the component the artifact belongs to.
            artifact_type: The type of the artifact.
            artifact: The artifact to write, a polars DataFrame for the data artifact,
                bytes for the others.
            checkpoint_step: Step identifying the checkpoint artifact. Required
                when ``artifact_type`` is ``checkpoint`` and invalid otherwise.
        """
        setup_logging(env=component.env)
        artifact_type = ArtifactType(artifact_type.lower())
        self._validate_inputs(component, artifact_type, checkpoint_step)
        handler = self._create_data_handler(
            component,
            artifact_type,
            project=project,
            run=run,
            checkpoint_step=checkpoint_step,
        )
        # the handler writes a polars DataFrame or bytes
        handler.write_batch(
            artifact.collect() if isinstance(artifact, pl.LazyFrame) else artifact
        )

    def resolve_artifact_path(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType | str,
        *,
        checkpoint_step: int | None = None,
    ) -> Path:
        """The file of the component's bytes artifact (source, model, checkpoint) of its current split.

        Used by the component only, see ArtifactMixin._get_artifact_location().
        """
        artifact_type = ArtifactType(artifact_type.lower())
        self._validate_inputs(component, artifact_type, checkpoint_step)
        handler = self._create_data_handler(
            component, artifact_type, checkpoint_step=checkpoint_step
        )
        return handler.resolve_artifact_path()

    def resolve_artifact_key(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType | str,
        artifact_path: str | Path,
        *,
        checkpoint_step: int | None = None,
    ) -> DatasetKey:
        """The key of the bytes artifact file at `artifact_path`, e.g. a model of another run, used by the component only.

        Its namespace is the run that wrote it (env, project, run), its name the component (component_type, component_name),
        see PFundComponentDataHandler._create_dataset_key_from_path().
        """
        artifact_type = ArtifactType(artifact_type.lower())
        self._validate_inputs(component, artifact_type, checkpoint_step)
        handler = self._create_data_handler(
            component, artifact_type, checkpoint_step=checkpoint_step
        )
        key, _, _ = handler._create_dataset_key_from_path(
            handler.resolve_artifact_path(artifact_path)
        )
        return key

    @overload
    def load_artifact(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType | str,
        *,
        project: str | None = ...,
        run: str | None = ...,
        checkpoint_step: int | None = ...,
        artifact_path: str | Path | None = ...,
        include_metadata: Literal[False] = ...,
    ) -> pl.LazyFrame | bytes | None: ...

    @overload
    def load_artifact(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType | str,
        *,
        project: str | None = ...,
        run: str | None = ...,
        checkpoint_step: int | None = ...,
        artifact_path: str | Path | None = ...,
        include_metadata: Literal[True],
    ) -> tuple[pl.LazyFrame | bytes | None, ArtifactMetadata | None]: ...

    def load_artifact(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType | str,
        *,
        project: str | None = None,
        run: str | None = None,
        checkpoint_step: int | None = None,
        artifact_path: str | Path | None = None,
        include_metadata: bool = False,
    ) -> (
        pl.LazyFrame
        | bytes
        | tuple[pl.LazyFrame | bytes | None, ArtifactMetadata | None]
        | None
    ):
        """Read a component artifact back from the storage save_artifact() writes to, eagerly.

        Errors raise, so None only means the data artifact isn't stored.
        A bytes artifact (e.g. a model or checkpoint) is logged with its full path when it's loaded,
        so the user always sees which file is in use.
        pfund's metadata.json of the component is read by load_metadata().

        Args:
            artifact_path: the file of a model or checkpoint to read instead of the component's own,
                e.g. one trained on another data selection. A relative path is under the component's dir,
                e.g. "split=721_1d/train/model.safetensors", see PFundComponentDataHandler.resolve_artifact_path().
            include_metadata: also return the artifact's own metadata, e.g. its source_sha256 stamp.

        Raises:
            FileNotFoundError: a bytes artifact isn't stored, with its full path.

        Returns:
            A LazyFrame for the data artifact, bytes for the others, None if the data artifact isn't stored.
            With include_metadata, (artifact, metadata), (None, None) if the data artifact isn't stored.
        """
        setup_logging(env=component.env)
        artifact_type = ArtifactType(artifact_type.lower())
        self._validate_inputs(component, artifact_type, checkpoint_step)
        handler = self._create_data_handler(
            component,
            artifact_type,
            project=project,
            run=run,
            checkpoint_step=checkpoint_step,
        )
        data, metadata = handler.read(artifact_path=artifact_path)
        if (
            artifact_type == ArtifactType.data
            and data is not None
            and not isinstance(data, pl.LazyFrame)
        ):
            raise TypeError(
                f"data artifact of '{component.name}' must be a polars LazyFrame, got {type(data).__name__}"
            )
        # an artifact is one partition: the data artifact is unpartitioned, a bytes artifact is read by its own partition
        partition, artifact_metadata = next(iter(metadata.items()), ((), None))
        if isinstance(data, bytes):
            loaded_step = (
                partition[0]
                if artifact_type == ArtifactType.checkpoint
                and partition
                and isinstance(partition[0], int)
                else checkpoint_step
            )
            self._log_loaded(
                component,
                artifact_type,
                handler.resolve_artifact_path(artifact_path),
                artifact_metadata,
                loaded_step,
            )
        if not include_metadata:
            return data
        return data, artifact_metadata

    @staticmethod
    def _log_loaded(
        component: ArtifactComponent,
        artifact_type: ArtifactType,
        path: Path,
        metadata: ArtifactMetadata | None,
        checkpoint_step: int | None,
    ) -> None:
        """Logs which file was loaded and, for a model or checkpoint, what it was trained on."""
        from pfund_kit.style import RichColor, TextStyle

        from pfund._pfeed_source.component.data_handler import ModelArtifactMetadata

        artifact = (
            f"{artifact_type} (step {checkpoint_step})"
            if artifact_type == ArtifactType.checkpoint
            else str(artifact_type)
        )
        message = f"'{component.name}' loaded {artifact} {path}"
        if artifact_type in (ArtifactType.model, ArtifactType.checkpoint):
            trained_on = (
                metadata.trained_on
                if isinstance(metadata, ModelArtifactMetadata)
                else []
            )
            # one line per training, oldest first, see BaseModel.trained_on
            trained_on_lines = (
                "".join(f"\n    {entry}" for entry in trained_on)
                if trained_on
                else " unknown (not recorded)"
            )
            message += f"\n  trained on:{trained_on_lines}"
        component.logger.info(message, style=TextStyle.BOLD + RichColor.CYAN)

    def _create_data_handler(
        self,
        component: ArtifactComponent,
        artifact_type: ArtifactType,
        *,
        project: str | None = None,
        run: str | None = None,
        checkpoint_step: int | None,
    ) -> PFundComponentDataHandler:
        data_model = self.create_data_model(
            component,
            artifact_type,
            checkpoint_step=checkpoint_step,
            project=project,
            run=run,
        )
        return data_model.DataHandler(
            data_model=data_model,
            io=self._resolve_artifact_io(data_model),
        )
