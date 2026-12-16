from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Self, assert_never, cast

if TYPE_CHECKING:
    from pfeed.io.base_io import Metadata as IOMetadata, Partition

    from pfund._pfeed_source.component.data_model import (
        CheckpointArtifact,
        ModelArtifact,
        PFundComponentDataModel,
        SourceArtifact,
    )
    from pfund.backtest._mixins.backtest_mixin import BacktestMixin
    from pfund.components.models.model_base import BaseModel
    from pfund.typing import Component

    type FileName = str  # an artifact's file name as stored, e.g. "model.safetensors"

import datetime
import json
import os
import re
from functools import cached_property
from pathlib import Path

import polars as pl
from pfeed.base.data_handler import BaseDataMetadata
from pfeed.enums import DataLayer
from pfeed.io.base_io import BaseIO, DatasetKey
from pfeed.io.blob_io import BlobIO
from pfund_blocks.enums.env import Environment
from pfund_kit.utils.temporal import get_utc_now
from pydantic import Field

from pfund._pfeed_source.base.data_handler import PFundBaseDataHandler
from pfund._pfeed_source.data_category import PFundDataCategory
from pfund.backtest.cv.dataset_splits import DataSelection, TrainedOn
from pfund.enums import ArtifactType


def _get_pfund_version() -> str:
    from importlib.metadata import version

    return version("pfund")


def _get_versions() -> dict[str, str]:
    """The versions of python and the packages a run's results depend on, e.g. pfeed loads its data.

    A package that isn't installed is left out, e.g. mtflow.
    """
    import platform
    from contextlib import suppress
    from importlib.metadata import PackageNotFoundError, version

    versions = {"python": platform.python_version()}
    for package in ("pfund", "pfeed", "pfund-blocks", "mtflow"):
        with suppress(PackageNotFoundError):
            versions[package] = version(package)
    return versions


class ArtifactMetadata(BaseDataMetadata):
    """pfeed's per-partition metadata of a component artifact, i.e. the IO's commit marker.

    One class per artifact kind, mirroring the data models (see PFundComponentDataModel.Metadata),
    so each artifact is stamped only with what is relevant to it.
    This base is the stamp of pfund's metadata.json: it already holds the component's own metadata
    (written once per run, not per artifact, see _write_component_metadata()).
    """

    created_at: datetime.datetime = Field(default_factory=get_utc_now, frozen=True)
    # the pfund version that wrote the artifact, e.g. to tell whether a rebuilt split may differ from a stamped one
    pfund_version: str = Field(default_factory=_get_pfund_version, frozen=True)

    @classmethod
    def from_component(cls, component: Component) -> Self:
        """The stamp of the component's artifact when it is written, overridden by each subclass with its own fields."""
        return cls()


class SourceArtifactMetadata(ArtifactMetadata):
    """The stamp of source.py, not checked on load: it tells which code the file is,
    matching the source_sha256 of the artifacts that code wrote, see DatasetArtifactMetadata.
    """

    source_sha256: str

    @classmethod
    def from_component(cls, component: Component) -> Self:
        return cls(source_sha256=component._source_sha256)


class DatasetArtifactMetadata(ArtifactMetadata):
    """The stamp of an artifact of a data selection (see DatasetArtifact), checked on load, see _get_stale_reason().

    No data selection (incl. the data range and the split): an artifact may be loaded under another one on purpose,
    e.g. a model trained on train is loaded under test, see BaseModel.load(artifact_path=...).
    What a model was trained on is stamped by ModelArtifactMetadata.trained_on instead;
    the trading df, never reused on another range, stamps its data range, see DataArtifactMetadata.
    """

    # hash of the code that wrote the artifact (component._source_sha256), stamped per artifact, not in metadata.json:
    # metadata.json is rewritten every run, the artifact only when it is rewritten, so a match means it came from this code.
    source_sha256: str
    # hash of the component's setup that wrote the artifact (component._component_sha256), stamped for the same reason:
    # the component's dir is reused across reruns, so an artifact written with another setup is stale
    component_sha256: str
    # each direct child's signal digest (child.get_signal_digest()), by name:
    # propagates dynamic child changes (e.g. a retrained child model) one hop at a time up the component DAG,
    # without data_start/data_end so a model can still be loaded on another data range;
    # empty by default, so an artifact stamped before it was goes stale if the component has children
    child_signal_digests: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_component(cls, component: Component) -> Self:
        return cls(
            source_sha256=component._source_sha256,
            component_sha256=component._component_sha256,
            child_signal_digests=cast(
                "dict[str, str]", component._get_child_signal_digests()
            ),
        )


class DataArtifactMetadata(DatasetArtifactMetadata):
    """The stamp of the trading df."""

    # the signal columns of the trading df (component._signal_cols when it is written), stamped with the df:
    # metadata.json is written at build time, before default names are filled in by to_signals().
    signal_cols: list[str]
    # the data slice the df was computed on (date range, and in backtesting the split recipe, part and fold);
    # a df of another selection is stale, see DataFrameMixin._get_trading_df_stale_reason(); not on DatasetArtifactMetadata,
    # a model's weights may be used on another data selection on purpose, see ModelArtifactMetadata.trained_on;
    # None by default, so a df stamped before data_selection existed goes stale instead of failing to parse
    data_selection: DataSelection | None = None
    # a model's: the hash of the saved model file whose predictions are the signals (BaseModel._model_sha256),
    # a df predicted by another model is stale, see DataFrameMixin._get_trading_df_stale_reason();
    # None for non-model components
    model_sha256: str | None = None

    @classmethod
    def from_component(cls, component: Component) -> Self:
        return cls(
            **component._get_trading_df_stamp(),
            signal_cols=list(component._signal_cols),
        )


class ModelArtifactMetadata(DatasetArtifactMetadata):
    """The stamp of a trained model and of its checkpoints."""

    # the rows the model was trained on, oldest first, see BaseModel.trained_on
    trained_on: list[TrainedOn] = Field(default_factory=list)

    @classmethod
    def from_component(cls, component: Component) -> Self:
        return cls(
            source_sha256=component._source_sha256,
            component_sha256=component._component_sha256,
            child_signal_digests=cast(
                "dict[str, str]", component._get_child_signal_digests()
            ),
            trained_on=cast("BaseModel", component).trained_on,
        )


class PFundComponentDataHandler(
    PFundBaseDataHandler["PFundComponentDataModel", ArtifactMetadata]
):
    """Persists pfund component artifacts on file-based storage.

    The artifact arrives already in its owner's currency — opaque bytes for
    source/model/checkpoint (serialized by pfund), a frame for `data` — so this handler does
    no (de)serialization itself: it routes the payload to the IO under the component's DatasetKey.
    A frame goes to a BaseIO (the component's own datalake), bytes to a BlobIO, which writes/reads them verbatim;
    a checkpoint is the partition of its step.

    Storage Layout:
    <lakehouse_path>/  (pfund's engine-scoped config.data_path by default, see TradingStore.setup_lakehouse())
        runs/  (the store's BlobIO, plain dataset dirs, i.e. hive_dataset_dirs=False)
            BACKTEST or SANDBOX or PAPER or LIVE/
                {project}/
                    trackio.db  (when mtflow is used)
                    optuna.db  (optional, when mtflow is used)
                    default_run/  (or run_00x when mtflow is used)
                        pfund.db (engine states (e.g. used to match back client order ids),
                                  also used to host a fake server in SANDBOX trading)
                        {component_type plural}/  (e.g. strategies/)
                            {component_name}/  (see PFundComponentDataModel.component_path)
                                _pfeed_metadata.json  (BlobIO's manifest of the files below)
                                metadata.json  (pfund's own metadata of the run)
                                source.py  (component source code)
                                trading_df/  (the component's own DuckLakeIO, catalog pfeed.db + data/ inside,
                                              see TradingStore.datalake; in backtesting, table names are scoped
                                              by split and backtest mode)
                                split=<recipe>_<split_resolution>/  (backtesting only, e.g. split=721_1d, see BacktestMixin._get_split_relative_path)
                                    <part>/  (train, val, test, trainval)
                                        fold=<n>/  (cross-validation only)
                                            _pfeed_metadata.json
                                            model.safetensors or model.joblib  (trained model)
                                            checkpoints/
                                                step=0/
                                                    _pfeed_metadata.json
                                                    checkpoint.pth
                                Outside backtesting there's no split, the model and checkpoints/ are in the component's dir.
    """

    # the base of the artifacts' metadata, each artifact is stamped with its data model's own, see PFundComponentDataModel.Metadata
    Metadata = ArtifactMetadata
    # NOTE: don't confuse them: Metadata above is pfeed's per-partition metadata (the IO's commit marker, _pfeed_metadata.json),
    # the ones below are for pfund's metadata.json of the component, written once per run per component
    METADATA_FILE_NAME: ClassVar[str] = "metadata.json"
    METADATA_SCHEMA_VERSION: ClassVar[int] = 1
    # the name levels of the component's dir, followed by the split dirs and the checkpoints/ dir, see _create_dataset_key()
    _COMPONENT_LEVELS: ClassVar[tuple[str, ...]] = ("component_type", "component_name")
    _SPLIT_LEVELS: ClassVar[tuple[str, ...]] = ("split", "part", "fold")

    def __init__(
        self,
        data_model: PFundComponentDataModel,
        io: BaseIO | BlobIO,
        # NOTE: component data has no data layers, data_layer is not part of its DatasetKey
        data_layer: DataLayer | str = DataLayer.CLEANED,
        data_domain: str = PFundDataCategory.COMPONENT_DATA,
        # NOTE: always passed by pfeed's dataflow; streaming isn't supported, setup_streaming() raises
        is_streaming: bool = False,
    ):
        super().__init__(
            data_model,
            io,
            data_domain=data_domain,
            data_layer=data_layer,
            is_streaming=is_streaming,
        )
        self._validate_io()

    @cached_property
    def _component_metadata_io(self) -> BlobIO:
        """pfund's metadata.json is a blob, always stored in the store's BlobIO, independent of the artifact's io.

        It is the BlobIO of the component's other bytes artifacts, metadata.json sits next to them
        in the component's dir, listed in the same manifest (see TradingStore.setup_lakehouse()).
        """
        return self._data_model.component.store.blob_io

    def _validate_io(self) -> None:
        """Raises TypeError if the IO can't store the artifact: bytes need a BlobIO, frames a BaseIO."""
        artifact_type = self._data_model.artifact_type
        if self._should_use_blob_io() and not isinstance(self._io, BlobIO):
            raise TypeError(
                f"{artifact_type} artifacts are bytes, they need a BlobIO, got {self._io}"
            )
        if not self._should_use_blob_io() and not isinstance(self._io, BaseIO):
            raise TypeError(
                f"{artifact_type} artifacts are frames, they need a BaseIO, got {self._io}"
            )

    def _should_use_blob_io(self) -> bool:
        """Whether the artifact is bytes (source/model/checkpoint), stored in a BlobIO."""
        return self._data_model.artifact_type != ArtifactType.data

    @property
    def _blob_io(self) -> BlobIO:
        if not isinstance(self._io, BlobIO):
            raise TypeError(f"{self._io} doesn't store bytes, use a BlobIO")
        return self._io

    def _blob_partition(self) -> Partition:
        """The bytes artifact's partition: the data model's values of the key's partition levels, e.g. (step,) for a checkpoint.

        A blob's partition level is named after a field of its data model, e.g. "step" -> CheckpointArtifact.step,
        so the levels are only decided in _create_dataset_key().
        """
        if not self._should_use_blob_io():
            raise TypeError(
                "data artifacts are frames, their partitions come from the frame's columns"
            )
        return tuple(
            getattr(self._data_model, level)
            for level in self._dataset_key.partition_columns
        )

    def _blob_file_name(self) -> str:
        """The bytes artifact's file name in storage, e.g. 'model.joblib', so it can be opened as is."""
        data_model = self._data_model
        match data_model.artifact_type:
            # NOTE: a fixed name, not the user's file name, so each run overwrites it and the component dir
            # holds only the source of its current artifacts, the user's file name is in metadata.json
            case ArtifactType.source:
                return f"source{cast('SourceArtifact', data_model).extension}"
            case ArtifactType.model:
                return f"model{cast('ModelArtifact', data_model).extension}"
            case ArtifactType.checkpoint:
                return f"checkpoint{cast('CheckpointArtifact', data_model).extension}"
            case ArtifactType.data:
                raise TypeError("data artifacts are frames, they have no file name")
            case _:
                assert_never(data_model.artifact_type)

    @staticmethod
    def sanitize_table_name(name: str) -> str:
        """Replaces every character outside [A-Za-z0-9_-] with "_", e.g. "split=721_1d" -> "split_721_1d".

        DuckLake falls back to a UUID directory name if a table name contains characters
        outside [A-Za-z0-9_-] (e.g. "=" in "split=721_1d"/"fold=0" or "." in "72.5-17.5-10").
        """
        return re.sub(r"[^A-Za-z0-9_-]", "_", name)

    def _create_dataset_key(self) -> DatasetKey:
        data_model = self._data_model
        component = data_model.component
        # NOTE: chunk_num is not a partition: a backtest replaces the whole dataset anyway (see write_batch()),
        # and the chunks are written together, once, see BacktestEngine._backtest()
        name = {
            "component_type": component.component_type.to_plural(),
            "component_name": component.name,
        }
        # in backtesting, artifacts (other than source) are scoped by split (see BacktestMixin._get_split_relative_path):
        # - bytes artifacts (model, checkpoint) land in split subdirs (blob IO uses plain dataset dirs, e.g. "split=721_1d").
        # - data artifacts (trading_df) share the component's single DuckLake (see TradingStore.datalake),
        #   with each (split, mode) stored as its own table.
        if data_model.env == Environment.BACKTEST:
            backtest_component = cast("BacktestMixin", component)
            if data_model.artifact_type != ArtifactType.source:
                split_parts = backtest_component._get_split_relative_path().parts
                if data_model.artifact_type == ArtifactType.data:
                    split_parts = tuple(
                        self.sanitize_table_name(part) for part in split_parts
                    )
                name |= dict(
                    zip(
                        self._SPLIT_LEVELS,
                        split_parts,
                        strict=False,
                    )
                )
            if data_model.artifact_type == ArtifactType.data:
                name["mode"] = backtest_component.backtest_mode.lower()
        # source is a file of the component's dir, the model a file of its split dir (see _blob_file_name()),
        # checkpoints are their own dataset in the split dir's checkpoints/ dir, partitioned by step
        partition_by: tuple[str, ...] = ()
        if data_model.artifact_type == ArtifactType.checkpoint:
            name["artifact"] = cast(
                "CheckpointArtifact", data_model
            ).CHECKPOINTS_DIR_NAME
            partition_by = ("step",)
        return DatasetKey(
            namespace={
                "env": str(data_model.env),
                "project": data_model.project,
                "run": data_model.run,
            },
            name=name,
            partition_by=partition_by,
        )

    def _create_component_dataset_key(self) -> DatasetKey:
        """The key of pfund's metadata.json: the component's dir, where the source file is too."""
        key = self._dataset_key
        name = {level: key.name[level] for level in self._COMPONENT_LEVELS}
        return DatasetKey(namespace=key.namespace, name=name, partition_by=())

    def _validate_schema(self, df: pl.DataFrame) -> pl.DataFrame:
        """Checks only what storage relies on: the date column read() sorts by.

        The frame's other columns are owned by the component that produced it (e.g. the backtest kernels).
        chunk_num and product are sort keys too, but optional: chunk_num only exists in a strategy's BACKTEST data,
        product only in long form, see _sort().
        """
        from pfund.components.bar_dataframe import INDEX_COL

        if INDEX_COL not in df.columns:
            raise ValueError(
                f"{self._data_model.artifact_type} artifact is missing the required column '{INDEX_COL}'"
            )
        return df

    @staticmethod
    def _sort_data_artifact(lf: pl.LazyFrame) -> pl.LazyFrame:
        """Sorts the data by the sort keys it has, in order: chunk_num, date, product.

        No IO guarantees the order of the rows it reads, e.g. LIVE data accumulated from many appends.
        chunk_num first, so each chunk (a standalone backtest) reads as its own timeline;
        product last, so the rows of a date in long form come in a deterministic order.
        Only the schema is read, so lf stays lazy.
        """
        from pfund.backtest._mixins.strategy_mixin import BacktestStrategyMixin
        from pfund.components.bar_dataframe import INDEX_COL, PIVOT_COLS

        schema = lf.collect_schema()
        sort_cols = [
            col
            for col in (BacktestStrategyMixin.CHUNK_COL, INDEX_COL, PIVOT_COLS[0])
            if col in schema
        ]
        return lf.sort(sort_cols, maintain_order=True) if sort_cols else lf

    def _create_metadata(self) -> ArtifactMetadata:
        return self._data_model.Metadata.from_component(self._data_model.component)

    def _parse_metadata(self, metadata: IOMetadata) -> ArtifactMetadata:
        return self._data_model.Metadata.model_validate(metadata)

    def _write_component_metadata(self) -> None:
        """Writes pfund's metadata.json of the component (what it was in its run), replacing the stored one.

        Written once per run per component, as component.to_dict() + a few fields about the record and the run.
        A blob in the component's dir, listed in the dir's _pfeed_metadata.json (BlobIO's manifest) with the other files.
        """
        component_metadata = {
            # bump when a reader would misread an older metadata.json, e.g. a field renamed or removed
            "schema_version": self.METADATA_SCHEMA_VERSION,
            # isoformat(): default=str below would write it with a space instead of the ISO "T"
            "created_at": get_utc_now().isoformat(),
            "versions": _get_versions(),
            # the component's setup only: the split and the backtest mode are in the artifacts' dirs, see _create_dataset_key()
            **self._data_model.component.to_dict(),
        }
        # default=str: the signature/config/params can hold objects JSON can't express, e.g. a torch module,
        # stored as their str
        blob = json.dumps(component_metadata, default=str).encode()
        self._component_metadata_io.write(
            self._create_component_dataset_key(),
            {(): (blob, ArtifactMetadata().model_dump(mode="json"))},
            file_name=self.METADATA_FILE_NAME,
        )

    def _read_component_metadata(self) -> dict[str, Any] | None:
        """Reads pfund's metadata.json of the component as written, None if it isn't stored.

        Values come back as JSON types, e.g. dates as ISO strings.
        """
        key = self._create_component_dataset_key()
        blobs, _ = self._component_metadata_io.read(
            key, partitions=[()], file_name=self.METADATA_FILE_NAME
        )
        if () not in blobs:
            return None
        return json.loads(blobs[()])

    def write_batch(self, data: pl.DataFrame | bytes) -> None:
        """Writes the component's artifact, and pfund's metadata.json with the source artifact.

        Always replaces the stored artifact (of its step, for a checkpoint), same as pfeed's write_batch():
        a data artifact replaces the whole dataset, e.g. a rerun with fewer chunks leaves none of the previous run's chunks behind.
        Appending new rows, e.g. live trading data, is write_stream()'s job.
        """
        if self._should_use_blob_io():
            if not isinstance(data, bytes):
                raise TypeError(
                    f"{self._data_model.artifact_type} artifact must be bytes, got {type(data)}"
                )
            metadata = self._create_metadata().model_dump(mode="json")
            self._blob_io.write(
                self._dataset_key,
                {self._blob_partition(): (data, metadata)},
                file_name=self._blob_file_name(),
            )
            # the source is written once per run per component, at the end of the component's build (see _build()),
            # when its snapshot is final, so pfund's metadata.json is written with it
            if self._data_model.artifact_type == ArtifactType.source:
                self._write_component_metadata()
            return
        if not isinstance(data, pl.DataFrame):
            raise TypeError(
                f"data artifact must be a polars DataFrame, got {type(data)}"
            )
        df = self._validate_schema(data)
        self._write(df, {(): self._create_metadata()}, mode="replace")

    # TODO
    def write_stream(self, msg: Any) -> None:
        """Buffers new rows of the data artifact, appended to it by pfeed's flush(), see BaseDataHandler.setup_streaming().

        Not implemented yet, raises NotImplementedError.
        """
        # TODO: use this to write live trading data to the trading df (data artifact), once the live trading flow is decided,
        # e.g. streaming data -> TradingStore updates its df in memory -> the new rows -> write_stream() -> buffered, appended by flush().
        # needs _build_streaming_schema() (the trading df's columns depend on the component, e.g. from store._df after _build())
        # and _stream_partitions() (just {(): metadata}, the data artifact is unpartitioned),
        # and an IO that supports append (e.g. DuckLakeIO, not ParquetIO)
        raise NotImplementedError(
            "writing live trading data to the data artifact is not supported yet"
        )

    def resolve_artifact_path(self, artifact_path: str | Path | None = None) -> Path:
        """The full path of a bytes artifact's file: an absolute path as is, a relative one under the component's dir.

        e.g. "split=721_1d/train/model.safetensors" -> <lakehouse>/runs/BACKTEST/<project>/<run>/models/<name>/split=721_1d/train/model.safetensors

        Args:
            artifact_path: the file, None for the component's own, of its current split.
        """
        runs_dir = Path(self._blob_io._base_path)
        if artifact_path is None:
            key = self._dataset_key
            return runs_dir.joinpath(
                *(key.namespace | key.name).values(),
                *(
                    f"{level}={value}"
                    for level, value in zip(
                        key.partition_columns, self._blob_partition(), strict=True
                    )
                ),
                self._blob_file_name(),
            )
        path = Path(artifact_path).expanduser()
        if path.is_absolute():
            return Path(os.path.normpath(path))
        # component_path starts with the runs dir, see PFundBaseDataModel.project_path
        return Path(
            os.path.normpath(runs_dir.parent / self._data_model.component_path / path)
        )

    def _create_dataset_key_from_path(
        self, path: Path
    ) -> tuple[DatasetKey, Partition, FileName]:
        """The key, partition and file name of the artifact file at `path`, which may be of another run or split.

        The path's dirs are the values of the artifact's DatasetKey levels (see _create_dataset_key()).
        The split dirs between the component's dir and the file are read from the path itself,
        so e.g. a model of a holdout split can be loaded under a cross-validation one, which has a fold dir more.
        """
        from pfund._pfeed_source.component.data_model import CheckpointArtifact

        runs_dir = Path(self._blob_io._base_path)
        key = self._dataset_key
        expected = "/".join(
            [
                str(runs_dir),
                *(f"<{level}>" for level in [*key.namespace, *self._COMPONENT_LEVELS]),
                "[split=<recipe>_<split_resolution>/<part>/[fold=<n>/]]",
                *(
                    [CheckpointArtifact.CHECKPOINTS_DIR_NAME]
                    if "artifact" in key.name
                    else []
                ),
                *(f"{level}=<{level}>" for level in key.partition_columns),
                "<file name>",
            ]
        )
        not_an_artifact = ValueError(
            f"{path} is not a {self._data_model.artifact_type} artifact, expected {expected}"
        )
        if not path.is_relative_to(runs_dir):
            raise ValueError(f"{path} is not a stored artifact, expected {expected}")
        parts = path.relative_to(runs_dir).parts
        num_namespace = len(key.namespace)
        num_component = len(self._COMPONENT_LEVELS)
        num_partitions = len(key.partition_by)
        if len(parts) < num_namespace + num_component + num_partitions + 1:
            raise not_an_artifact
        namespace = dict(zip(key.namespace, parts[:num_namespace], strict=True))
        name = dict(
            zip(
                self._COMPONENT_LEVELS,
                parts[num_namespace : num_namespace + num_component],
                strict=True,
            )
        )
        # the dirs between the component's dir and the partition dirs (or the file): the split dirs, then checkpoints/
        split_dirs = list(
            parts[num_namespace + num_component : len(parts) - num_partitions - 1]
        )
        if "artifact" in key.name:
            if not split_dirs or split_dirs[-1] != key.name["artifact"]:
                raise not_an_artifact
            artifact_dir = split_dirs.pop()
        else:
            artifact_dir = None
        if split_dirs:
            is_split_dirs = (
                len(split_dirs) in (2, 3)
                and split_dirs[0].startswith("split=")
                and not split_dirs[1].startswith(("split=", "fold="))
                and (len(split_dirs) == 2 or split_dirs[2].startswith("fold="))
            )
            if not is_split_dirs:
                raise not_an_artifact
            name |= dict(zip(self._SPLIT_LEVELS, split_dirs, strict=False))
        if artifact_dir is not None:
            name["artifact"] = artifact_dir
        partition: list[str | int] = []
        for level, part in zip(
            key.partition_columns, parts[-num_partitions - 1 : -1], strict=True
        ):
            value = part.removeprefix(f"{level}=")
            if value == part:
                raise ValueError(f"{path} has no {level}= dir, expected {expected}")
            # the only blob partition level is a checkpoint's step, an int
            partition.append(int(value) if value.isdigit() else value)
        return (
            DatasetKey(namespace=namespace, name=name, partition_by=key.partition_by),
            tuple(partition),
            parts[-1],
        )

    def read(
        self,
        *,
        artifact_path: str | Path | None = None,
    ) -> tuple[pl.LazyFrame | bytes | None, dict[Partition, ArtifactMetadata]]:
        """Reads the component's artifact: a frame for data, bytes for the others (of its step, for a checkpoint).

        pfund's metadata.json of the component isn't included, see PFundComponentFeed.load_metadata().

        Args:
            artifact_path: the file of a bytes artifact to read, e.g. a model of another split,
                see resolve_artifact_path(). None reads the component's own, of its current split.

        Returns (None, {}) if the data artifact isn't stored.

        Raises:
            FileNotFoundError: a bytes artifact isn't stored, with its full path.
        """
        data: pl.LazyFrame | bytes | None
        if not self._should_use_blob_io():
            if artifact_path is not None:
                raise ValueError(
                    "artifact_path is only for bytes artifacts, not the data artifact"
                )
            data, metadata = self._read()
            if data is not None:
                data = self._sort_data_artifact(data)
        else:
            path = self.resolve_artifact_path(artifact_path)
            if artifact_path is None:
                key = self._dataset_key
                partition = self._blob_partition()
                file_name = self._blob_file_name()
            else:
                key, partition, file_name = self._create_dataset_key_from_path(path)
            blobs, blob_metadata = self._blob_io.read(
                key,
                partitions=[partition],
                file_name=file_name,
            )
            if partition not in blobs:
                raise FileNotFoundError(
                    f"no stored {self._data_model.artifact_type} artifact at {path}"
                )
            data = blobs[partition]
            metadata = {partition: self._parse_metadata(blob_metadata[partition])}
        return data, metadata
