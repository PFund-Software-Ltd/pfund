from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import polars as pl
    from pfeed.io.base_io import BaseIO, Partition

    from pfund._pfeed_source.engine.data_model import PFundEngineDataModel  # noqa: F401, used as a string forward reference in the class bases

import json

from pfeed.base.data_handler import BaseDataMetadata
from pfeed.enums import DataLayer
from pfeed.io.base_io import DatasetKey
from pfeed.io.blob_io import BlobIO

from pfund._pfeed_source.base.data_handler import PFundBaseDataHandler
from pfund._pfeed_source.base.data_model import PFundBaseDataModel
from pfund._pfeed_source.data_category import PFundDataCategory


class PFundEngineDataMetadata(BaseDataMetadata):
    pass


# TODO: implement _validate_schema(), write_batch() and read() when the engine feed has verbs, e.g. for pfund.db
class PFundEngineDataHandler(
    PFundBaseDataHandler["PFundEngineDataModel", PFundEngineDataMetadata]
):
    """Persists a run's own files, in the run's dir: <lakehouse_path>/runs/<env>/<project>/<run>/.

    The run-level counterpart of PFundComponentDataHandler, e.g. identity.json is to the run
    what metadata.json is to a component.
    """

    Metadata = PFundEngineDataMetadata
    # the run's identity, see BacktestEngine._get_run_identity()
    RUN_IDENTITY_FILE_NAME: ClassVar[str] = "identity.json"

    def __init__(
        self,
        data_model: PFundEngineDataModel,
        io: BaseIO | BlobIO,
        # NOTE: engine data has no data layers, data_layer is not part of its DatasetKey
        data_layer: DataLayer | str = DataLayer.CLEANED,
        data_domain: str = PFundDataCategory.ENGINE_DATA,
        is_streaming: bool = False,
    ):
        super().__init__(
            data_model,
            io,
            data_domain=data_domain,
            data_layer=data_layer,
            is_streaming=is_streaming,
        )

    @property
    def _blob_io(self) -> BlobIO:
        if not isinstance(self._io, BlobIO):
            raise TypeError(f"{self._io} doesn't store bytes, use a BlobIO")
        return self._io

    def _create_dataset_key(self) -> DatasetKey:
        """The run's dir: the same namespace as every pfund DatasetKey, see PFundComponentDataHandler._create_dataset_key()."""
        data_model = self._data_model
        return DatasetKey(
            namespace={
                "env": str(data_model.env),
                "project": data_model.project,
                "run": data_model.run,
            },
            name={},
        )

    def _validate_schema(self, df: pl.DataFrame) -> pl.DataFrame:
        raise NotImplementedError

    def write_batch(self, data: pl.DataFrame | bytes) -> None:
        raise NotImplementedError

    def read(self) -> tuple[Any, dict[Partition, PFundEngineDataMetadata]]:
        raise NotImplementedError

    def _write_run_identity(self, identity: str) -> None:
        """Writes the run's identity.json, replacing the stored one."""
        blob = json.dumps({"identity": identity}).encode()
        self._blob_io.write(
            self._dataset_key,
            {(): (blob, {})},
            file_name=self.RUN_IDENTITY_FILE_NAME,
        )

    def _read_run_identity(self) -> str | None:
        """Reads the run's identity, None if it isn't stored, e.g. a new run."""
        blobs, _ = self._blob_io.read(
            self._dataset_key, partitions=[()], file_name=self.RUN_IDENTITY_FILE_NAME
        )
        if () not in blobs:
            return None
        return json.loads(blobs[()])["identity"]

    def _clear_run(self) -> None:
        """Deletes everything the run stored, e.g. the components' artifacts and their datalakes, which are in the run's dir too.

        Only default_run can be cleared, so an mtflow run (e.g. run_001) is never deleted by mistake.
        """
        if self._data_model.run != PFundBaseDataModel.DEFAULT_RUN_NAME:
            raise ValueError(
                f"only {PFundBaseDataModel.DEFAULT_RUN_NAME} can be cleared, got {self._data_model.run}"
            )
        self._blob_io.delete_namespace(self._dataset_key.namespace)
