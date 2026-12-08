# ty: ignore[incompatible-attribute-override,incompatible-mutable-override]
from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

if TYPE_CHECKING:
    from pfund_blocks.enums.env import Environment

    from pfund._pfeed_source.engine.data_handler import PFundEngineDataHandler
    from pfund._pfeed_source.source import PFund  # noqa: F401, used as a string forward reference in the class bases

from pfeed.base.requests.base_request import BaseRequest

from pfund._pfeed_source.base.feed import PFundBaseFeed
from pfund._pfeed_source.data_category import PFundDataCategory
from pfund._pfeed_source.engine.data_model import PFundEngineDataModel


# TODO: add StreamingMixin
class PFundEngineFeed[PipelineT: bool = Literal[False]](
    PFundBaseFeed[
        BaseRequest,
        PFundEngineDataModel,
        PipelineT,
    ]
):
    DataModel: ClassVar[type[PFundEngineDataModel]] = PFundEngineDataModel
    data_domain: ClassVar[PFundDataCategory] = PFundDataCategory.ENGINE_DATA

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # the run the engine stores its files in, i.e. <lakehouse_path>/runs/<env>/<project>/<run>/, see set_run()
        self._env: Environment | None = None
        self._lakehouse_path: str | None = None
        self._project: str | None = None
        self._run: str | None = None

    def set_run(
        self,
        *,
        env: Environment,
        lakehouse_path: str,
        project: str | None,
        run: str | None,
    ) -> None:
        """Sets the run the engine's files are stored in, e.g. an mtflow run's.

        Args:
            lakehouse_path: the root of the runs' files, see BaseEngineContext.lakehouse_path.
            project: None means default_project.
            run: None means default_run.
        """
        self._env, self._lakehouse_path = env, lakehouse_path
        self._project, self._run = project, run

    # NOTE: an instance method (unlike pfeed's classmethod), it uses the run set by set_run()
    def create_data_model(self) -> PFundEngineDataModel:
        """Create the data model of the run set by set_run()."""
        if self._env is None:
            raise RuntimeError("no run is set, call set_run() first")
        run_kwargs: dict[str, Any] = {}
        if self._project is not None:
            run_kwargs["project"] = self._project
        if self._run is not None:
            run_kwargs["run"] = self._run
        return self.DataModel(
            data_source=self.DataSource.metadata.name, env=self._env, **run_kwargs
        )

    def _create_data_handler(self) -> PFundEngineDataHandler:
        """The run's data handler, storing in the same BlobIO as the components' artifacts, see TradingStore.setup_lakehouse()."""
        import posixpath

        from pfeed.io.blob_io import BlobIO

        assert self._lakehouse_path is not None, "no run is set, call set_run() first"
        data_model = self.create_data_model()
        blob_io = BlobIO(
            base_path=posixpath.join(
                self._lakehouse_path, PFundEngineDataModel.RUNS_DIR_NAME
            ),
            hive_dataset_dirs=False,
        )
        return data_model.DataHandler(data_model=data_model, io=blob_io)

    def load_run_identity(self) -> str | None:
        """Read the run's identity (identity.json), None if it isn't stored, e.g. a new run."""
        return self._create_data_handler()._read_run_identity()

    def save_run_identity(self, identity: str) -> None:
        """Store the run's identity (identity.json), replacing the stored one."""
        self._create_data_handler()._write_run_identity(identity)

    def clear_run(self) -> None:
        """Delete everything the run stored, only default_run can be cleared."""
        self._create_data_handler()._clear_run()
