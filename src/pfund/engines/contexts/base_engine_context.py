from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    import datetime

    from mtflow.tracking.run import MTFlowRun

    from pfund.config import PFundConfig
    from pfund.engines.base_engine import DataRangeDict
    from pfund.engines.settings.base_engine_settings import BaseEngineSettings

from pfund_blocks.enums.env import Environment
from pfund_blocks.resolution import Resolution

from pfund.config import get_config, get_logging_config
from pfund.enums import RunMode


class BaseEngineContext[SettingsT: BaseEngineSettings]:
    def __init__(
        self,
        *,
        env: Environment | str,
        name: str,
        data_range: str
        | Resolution
        | DataRangeDict
        | tuple[str, str]
        | Literal["ytd"]
        | None,
        settings: SettingsT | None = None,
    ):
        self.env = Environment[env.upper()]
        self.name = name
        # REVIEW: engine has no REMOTE run mode for now
        self.run_mode = RunMode.LOCAL
        self.data_start, self.data_end = self._parse_data_range(data_range)
        # NOTE: config obtained by get_config() inside ray actor could be different from the one in the main thread (e.g. after calling pf.configure())
        # so we create the config object here in the context and treat it as the source of truth
        self.config: PFundConfig = get_config().scoped(self.name)
        self.logging_config: dict[str, Any] = get_logging_config()
        self.settings = self._resolve_settings(settings)
        self.lakehouse_path = self._resolve_lakehouse_path()
        # the mtflow run the engine is tracked in, set by the engine's run(run=...), None without mtflow
        self._mtflow_run: MTFlowRun | None = None

    def __getstate__(self) -> dict[str, Any]:
        # NOTE: the mtflow run holds its client, which can't be pickled (e.g. Ray actors or chunked backtest workers),
        # so remote workers never log directly to mtflow, only the main process does
        state = self.__dict__.copy()
        state["_mtflow_run"] = None
        return state

    def set_mtflow_run(self, run: MTFlowRun | None) -> None:
        self._mtflow_run = run

    @property
    def mtflow_run(self) -> MTFlowRun | None:
        """The mtflow run the engine is tracked in, None without mtflow or in a Ray worker."""
        return self._mtflow_run

    def _resolve_lakehouse_path(self) -> str:
        """The root of the runs' files: pfund's engine-scoped data_path by default,
        or <datalake template's base_path>/<engine name> when the user passes a datalake, see TradingStore.setup_lakehouse().
        """
        import posixpath

        datalake = self.settings.datalake
        if datalake is None:
            # pfund's data_path is already engine-scoped
            return str(self.config.data_path)
        # the user's IO is only a template: it's built before any engine exists, so its
        # base_path is the lakehouse root, nest it under the engine name (like config.data_path)
        # NOTE: posixpath, not Path, which collapses the "//" of a URI (e.g. s3://)
        return posixpath.join(datalake._base_path, self.name)

    def _resolve_settings(self, settings: SettingsT | None) -> SettingsT:
        # load settings if it's None
        if settings is None:
            from pfund.engines.settings import ENGINE_SETTINGS

            return cast(
                "SettingsT", ENGINE_SETTINGS[self.env].load(self.name, self.env)
            )
        else:
            if settings.persist:
                settings.save(self.name, self.env)
        return settings

    def _parse_data_range(
        self,
        data_range: str
        | Resolution
        | DataRangeDict
        | tuple[str, str]
        | Literal["ytd"]
        | None,
    ) -> tuple[datetime.date | None, datetime.date | None]:
        from pfeed.utils.temporal import parse_date_range

        start_date = end_date = rollback_period = None

        if data_range is None:
            return None, None
        elif isinstance(data_range, tuple):
            start_date, end_date = data_range
        elif isinstance(data_range, (str, Resolution)):
            rollback_period = data_range
        else:
            start_date, end_date = data_range["start_date"], data_range.get("end_date")

        return parse_date_range(
            start_date=start_date,
            end_date=end_date,
            rollback_period=rollback_period,
        )
