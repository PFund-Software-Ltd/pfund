from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pfund_blocks.enums.env import Environment
    from pfund_kit.logging.loggers import ColoredLogger

    from pfund.enums import ComponentType
    from pfund.stores.trading_store import TradingStore


@runtime_checkable
class ArtifactComponent(Protocol):
    """What storing a component's artifacts needs from the component, i.e. from a strategy, model or feature.

    A protocol instead of the component classes, since those import this package to store their artifacts,
    importing them here would be an import cycle.
    runtime_checkable, since pydantic validates PFundComponentDataModel.component with isinstance().
    """

    _signal_cols: list[str]

    @property
    def name(self) -> str: ...

    @property
    def env(self) -> Environment: ...

    @property
    def component_type(self) -> ComponentType: ...

    @property
    def logger(self) -> ColoredLogger: ...

    @property
    def store(self) -> TradingStore: ...

    @property
    def _source_sha256(self) -> str: ...

    @property
    def _component_sha256(self) -> str: ...

    def is_model(self) -> bool: ...

    def to_dict(self) -> dict[str, Any]: ...

    def _get_child_signal_digests(self) -> dict[str, str | None]: ...

    def _get_trading_df_stamp(self) -> dict[str, Any]: ...
