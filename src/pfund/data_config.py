from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, ClassVar, cast

if TYPE_CHECKING:
    from pfeed.io.table_io import TableIO

import functools

from pfeed.io.base_io import BaseIO
from pfund_blocks.resolution import Resolution
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

# fraction of a bar's duration to wait past its close (bar.end_ts) for delayed
# updates before flushing the bar; used when stale_bar_timeout has no entry for a resolution.
DEFAULT_STALE_BAR_TIMEOUT_RATIO = 0.1


@functools.cache
def get_default_io() -> TableIO:
    """The default io of market data, a DuckLakeIO under pfeed's data_path.

    Under pfeed's data_path, not pfund's: market data belongs to pfeed, so it is shared by every engine,
    and data downloaded with pfeed directly is found too.
    One instance per process, shared by every DataConfig, so configs using the default compare equal
    (e.g. TradeEngine checks that components sharing a data use the same io).
    """
    from pfeed.io.ducklake_io import DuckLakeIO

    return DuckLakeIO()


class DataConfig(BaseModel):
    """User settings for the market data added by add_data().

    The data mechanics (closing bars) live in pfund_blocks' MarketData and resampling is done by pfeed,
    this config only decides how they are used and where the data comes from.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        arbitrary_types_allowed=True,
        validate_assignment=True,
    )

    # where the data comes from, passed to pfeed
    data_source: str | None = Field(
        default=None,
        description="pfeed's data source, if None, it is filled in with the product's trading venue in add_data().",
    )
    data_origin: str = Field(
        default="",
        description="pfeed's sub-label for data from the same source but different origins.",
    )
    io: BaseIO = Field(
        default_factory=get_default_io,
        description="""
        where and how pfeed retrieves, downloads and streams the data, e.g. ParquetIO(base_path='./data').
        Defaults to a DuckLakeIO under pfeed's data_path, see get_default_io().
        Streamed data is always stored, and needs a datalake io (TableIO, e.g. DuckLakeIO) to append to,
        if io is not one (e.g. ParquetIO), streamed data is stored in the default io instead.
        """,
    )
    num_batch_workers: int | None = Field(
        default=None,
        description="""
        number of workers for batch processing (e.g. retrieve, download data) using pfeed, equivalent to the parameter 'num_workers' in pfeed.
        if None, Ray will NOT be used and it will be done sequentially.
        """,
    )
    num_stream_workers: int | None = Field(
        default=None,
        description="""
        number of workers for streaming data using pfeed, equivalent to the parameter 'num_workers' in pfeed.
        if None, Ray will NOT be used and it will be done sequentially.
        """,
    )

    resample: dict[
        Annotated[Resolution | str, "ResampleeResolution"],
        Annotated[Resolution | str, "ResamplerResolution"],
    ] = Field(
        default_factory=dict,
        description='key is the resolution to resample to (resamplee), value is the resolution to resample from (resampler), e.g. {"1h": "1m"} means 1 hour bar is resampled by 1 minute bar. Resampling is done by pfeed, passed as resample_from to its stream(). A resolution not in it is resampled by pfeed from the coarsest supported one that fits if the venue does not support it.',
    )

    # when bars are delivered
    push_incomplete_bar: bool = Field(
        default=False,
        description="deliver a bar on every update, instead of only when it is closed.",
    )
    skip_first_bar: bool = Field(
        default=False,
        description="""
            don't deliver the first bar of every resolution, e.g. because it may be incomplete:
            a bar resampled by pfeed (e.g. 1m bars from ticks) is missing the data before the stream started.
        """,
    )
    stale_bar_timeout: dict[
        Resolution | str, Annotated[float, Field(strict=True, gt=0)]
    ] = Field(
        default_factory=dict,
        description="""
            time (in seconds) after a bar's expected completion (bar.end_ts) to wait for any delayed updates before flushing the bar.
            If a resolution has no entry, see get_stale_bar_timeout().
        """,
    )

    @field_serializer("io", when_used="json")
    def _serialize_io(self, io: BaseIO) -> dict[str, str]:
        io_type = type(io)
        return {
            "type": f"{io_type.__module__}.{io_type.__qualname__}",
            "base_path": io.base_path,
        }

    @field_validator("data_source", mode="before")
    @classmethod
    def validate_data_source(cls, v: str | None) -> str | None:
        if v is not None:
            return v.upper()
        return None

    @field_validator("resample", "stale_bar_timeout", mode="before")
    @classmethod
    def validate_resolution_keys(
        cls, v: dict[Resolution | str, Any]
    ) -> dict[Resolution, Any]:
        return {Resolution(resolution): value for resolution, value in v.items()}

    @field_validator("resample", mode="after")
    @classmethod
    def validate_resample(
        cls, v: dict[Resolution, Resolution | str]
    ) -> dict[Resolution, Resolution]:
        resample = {
            resamplee: Resolution(resampler) for resamplee, resampler in v.items()
        }
        for resamplee, resampler in resample.items():
            if not resamplee.is_bar():
                raise ValueError(
                    f'{resamplee=} in "resample" must be a bar resolution (e.g. "1s", "1m", "1h", "1d")'
                )
            if resampler.is_quote():
                raise ValueError(
                    f'{resampler=} in "resample" cannot be a quote resolution'
                )
            # raises early here instead of when pfeed streams the data
            if not resampler > resamplee:
                raise ValueError(
                    f'{resampler=} in "resample" must be finer than {resamplee=}'
                )
        return resample

    @field_validator("stale_bar_timeout", mode="after")
    @classmethod
    def validate_stale_bar_timeout(
        cls, v: dict[Resolution, float]
    ) -> dict[Resolution, float]:
        for resolution, timeout in v.items():
            if not resolution.is_bar():
                raise ValueError(
                    f'{resolution=} in "stale_bar_timeout" must be a bar resolution (e.g. "1s", "1m", "1h", "1d")'
                )
            resolution_in_seconds = resolution.to_seconds()
            if timeout >= resolution_in_seconds:
                raise ValueError(
                    f'{resolution=} {timeout=} in "stale_bar_timeout" must be less than {resolution_in_seconds} seconds'
                )
        return v

    def get_resolutions(self) -> list[Resolution]:
        """Returns the resolutions to resample to (resamplees), the resamplers are only pfeed's source data."""
        return cast("list[Resolution]", list(self.resample.keys()))

    def get_stale_bar_timeout(self, resolution: Resolution) -> float:
        """Returns the user's setting, otherwise a fraction of the bar's duration, see DEFAULT_STALE_BAR_TIMEOUT_RATIO."""
        if resolution in self.stale_bar_timeout:
            return self.stale_bar_timeout[resolution]
        return resolution.to_seconds() * DEFAULT_STALE_BAR_TIMEOUT_RATIO
