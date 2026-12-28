from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

if TYPE_CHECKING:
    import polars as pl
    from pfeed.dataflow.result import RunResult
    from pfund_blocks.entities.products.product_base import BaseProduct
    from pfund_blocks.resolution import Resolution
    from pfund_blocks.typing import ProductName, ResolutionRepr

    from pfund.databoy import DataBoy

import time
from collections import defaultdict
from functools import partial

import narwhals as nw
from pfeed.enums import DataAccessType
from pfeed.market.feed import MarketFeed
from pfund_blocks.datas import BarData, MarketData, QuoteData, TickData
from pfund_blocks.enums.env import Environment
from pfund_blocks.resolution import Resolution

from pfund.components.bar_dataframe import (
    KEY_COLS,
    reorder_key_cols,
    validate_spine_df,
)
from pfund.data_config import DataConfig
from pfund.stores.base_data_store import BaseDataStore


class MarketDataStore(BaseDataStore[MarketData, MarketFeed]):
    METADATA_COLS: ClassVar[list[str]] = ["source_type"]

    def __init__(self, databoy: DataBoy):
        super().__init__(databoy)
        self._datas: dict[ProductName, dict[ResolutionRepr, MarketData]] = defaultdict(
            dict
        )

    def get_data(
        self, product: ProductName, resolution: Resolution | ResolutionRepr
    ) -> MarketData | None:
        if product not in self._datas:
            return None
        if isinstance(resolution, Resolution):
            resolution = repr(resolution)
        return self._datas[product].get(resolution, None)

    def get_datas(self) -> list[MarketData]:
        # sort to make the output deterministic
        return sorted(
            set(
                data
                for data_per_resolution in self._datas.values()
                for data in data_per_resolution.values()
            ),
            key=lambda data: (data.product.name, repr(data.resolution)),
        )

    def _add_data(
        self,
        product: BaseProduct,
        resolution: Resolution,
        config: DataConfig,
    ) -> MarketData:
        data = self.get_data(product.name, resolution)
        if data is not None:
            return data
        data = self.create_data(product=product, resolution=resolution, config=config)
        self._datas[product.name][repr(resolution)] = data
        # all the product's data share the same resolved config, since a product is added once
        self._configs[data] = config
        return data

    @staticmethod
    def _validate_resolutions(resolutions: list[Resolution]) -> None:
        """Raises if the resolutions together are not supported, e.g. more than one tick resolution."""
        quote_resolution_exists = False
        tick_resolution_exists = False
        for resolution in resolutions:
            if resolution.is_quote():
                if quote_resolution_exists:
                    raise ValueError("only one quote resolution is supported")
                quote_resolution_exists = True
            elif resolution.is_tick():
                if tick_resolution_exists:
                    raise ValueError("only one tick resolution is supported")
                tick_resolution_exists = True
            # REVIEW: support week, month, year?
            elif resolution.is_week() or resolution.is_month() or resolution.is_year():
                raise ValueError(
                    f"{resolution=} is not supported, resolution is at least daily"
                )

    def add_data(
        self,
        product: BaseProduct,
        resolutions: list[Resolution | str] | None = None,
        config: DataConfig | None = None,
        as_features: bool = True,
    ) -> list[MarketData]:
        """Adds the product's market data for the requested resolutions.

        A product is added once, with all its resolutions and its config in one call.

        Raises:
            ValueError: if the product has already been added,
                or if as_features differs from a previous call.
        """
        if product.name in self._datas:
            raise ValueError(
                f"{product.name} has already been added, add all its resolutions in one add_data() call"
            )
        self._set_data_as_features(as_features)
        config = config or DataConfig()
        if config.data_source is None:
            # the product's trading venue is the data source unless one is specified,
            # copied so a config shared across products (e.g. different venues) is not mutated
            config = config.model_copy(update={"data_source": product.source})
        data_resolutions: list[Resolution] = list(
            dict.fromkeys(
                [
                    self._component.resolution,
                    *(Resolution(r) for r in resolutions or []),
                    *config.get_resolutions(),
                ]
            )
        )
        self._validate_resolutions(data_resolutions)

        # a bar resolution the venue doesn't stream is resampled by pfeed, tick/quote data can't be
        supported_resolutions = self._component._get_streaming_resolutions(product)
        for resolution in data_resolutions:
            if not resolution.is_bar() and resolution not in supported_resolutions:
                raise ValueError(f"{resolution=} is not supported by {product.source}")

        datas: list[MarketData] = [
            self._add_data(product, resolution, config)
            for resolution in data_resolutions
        ]
        return datas

    def create_data(
        self,
        product: BaseProduct,
        resolution: Resolution,
        config: DataConfig,
    ) -> MarketData:
        """
        Args:
            config: the product's resolved data config, the data takes its settings from it (e.g. data_source).
        """
        # where the data comes from, filled in with the product's trading venue in add_data() if not specified
        assert config.data_source is not None, (
            "data_source must be resolved in add_data()"
        )
        source = config.data_source
        origin = config.data_origin
        if resolution.is_bar():
            return BarData(
                product=product,
                resolution=resolution,
                source=source,
                origin=origin,
            )
        elif resolution.is_quote():
            return QuoteData(
                product=product, resolution=resolution, source=source, origin=origin
            )
        elif resolution.is_tick():
            return TickData(
                product=product, resolution=resolution, source=source, origin=origin
            )
        else:
            raise ValueError(f"Unsupported resolution: {resolution}")

    # FIXME
    def update_quote(self, update: dict[str, Any]):
        data = self.get_data(update["product"], update["resolution"])
        if data is None:
            return
        # TODO: live trading, MarketData has update() instead of on_update()
        data.on_update(  # ty: ignore[missing-attribute]
            update["bids"], update["asks"], update["ts"], **update["extra"]
        )
        self._databoy._deliver(data)

    # FIXME
    def update_tick(self, update: dict[str, Any]):
        data = self.get_data(update["product"], update["resolution"])
        if data is None:
            return
        # TODO: live trading, MarketData has update() instead of on_update()
        data.on_update(  # ty: ignore[missing-attribute]
            price=update["price"],
            volume=update["volume"],
            ts=update["ts"],
            msg_ts=update["msg_ts"],
            extra=update["extra"],
        )
        self._databoy._deliver(data)

    def update_bar(self, update: dict[str, Any]):
        """update bar data from streaming message
        if ready, deliver the bar data to databoy
        """
        # TODO: use DataConfig.skip_first_bar here when this is rewritten,
        # i.e. remember per data whether its first closed bar has been seen, and don't _deliver() it if skip_first_bar is True

        def _update_data(data: MarketData):
            # TODO: live trading, MarketData has update() instead of on_update()
            data.on_update(  # ty: ignore[missing-attribute]
                o=update["open"],
                h=update["high"],
                l=update["low"],
                c=update["close"],
                v=update["volume"],
                ts=update["ts"],
                msg_ts=update["msg_ts"],
                extra=update["extra"],
                is_incremental=update["is_incremental"],
            )

        data = self.get_data(update["product"], update["resolution"])
        # NOTE: when not using zeromq, ALL msgs are passed to all components.
        # If this component didn't subscribe to this data (via add_data()), get_data() returns None and the update is skipped.
        if data is None:
            return
        if not update["is_incremental"]:
            _update_data(data)
            self._databoy._deliver(data)
        else:
            # deliver the closed bar before update() clears it for the next bar.
            # NOTE: `not data.is_closed()` guard is necessary because data could be already closed after an non-incremental update
            # TODO: live trading, MarketData has no is_closed(), a bar is closed by BarData.update() or close()
            was_open = not data.is_closed()  # ty: ignore[missing-attribute]
            has_now_reached_end = was_open and data.is_closed(  # ty: ignore[missing-attribute]
                now=update["ts"] or update["msg_ts"] or time.time()
            )
            if was_open and has_now_reached_end:
                self._databoy._deliver(data)
                _update_data(data)
            else:
                _update_data(data)
                if self.get_config(data).push_incomplete_bar:
                    self._databoy._deliver(data)

    # TODO: trim data df, using sth like max_rows in component, but should be set in engine settings
    def update_df(self, data: MarketData):
        print("***update_df", data)
        print("***update_df", self._df)

    def _should_cache_resampled(
        self, feed: MarketFeed[Any, Any, Any, Literal[True]]
    ) -> bool:
        """Determine if the retrieved data should be cached to the CURATED layer."""
        engine_settings = self._component.context.settings
        setting = engine_settings.cache_materialized_data
        if setting is True:
            return True
        if setting is False:
            return False
        # 'auto': cache only when resampling actually occurred
        request = feed._get_current_request()
        return request.data_resolution != request.target_resolution

    def materialize(self):
        """Materializes market data by loading from storage, with optional auto-download fallback.

        For each registered data feed, first checks the cache for previously resampled data.
        If not cached, retrieves from pfeed's data lakehouse, optionally caching the result.
        If any date is missing and `auto_download_data` is enabled in settings, downloads the span
        from the first to the last missing date from source, then retrieves the full range again.

        Raises:
            DataNotFoundError: If any date is missing and auto-download is disabled,
                or if the data source is paid-by-usage (auto-download of paid data is not allowed),
                or if dates are still missing after the download.
        """
        # A model/feature may derive its spine from same-resolution children and
        # therefore have no market data store entries of its own.
        if not self.get_datas():
            self._df = None
            return

        import polars as pl
        from pfeed.enums import DataLayer
        from pfeed.errors import DataNotFoundError, MissingDatesError
        from pfeed.registry import get_source

        dfs: list[pl.LazyFrame] = []
        engine_context = self._component.context
        settings = engine_context.settings
        start_date, end_date = engine_context.data_start, engine_context.data_end

        component = self._component
        primary_resolution = component.resolution
        products = list(component.products.values())
        # one pfeed data source per data.source, shared by the products using it
        sources: dict[str, Any] = {}
        for product in products:
            # only materialize data with primary resolution
            data = self.get_data(product.name, primary_resolution)
            if data is None:
                raise Exception(
                    f"{product.name} {primary_resolution} data has not been added"
                )
            assert isinstance(data, BarData), (
                f"primary resolution data must be BarData, got {type(data)}"
            )
            data_config = self.get_config(data)
            if data.source not in sources:
                sources[data.source] = get_source(data.source)(pipeline_mode=True)
            data_source = sources[data.source]
            if hasattr(data_source, "market_feed"):
                feed = cast(
                    "MarketFeed[Any, Any, Any, Literal[True]]", data_source.market_feed
                )
                feed.set_num_workers(data_config.num_batch_workers)
            else:
                raise ValueError(
                    f"data source {data_source.name} has no market feed, cannot materialize {data.product.name} {data.resolution} data"
                )
            self._logger.debug(
                f"Materializing market data {data.product.name} {data.resolution}..."
            )
            product, symbol = str(data.product.basis), data.product.symbol
            product_specs = data.product.specs
            io_for_caching = self._create_io_for_caching()
            requires_resampling = data.resolution in data_config.resample
            retrieve = partial(
                feed.retrieve,
                env=Environment.BACKTEST,
                product=product,
                resolution=data.resolution,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                data_origin=data.origin,
                dataflow_per_date=bool(
                    requires_resampling and data_config.num_batch_workers
                ),
                **product_specs,
            )

            # check cache first for previously resampled data
            if settings.cache_materialized_data is not False:
                # cache is best-effort: a miss/partial hit/failure just falls through to original storage.
                # a partial cache must not shadow the original storage, which may have the full date range
                try:
                    cache_feed = retrieve(
                        io=io_for_caching,
                        data_layer=DataLayer.CURATED,
                        raise_on_missing_data=True,
                    )
                except MissingDatesError as err:
                    self._logger.debug(
                        f"cached data for {data.product.name} {data.resolution} is missing {len(err.missing_dates)} dates, ignoring the cache"
                    )
                else:
                    result: RunResult = cache_feed.run()
                    if result.failed:
                        self._logger.debug(
                            f"failed to load cached data for {data.product.name} {data.resolution}: {result.errors}"
                        )
                    _df: pl.LazyFrame | None = result.data
                    # a failed per-date dataflow leaves the cached data partial too
                    if _df is not None and not result.failed:
                        dfs.append(
                            self._standardize_df(_df, product_name=data.product.name)
                        )
                        continue

            # cache miss or caching disabled, retrieve from original storage
            # raise_on_missing_data checks storage before reading, so partially stored data is never used as if complete
            try:
                storage_feed = retrieve(io=data_config.io, raise_on_missing_data=True)
            except MissingDatesError as err:
                missing_dates = err.missing_dates
                missing_msg = (
                    f"{data.product.name} {data.resolution} is missing {len(missing_dates)} dates "
                    + f"from {start_date} to {end_date} in {data_config.io}"
                )
                if not settings.auto_download_data:
                    raise DataNotFoundError(
                        f"{missing_msg}, and 'auto_download_data' is disabled in settings, "
                        + "please enable it in engine settings or use 'pfeed' to download the data manually."
                    ) from err
                # PAID data cannot be downloaded automatically, user must download it manually
                if data_source.metadata.access_type == DataAccessType.PAID_BY_USAGE:
                    raise DataNotFoundError(
                        f"{missing_msg}, and auto-downloading PAID data from {feed.data_source.name} is NOT allowed"
                    ) from err

                # download takes one date range, so dates already stored between missing ones are downloaded again
                download_start, download_end = min(missing_dates), max(missing_dates)
                self._logger.warning(
                    f"{missing_msg}, auto-downloading {download_start} to {download_end} "
                    + f"from {feed.data_source.name} to {data_config.io} at {data_config.io.base_path} ..."
                )
                download_result: RunResult = feed.download(
                    product=product,
                    resolution=data.resolution,
                    symbol=symbol,
                    start_date=download_start,
                    end_date=download_end,
                    data_origin=data.origin,
                    io=data_config.io,
                    **product_specs,
                ).run()
                # critical: the full range is required, so dates still missing after the download must raise
                try:
                    storage_feed = retrieve(
                        io=data_config.io, raise_on_missing_data=True
                    )
                except MissingDatesError as still_missing:
                    raise DataNotFoundError(
                        f"{data.product.name} {data.resolution} is still missing {len(still_missing.missing_dates)} dates "
                        + f"after downloading from {feed.data_source.name}: {still_missing}"
                        + (
                            f", download errors: {download_result.errors}"
                            if download_result.errors
                            else ""
                        )
                    ) from still_missing

            result: RunResult = storage_feed.load(
                io=io_for_caching if self._should_cache_resampled(feed) else None,
                data_layer=DataLayer.CURATED,
            ).run()
            if result.failed:
                self._logger.warning(
                    f"failed to retrieve data for {data.product.name} {data.resolution}: {result.errors}"
                )
            # critical: every date is stored, so a read without data must raise
            _df: pl.LazyFrame | None = result.data
            if _df is None:
                raise DataNotFoundError(
                    f"Failed to retrieve data for {data.product.name} {data.resolution}"
                    + (f": {result.errors}" if result.errors else "")
                )
            dfs.append(self._standardize_df(_df, product_name=data.product.name))

        # concat just stacks per-(product, resolution) frames; sort by KEY_COLS
        # (date-leading) so _df holds a deterministic, date-ascending invariant
        # for every downstream consumer (get_df, merge_data_dfs, features_df)
        df = pl.concat(dfs).sort(KEY_COLS).collect()

        # bar_dataframe's helpers are still narwhals, wrap only to call them
        nw_df = nw.from_native(df)
        validate_spine_df(nw_df)
        self._df = reorder_key_cols(nw_df).to_native()

    # TODO:
    def flush_stale_bars(self):
        """Flush stale bars from the in-memory buffer."""
        pass

    # TODO:
    def rehydrate_from_datalake(self):
        """Load data from pfeed's data lakehouse when:
        - theres missing data, load streaming data from pfeed (data has been recorded in pfeed)
        - EOD data is available, replace SourceType.STREAM (live data) with SourceType.BATCH (official EOD data)
        """
        pass
