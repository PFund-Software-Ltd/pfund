from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    import polars as pl

    from pfund._pfeed_source.component.data_handler import DataArtifactMetadata
    from pfund.backtest.cv.dataset_splits import DataSelection
    from pfund.components._mixins.component_mixin import ComponentMixin
    from pfund.typing import Component

import narwhals as nw
from pfund_blocks.enums import DataCategory

from pfund.components._mixins.base_mixin import ComponentBaseMixin
from pfund.components.bar_dataframe import (
    INDEX_COL as BAR_INDEX_COL,
    KEY_COLS as BAR_KEY_COLS,
    PIVOT_COLS as BAR_PIVOT_COLS,
    aggregate_events_by_bar,
    align_df_to_spine,
    long_bar_df_to_wide,
    pivot_long_to_wide,
    reorder_key_cols,
    tail_bars,
    validate_spine_df,
)
from pfund.enums import ArtifactType


class DataFrameMixin(ComponentBaseMixin):
    @property
    def data_df(self) -> pl.DataFrame:
        return self.get_df(kind="data", data_category=None, window_size=None)

    @property
    def features_df(self) -> pl.DataFrame:
        return self.get_df(kind="features", window_size=None)

    X = features_df

    @property
    def signals_df(self) -> pl.DataFrame:
        return self.get_df(kind="signals", window_size=None)

    @property
    def trading_df(self) -> pl.DataFrame:
        return self.get_df(kind="trading", window_size=None)

    df = trading_df

    @property
    def full_df(self) -> pl.DataFrame:
        return self.get_df(kind="full", window_size=None)

    complete_df = full_df

    def _get_trading_df_stamp(self) -> dict[str, Any]:
        """Full stamp of this component's trading df: static identity + dynamic signal stamp + data selection.

        Computed fresh on demand (never cached before materialization), so it reflects runtime state
        (e.g. a loaded model's weights and direct children's signal digests).
        """
        from pfund.backtest.cv.dataset_splits import DataSelection

        component = cast("ComponentMixin", self)
        return {
            **component.get_artifact_stamp(),
            **component._get_signal_stamp(),
            "data_selection": DataSelection(
                data_start=self.context.data_start,
                data_end=self.context.data_end,
            ),
        }

    def load_df(self) -> pl.LazyFrame:
        """Reads back the trading df saved by save_df(), i.e. the component's data artifact.

        Returns the df, the component's trading df in memory is left as is.
        Sets the component's signal columns to the names the df was written with, see DataArtifactMetadata.signal_cols.

        Raises:
            FileNotFoundError: the trading df isn't stored.
            StaleArtifactError: the trading df was written with a different setup, code, data range,
                child signals or model, see _get_trading_df_stale_reason().
        """
        from pfund.errors import StaleArtifactError

        component = cast("Component", self)
        data, metadata = self._feed.load_artifact(
            component, ArtifactType.data, include_metadata=True
        )
        if data is None:
            raise FileNotFoundError(
                f"no saved trading df found for '{self.name}'; call save_df() first"
            )
        metadata = cast("DataArtifactMetadata | None", metadata)
        if reason := self._get_trading_df_stale_reason(metadata):
            raise StaleArtifactError(
                f"'{self.name}' saved trading df is stale: {reason}"
            )
        assert metadata is not None
        if metadata.signal_cols:
            component.set_signal_cols(metadata.signal_cols)
        return cast("pl.LazyFrame", data)

    def _get_trading_df_stale_reason(
        self, metadata: DataArtifactMetadata | None
    ) -> str | None:
        """Why the trading df stamped with `metadata` is stale, None if it isn't.

        Checks static identity and direct children's signal digests via `_get_stale_reason()`,
        then compares data range and (on BaseModel) `model_sha256` against `_get_trading_df_stamp()`.
        """
        if metadata is None:
            return "it has no stamp"
        component = cast("Component", self)
        stamp = self._get_trading_df_stamp()
        if reason := component._get_stale_reason(
            metadata, current_child_digests=stamp["child_signal_digests"]
        ):
            return reason
        current_selection: DataSelection = stamp["data_selection"]
        stamped_selection = metadata.data_selection
        if stamped_selection is None:
            return (
                "it has no data selection stamp (the engine runs "
                + f"{current_selection.data_start} -> {current_selection.data_end})"
            )
        if stamped_selection != current_selection:
            stamped_range = (stamped_selection.data_start, stamped_selection.data_end)
            current_range = (current_selection.data_start, current_selection.data_end)
            if stamped_range != current_range:
                return (
                    f"it was computed on the data range {stamped_range[0]} -> {stamped_range[1]}, "
                    + f"the engine runs {current_range[0]} -> {current_range[1]}"
                )
            if stamped_selection.split_recipe != current_selection.split_recipe:
                return (
                    f"it was computed under dataset_splits {stamped_selection.split_recipe!r}, "
                    + f"the engine runs {current_selection.split_recipe!r}"
                )
            return (
                f"it was computed on split {(stamped_selection.part, stamped_selection.fold)!r}, "
                + f"the active split is {(current_selection.part, current_selection.fold)!r}"
            )
        if "model_sha256" in stamp:
            current_model_sha256: str | None = stamp["model_sha256"]
            if current_model_sha256 is None:
                return "its weights are not a saved model (not loaded, or changed since the last load/save), so its signals can't be verified"
            if metadata.model_sha256 != current_model_sha256:
                return "its signals were predicted by another model than the loaded one, e.g. it was trained again since"
        return None

    def _has_signals(self) -> bool:
        """True if the trading df is a complete one (features + signals), i.e. every signal column is in it.

        Not before signals are computed, e.g. the df is still the features df, or signal_cols are not set yet.
        """
        df = self.store._df
        signal_cols = self._signal_cols
        return (
            df is not None
            and bool(signal_cols)
            and all(col in df.columns for col in signal_cols)
        )

    def save_df(self) -> None:
        """Saves the component's trading df as its data artifact, read back by load_df().

        Raises:
            RuntimeError: the trading df has no signals yet, e.g. it is still the features df, see _has_signals().
        """
        if not self._has_signals():
            raise RuntimeError(
                f"'{self.name}' trading df has no signals yet (signal_cols={self._signal_cols}), "
                + "compute them before save_df()"
            )
        component = cast("Component", self)
        component._assert_child_signals_saved("trading df")
        self._feed.save_artifact(
            component,
            ArtifactType.data,
            artifact=self.get_df(kind="trading"),
        )
        component._log_artifact(ArtifactType.data)

    def get_df(
        self,
        *,
        kind: Literal["data", "features", "signals", "trading", "full"] = "full",
        data_category: DataCategory | str | None = DataCategory.MARKET_DATA,
        window_size: int | None = None,
    ) -> pl.DataFrame:
        """Returns one of the stored dataframes in either trading store or data stores.

        Args:
            kind: Which frame to return.
                - 'data': input dataframe from a data store (e.g. market data, news).
                - 'features': features used by this component (signals from child components), features part in trading_df
                - 'signals': signals generated by this component, signals part in trading_df
                - 'trading': trading_df = features + signals
                - 'full': full_df = data_df (merged data dfs from different categories) + trading_df (features + signals)
            data_category: For kind='data', which data category to return.
                If None, return a merged data_df from all data categories.
                Ignored when kind != 'data'.
                Defaults to market data.
            window_size: Number of most recent rows to return.
                Defaults to None, i.e. return the whole dataframe.
        """
        if kind == "data":
            if data_category is not None:
                store = self._databoy.get_data_store(data_category)
                df = store.get_df(window_size=window_size)
            else:
                data_dfs = {
                    category: nw.from_native(data_store.get_df(with_metadata=False))
                    for category, data_store in self.data_stores.items()
                    if data_store.get_datas() and data_store._df is not None
                }
                if not data_dfs:
                    raise RuntimeError(f"{self.name} data df is not ready")
                merged_data_df = cast(
                    "pl.DataFrame", self._build_data_df(data_dfs).to_native()
                )
                # trim after merging, so all categories cover the same last N bars
                df = (
                    merged_data_df
                    if window_size is None
                    else tail_bars(merged_data_df, window_size)
                )
        elif kind in ("features", "signals", "trading"):
            df = self.store.get_df(kind=kind, window_size=window_size)
        elif kind == "full":
            df = self._build_full_df()
            if window_size is not None:
                df = tail_bars(df, window_size)
        else:
            raise ValueError(f"Invalid {kind=} for component {self.name}")
        return df

    def _build_full_df(self) -> pl.DataFrame:
        """Builds full_df = data_df (merged data dfs from different categories) + trading_df (features + signals).

        Covers every bar of both frames (full join), in the component's df_form.
        Components that derive their spine from child components (no data stores) return trading_df directly.
        """
        has_data = any(
            data_store.get_datas() and data_store._df is not None
            for data_store in self.data_stores.values()
        )
        if not has_data:
            return self.get_df(kind="trading", window_size=None)

        data_df = self.get_df(kind="data", data_category=None)

        # Data stores are canonically long-form. full_df follows the
        # component's configured form, just like its trading dataframe.
        if self.df_form == "wide":
            data_df = cast(
                "pl.DataFrame",
                long_bar_df_to_wide(nw.from_native(data_df)).to_native(),
            )

        trading_df: pl.DataFrame | None = self.store._df
        join_cols = BAR_KEY_COLS if self.df_form == "long" else [BAR_INDEX_COL]

        if trading_df is None:
            df = data_df
        else:
            missing_join_cols = [
                col
                for col in join_cols
                if col not in data_df.columns or col not in trading_df.columns
            ]
            if missing_join_cols:
                raise ValueError(
                    f"Cannot build {self.name}'s full df; data_df and "
                    + f"trading_df must both contain key columns {join_cols}, "
                    + f"missing {missing_join_cols}"
                )

            # Data configured as features is present in both frames. Keep
            # the canonical data-store copy and remove the duplicate from
            # trading_df before joining features and signals onto it.
            overlapping_value_cols = [
                col
                for col in trading_df.columns
                if col not in join_cols and col in data_df.columns
            ]
            trading_df = trading_df.drop(overlapping_value_cols)
            df = data_df.join(trading_df, on=join_cols, how="full", coalesce=True)

        df = cast(
            "pl.DataFrame",
            reorder_key_cols(
                nw.from_native(df.sort(join_cols)), df_form=self.df_form
            ).to_native(),
        )
        return df

    def _build_data_df(
        self, data_dfs: dict[DataCategory, nw.DataFrame[Any]]
    ) -> nw.DataFrame[Any]:
        """Enrich the component's primary-resolution market-data spine.

        Args:
            data_dfs: Narwhals dataframes per data category. All dataframes must
                be in long form, without metadata columns, i.e. from
                data_store.get_df(with_metadata=False).
        """
        market_category = DataCategory.MARKET_DATA
        if market_category not in data_dfs:
            raise ValueError(
                f"Market data is required as the bar spine for {self.name}"
            )

        data_dfs = dict(
            data_dfs
        )  # shallow copy, so pop() doesn't mutate the caller's dict
        market_df = data_dfs.pop(market_category)
        data_df = market_df

        for category, contributor_df in data_dfs.items():
            category_name = category.value.lower().removesuffix("_data")
            event_time_col = f"{category_name}_date"
            events_col = f"{category_name}_events"
            count_col = f"{category_name}_count"

            if "date" not in contributor_df.columns:
                raise ValueError(
                    f"{category.value} dataframe is missing its event 'date' column"
                )
            if event_time_col in contributor_df.columns:
                raise ValueError(
                    f"{category.value} dataframe already contains reserved column "
                    + repr(event_time_col)
                )

            contributor_df = contributor_df.rename({"date": event_time_col})
            aligned_df = align_df_to_spine(
                market_df,
                contributor_df,
                mode="event",
                time_col=event_time_col,
                broadcast_null_products=True,
            )
            aggregated_df = aggregate_events_by_bar(
                aligned_df,
                events_col=events_col,
                count_col=count_col,
            )
            data_df = data_df.join(
                aggregated_df,
                on=BAR_KEY_COLS,
                how="left",
            ).with_columns(nw.col(count_col).fill_null(0))

        return data_df.sort(BAR_KEY_COLS)

    def _build_spine_df(self) -> nw.DataFrame[Any]:
        """Build the bar spine that child signals are joined onto.

        The component's own data establishes the spine when present: market
        data provides the bars, and data configured as features is included
        as columns (market data's value columns are kept only if market data
        is itself configured as features). Otherwise, the spine is the union
        of same-resolution child signals' key columns.

        Returns the spine in the component's df form.
        """
        data_dfs = {
            category: nw.from_native(data_store.get_df(with_metadata=False))
            for category, data_store in self.data_stores.items()
            # NOTE: market data df is ALWAYS included to create the "spine" of the df
            if (category == DataCategory.MARKET_DATA or data_store.data_as_features)
            and data_store.get_datas()
        }
        if data_dfs:
            df = self._build_data_df(data_dfs)
            market_data_store = self.market_data_store
            # if data columns aren't considered as features, drop everything, keep the spine only
            if not market_data_store.data_as_features:
                market_data_df = market_data_store.get_df()
                market_data_cols = [
                    col
                    for col in market_data_df.columns
                    if col not in BAR_KEY_COLS + market_data_store.METADATA_COLS
                ]
                df = df.drop(market_data_cols, strict=False)

            validate_spine_df(df)
            if self.df_form == "wide":
                df = long_bar_df_to_wide(df)
        else:
            children_signals = [
                (
                    child,
                    nw.from_native(
                        child.store.get_df(kind="signals", window_size=None)
                    ),
                )
                for child in self.components
            ]
            spine_cols = BAR_KEY_COLS if self.df_form == "long" else [BAR_INDEX_COL]
            spine_dfs = [
                child_signals.select(spine_cols)
                for child, child_signals in children_signals
                if child.resolution.is_strict_equal(self.resolution)
                and (self.df_form == "wide" or child.df_form == "long")
            ]
            if not spine_dfs:
                required_child = (
                    "same-resolution child signals"
                    if self.df_form == "wide"
                    else "same-resolution long-form child signals"
                )
                raise ValueError(
                    f"{self.name} has no data or {required_child} to establish "
                    + "its bar spine"
                )
            df = nw.concat(spine_dfs).unique().sort(spine_cols)

            if self.df_form == "long":
                validate_spine_df(df)

        return df

    def _build_features_df(self) -> nw.DataFrame[Any]:
        """Build this component's historical feature frame.

        The component's own data establishes its receiving bar spine when
        present. Otherwise, same-resolution child signals establish the spine.
        Each child component's signal dataframe is then aligned to that spine
        and merged as feature columns. Once established, child signals can add
        values but cannot add rows to the receiving universe.

        Strictly equal resolutions use exact alignment; other resolutions use
        close-time as-of alignment. Long-form child signals are aligned per
        product. Wide-form child signals are aligned as one cross-sectional
        date stream and are broadcast by date when the receiver is long-form.
        """

        df = self._build_spine_df()

        for child in self.components:
            child_signals = nw.from_native(
                child.store.get_df(kind="signals", window_size=None)
            )
            alignment_mode = (
                "exact" if child.resolution.is_strict_equal(self.resolution) else "asof"
            )
            if self.df_form == "long" and child.df_form == "long":
                join_cols = BAR_KEY_COLS
                child_signals = align_df_to_spine(
                    df,
                    child_signals,
                    mode=alignment_mode,
                )
            # align long child signals to wide parent
            elif self.df_form == "wide" and child.df_form == "long":
                join_cols = [BAR_INDEX_COL]
                # A wide parent has no product rows on which to perform an as-of
                # join. Temporarily expand its receiving dates across the child's
                # products, align each product stream independently, then pivot the
                # aligned result back to the parent's wide form.
                child_products = child_signals.select("product").unique()
                alignment_spine = (
                    df.select(BAR_INDEX_COL)
                    .unique()
                    .join(child_products, how="cross")
                    .with_columns(nw.lit(str(self.resolution)).alias("resolution"))
                    .select(BAR_KEY_COLS)
                )
                aligned_signals = align_df_to_spine(
                    alignment_spine,
                    child_signals,
                    mode=alignment_mode,
                )
                child_signals = pivot_long_to_wide(
                    aligned_signals,
                    index_col=BAR_INDEX_COL,
                    pivot_cols=BAR_PIVOT_COLS,
                )
            # align wide child signals
            else:
                join_cols = [BAR_INDEX_COL]
                # A wide dataframe is one cross-sectional stream keyed by date.
                # Add a synthetic product and the known component resolutions so
                # the canonical bar aligner can apply the same close-time rules.
                wide_stream = "__wide_stream__"
                alignment_spine = (
                    df.select(BAR_INDEX_COL)
                    .unique()
                    .with_columns(
                        nw.lit(wide_stream).alias("product"),
                        nw.lit(str(self.resolution)).alias("resolution"),
                    )
                )
                alignment_contributor = child_signals.with_columns(
                    nw.lit(wide_stream).alias("product"),
                    nw.lit(str(child.resolution)).alias("resolution"),
                )
                child_signals = align_df_to_spine(
                    alignment_spine,
                    alignment_contributor,
                    mode=alignment_mode,
                ).drop(BAR_PIVOT_COLS)

            child_value_cols = [
                col for col in child_signals.columns if col not in join_cols
            ]
            conflicting_cols = [col for col in child_value_cols if col in df.columns]
            if conflicting_cols:
                raise ValueError(
                    f"child signal columns already exist in {self.name}'s features: "
                    + f"{conflicting_cols}"
                )
            df = df.join(
                child_signals,
                on=join_cols,
                how="left",
            )

        spine_cols = BAR_KEY_COLS if self.df_form == "long" else [BAR_INDEX_COL]
        return reorder_key_cols(df.sort(spine_cols), df_form=self.df_form)
