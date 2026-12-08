from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

from collections.abc import Callable

if TYPE_CHECKING:
    from pathlib import Path

    from pfeed.io.blob_io import BlobIO
    from pfeed.io.table_io import TableIO, VacuumResult
    from pfund_blocks.datas import BarData

    from pfund._pfeed_source.component.data_model import DataArtifact
    from pfund.typing import ColumnName, Component

    # a component's split and mode dirs, see ArtifactMixin._get_split_dirs() and _get_mode_dirs()
    type ArtifactDirs = tuple[str, ...]

import datetime

import polars as pl

from pfund.components.bar_dataframe import KEY_COLS
from pfund.enums import ArtifactType
from pfund.signals import Signals


class TradingStore:
    def __init__(self, component: Component):
        self._component: Component = component
        # trading_df = [features_df] + [signals_df], in the component's df_form:
        # vectorized backtesting constructs it from the component's data and
        # child signals; event-driven/live execution fills it incrementally;
        # materialize() rehydrates the component's own persisted trading_df.
        self._df: pl.DataFrame | None = None
        # child components signals = component's feature columns
        self._features: dict[ColumnName, Any] = {}
        # one datalake per split and backtest mode, keyed by their dirs, see datalake
        self._datalakes: dict[ArtifactDirs, TableIO] = {}
        # builds the datalake of a split from its DataArtifact.artifact_dir, set by setup_lakehouse()
        self._datalake_factory: Callable[[Path], TableIO] | None = None
        self._blob_io: BlobIO | None = None

    @property
    def logger(self):
        return self._component.logger

    @property
    def datalake(self) -> TableIO:
        """The datalake of the component's current split, e.g. its split=721_1d/train/mode=vectorized/trading_df dir.

        The split changes with engine.use_split(), so the datalake isn't fixed:
        it's resolved on each access, and built once per split.
        """
        assert self._datalake_factory is not None, "lakehouse has not been set up"
        component = self._component
        artifact_dirs = (
            *component._get_split_dirs().values(),
            *component._get_mode_dirs().values(),
        )
        if artifact_dirs not in self._datalakes:
            data_model = component._feed.create_data_model(component, ArtifactType.data)
            artifact_dir = cast("DataArtifact", data_model).artifact_dir
            self._datalakes[artifact_dirs] = self._datalake_factory(artifact_dir)
        return self._datalakes[artifact_dirs]

    @property
    def blob_io(self) -> BlobIO:
        assert self._blob_io is not None, "blob_io has not been initialized"
        return self._blob_io

    def setup_lakehouse(self) -> None:
        """Creates the blob IO and configures the table IO, built per split on first access, see datalake.

        Called after the component's name is final, it is in the datalake's path:
        - <lakehouse_path>/<PFundBaseDataModel.RUNS_DIR_NAME>: the blob IO, with plain dataset dirs, i.e. runs/BACKTEST/...
        - <lakehouse_path>/<DataArtifact.artifact_dir>: the component's datalake of a split,
          e.g. <component_path>/split=721_1d/train/mode=vectorized/trading_df
        lakehouse_path is the context's, see BaseEngineContext._resolve_lakehouse_path().
        """
        import posixpath

        from pfeed.io.blob_io import BlobIO

        from pfund._pfeed_source.base.data_model import PFundBaseDataModel

        context = self._component.context
        datalake = self._component.settings.datalake
        if datalake is None:
            import pfeed as pe

            DataLakeIO = pe.DuckLakeIO
            options = {}
        else:
            import inspect

            DataLakeIO = type(datalake)
            options = {
                name: getattr(datalake, f"_{name}")
                for name in inspect.signature(DataLakeIO.__init__).parameters
                if name not in ("self", "base_path")
            }
        lakehouse_path = context.lakehouse_path

        # DuckLakeIO creates its catalog (pfeed.db) on construction, so it's deferred to the first access of a split
        def datalake_factory(artifact_dir: Path) -> TableIO:
            return DataLakeIO(
                base_path=posixpath.join(lakehouse_path, artifact_dir.as_posix()),
                **options,
            )

        self._datalake_factory = datalake_factory
        self._blob_io = BlobIO(
            base_path=posixpath.join(lakehouse_path, PFundBaseDataModel.RUNS_DIR_NAME),
            hive_dataset_dirs=False,
        )

    def has_updated(self, data: BarData) -> bool:
        """Return whether the trading dataframe already contains ``data``'s bar.

        Long-form dataframes preserve the complete bar key
        ``(date, product, resolution)``. Wide-form dataframes fold ``product``
        and ``resolution`` into value-column names, so their row key is only
        ``date``.
        """
        df = self._df
        if df is None or df.is_empty():
            return False

        component = self._component
        if component.df_form == "long":
            predicate = (
                (pl.col(self.INDEX_COL) == data.start_dt)
                & (pl.col("product") == data.product.name)
                & (pl.col("resolution") == str(data.resolution))
            )
        elif component.df_form == "wide":
            predicate = pl.col(self.INDEX_COL) == data.start_dt
        else:
            raise ValueError(f"unsupported dataframe form {component.df_form!r}")

        return not df.filter(predicate).is_empty()

    def set_df(self, df: pl.DataFrame):
        """Sets the trading df, it may be features only, e.g. before signals are computed, see component._has_signals()."""
        self._df = df

    def get_df(
        self,
        kind: Literal["features", "signals", "trading"] = "trading",
        window_size: int | None = None,
    ) -> pl.DataFrame:
        """
        Args:
            kind: Which part of the trading_df to return.
                - "features": the features used to compute signals
                - "signals": the computed signals
                - "trading": the full trading DataFrame
            window_size: Number of most recent rows to return.
        """
        df = self._df
        component = self._component
        if df is None:
            raise RuntimeError(f"{component.name} trading df is not ready")
        if kind != "trading":
            columns = df.columns
            # signal cols are locked on first signalize(); intersect with columns because they
            # may be locked but not yet written (e.g. features materialized, _forward not run yet)
            signal_cols = [col for col in component._signal_cols if col in columns]
            if kind == "signals":
                if not signal_cols:
                    raise RuntimeError(
                        f"{component.name} has no signals or signal_cols is empty ({signal_cols=}) in its trading df yet"
                    )
                # only KEY_COLS actually present are real keys (wide form folds pivot cols into value-column names)
                key_cols = [col for col in KEY_COLS if col in columns]
                df = df.select(key_cols + signal_cols)
            else:  # features
                df = df.select([col for col in columns if col not in signal_cols])
        if window_size is not None:
            df = df.tail(window_size)
        return df

    def get_signals(self, data: BarData) -> Signals | None:
        df = self._df
        if df is None:
            return None

        if self._component.df_form == "long":
            predicate = (
                (pl.col("date") == data.start_dt)
                & (pl.col("product") == data.product.name)
                & (pl.col("resolution") == str(data.resolution))
            )
        else:
            predicate = pl.col("date") == data.start_dt

        row = df.filter(predicate).head(1)
        if row.is_empty():
            return None

        signal_cols = [
            col for col in self._component._signal_cols if col in row.columns
        ]
        if not signal_cols:
            return None

        return Signals({col: row.item(0, col) for col in signal_cols})

    # TODO: need to handle if data_as_features is True, i.e. if data is also a feature
    # TODO: check if the data.is_closed() is False (incomplete bar)
    #   if thats true, it means user manually calls forward(), need to mark it in the df
    def update_df(self, signals: Signals, data: BarData):
        """Upserts signals into the current bar's row of the trading df.

        Called once per contributor per closed bar — each child component's signals
        (this component's features), then this component's own signals. Whichever
        contributor arrives first creates the bar's row; later contributors fill
        their named columns on that same row. Keyed by column name, hence
        *update*, not append.

        Args:
            signals: a child component's signals or this component's signals
            data: the bar the signals were computed for. The store derives the
                row key from it: the bar's open time, matching the market data
                storage convention. Close-time availability is used only as a
                temporary alignment boundary in the bar-dataframe utilities.
        """
        import numpy as np

        component = self._component
        # A trading dataframe may only grow on its owning component's bar
        # cadence. For example, a 1d child signal cannot create a row in a 1m
        # model's dataframe; it must be as-of aligned when a legitimate 1m bar
        # drives the model update.
        if not data.resolution.is_strict_equal(component.resolution):
            raise ValueError(
                f"{component.name} cannot update its {component.resolution!r} "
                + f"trading dataframe from a {data.resolution!r} bar"
            )
        if component.df_form != "wide":
            raise NotImplementedError(
                f"update_df() does not support df_form='{component.df_form}' yet"
            )
        date = data.start_dt

        # live trading contract: step() outputs the LATEST signals — one value
        # per signal column for the current bar (a lookback window is input context,
        # not output grain)
        row_values: dict[ColumnName, Any] = {}
        for col, value in signals.items():
            value = np.asarray(value)
            if value.size != 1:
                raise ValueError(
                    f"{component.name} got {value.size} values for signal column '{col}' "
                    + "on a single bar; in live trading, transform()/predict()/decide() must "
                    + "output only the latest signals (one value per signal column)"
                )
            row_values[col] = value.item()

        df = self._df
        if df is None:
            # no seeded features (component without data-as-features): the first
            # contributor's signals create the trading df
            df = pl.DataFrame(
                {self.INDEX_COL: [date], **{col: [v] for col, v in row_values.items()}}
            )
        else:
            index_col = self.INDEX_COL
            row_exists = not df.filter(pl.col(index_col) == date).is_empty()
            if row_exists:
                df = df.with_columns(
                    pl.when(pl.col(index_col) == date)
                    .then(pl.lit(v))
                    .otherwise(pl.col(col) if col in df.columns else pl.lit(None))
                    .alias(col)
                    for col, v in row_values.items()
                )
            else:
                new_row = pl.DataFrame(
                    {index_col: [date], **{col: [v] for col, v in row_values.items()}}
                )
                # diagonal: the new row only has [date] + this contributor's columns;
                # every other column is filled with null
                df = pl.concat([df, new_row], how="diagonal")

        max_rows = component.config["max_rows"]
        if max_rows is not None and len(df) > max_rows:
            df = df.tail(max_rows)
        self._df = df

    def materialize(self):
        """Load this component's own persisted trading_df (data artifact), see load_df()."""
        self._df = self._component.load_df().collect()

    # TODO: add watermark?
    def persist_to_datalake(self) -> None:
        """Persist the component's current data artifact through pfeed.

        ``component._data_artifact`` is passed to pfeed as the df to save.

        Which rows are exposed by ``data_artifact`` depends on the execution mode:
        backtesting (vectorized and event-driven) exposes the complete trading
        dataframe, while live execution will expose the rows selected by
        TradingStore for the current persistence interval.
        """
        # nothing to persist yet (e.g. component still warming up)
        if not self._component._has_signals():
            self.logger.debug(f"{self._component.name} has no signals to persist yet")
            return
        # FIXME: should not always write the whole df
        self._component.save_df()

    def optimize_datalake(self) -> None:
        """Compacts the current split's datalake tables, see ``TableIO.optimize()``."""
        self.datalake.optimize()

    def vacuum_datalake(
        self, retention_hours: int | None = None, dry_run: bool = True
    ) -> VacuumResult:
        """Deletes the current split's datalake history older than ``retention_hours``, see ``TableIO.vacuum()``.

        Pfeed's safe defaults apply: ``dry_run=True`` and ``TableIO.DEFAULT_VACUUM_RETENTION``.
        """
        if retention_hours is None:
            return self.datalake.vacuum(dry_run=dry_run)
        return self.datalake.vacuum(
            retention=datetime.timedelta(hours=retention_hours), dry_run=dry_run
        )
