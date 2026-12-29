from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from collections.abc import Callable

if TYPE_CHECKING:
    from pfeed.io.blob_io import BlobIO
    from pfeed.io.table_io import TableIO, VacuumResult
    from pfund_blocks.datas import BarData

    from pfund.typing import ColumnName, Component

import datetime

import polars as pl

from pfund.components.bar_dataframe import INDEX_COL, KEY_COLS
from pfund.enums import ArtifactType
from pfund.signals import Signals

"""
TODO: the strategy trading df (decided, not implemented)

Unexpanded: the shape this store keeps in memory
    one row per (date, product, resolution) bar, like now: features (data + child signals) + an 'orders' column.
    The strategy df is always long (strategies are hydrated with df_form="long").
    'orders' is a list[str] of the order_keys (client order ids, not the venue's order_id, which is empty until acked)
    of the orders trade() placed on that bar. There is no signal column and no trades column.
    The dates stay unique, so lookbacks (tail_bars), get_signals() and the as-of joins keep working,
    which is what the in-memory df is for: the strategy's input context to decide its next orders.

        date  | product | resolution | close | mom (5m) | trend (1h) | orders
        10:59 | BTC     | 1m         | 100.3 | 0.2      | 1          | [o1]
        10:59 | ETH     | 1m         | 20.10 | -0.4     | 1          | [o2]
        11:00 | BTC     | 1m         | 100.6 | 0.5      | 1          | [o4]
        11:00 | ETH     | 1m         | 20.05 | -0.6     | -1         | [o3]
        11:01 | BTC     | 1m         | 101.2 | 0.5      | 1          | []
        11:01 | ETH     | 1m         | 20.20 | -0.6     | -1         | []

Expanded: the shape written to DuckLake (save_df), read outside the running program
    A quick snapshot for traders: what orders were placed, what trades were filled, and the current position.
    It records orders placed and trades filled, nothing else: the rest of the order cycle (cancelled, amended,
    rejected, triggered, still open...) is stored elsewhere.
    One row per bar, holding at most one order and one trade:
        - order, on the bar it is placed: order_key, signal, order_type, order_price, order_size, stop_price
          order_type is an OrderType value, e.g. LIMIT; order_price is null for a MARKET order
          a stop order is recorded when placed, like any other order: stop_price is its trigger_price
        - trade, on the bar of its executed_at: trade_id, trade_price, trade_size
          an order can stay open across bars and fill in parts, so its trades can be on any later bars
        - position, avg_price: at the end of the bar
        - a bar with no order and no trade keeps one row
    A bar repeats only when it has more than one order or more than one trade.
    Whatever describes the bar (close, features, position, avg_price) is the same on all its rows,
    and the order of the rows within a bar means nothing.
    order_key and trade_id on the same row are unrelated: trades fill during the bar, orders are placed at its close,
    so the trade fills an earlier order. Which order it fills is not in the df, only in the order records (order.trades).
    The vectorized backtest df is a subset of this shape: no order_type, order_key and trade_id, no repeated bars,
    and a market order's order_price is the close. A strategy that fits all the limitations of vectorized backtesting
    (e.g. unfilled orders are cancelled after one bar) must have the same trades, position and avg_price in both,
    and the same orders, except for stops: vectorized re-places them every bar and only records the stop_price
    of a triggered one, on the bar before its trade.
    signal is per order, in the vectorized kernel's codes: ±0.1 if order.reduce_only (close-only) else ±1.0,
    the sign from order.side.

        (ETH starts with a position of 5; avg_price, stop_price and the features are left out)
        date  | product | close | signal | order_type | order_price | order_size | trade_price | trade_size | position | order_key | trade_id
        10:59 | BTC     | 100.3 | +1     | LIMIT      | 100.0       | +1         |             |            | 0        | o1        |
        10:59 | ETH     | 20.10 | -0.1   | MARKET     | null        | -5         |             |            | 5        | o2        |
        11:00 | BTC     | 100.6 | -0.1   | LIMIT      | 101.0       | -0.4       | 100.0       | +0.4       | 0.4      | o4        | t1
        11:00 | ETH     | 20.05 | -1     | LIMIT      | 20.4        | -3         | 20.05       | -5         | 0        | o3        | t2
        11:01 | BTC     | 101.2 |        |            |             |            | 100.0       | +0.6       | 0.6      |           | t3
        11:01 | BTC     | 101.2 |        |            |             |            | 101.0       | -0.4       | 0.6      |           | t4
        11:01 | ETH     | 20.20 |        |            |             |            |             |            | 0        |           |

expand_orders(): a utility function (not written yet), unexpanded -> expanded, derived from scratch each time
    it resolves the order_keys to the orders, and reads each order's fills from order.trades.
    A fill of an order placed on an earlier row lands on a later bar, whose 'orders' doesn't hold that key,
    so it needs the trades executed in the expanded bar range, not only the orders of the expanded rows
    (e.g. saving incrementally, or after max_rows trimmed the placement row).

Why order_keys only, not the order objects
    a pl.Object column can't be pickled (breaks Ray, e.g. get_df() through an ActorProxy),
    silently turns into pointers in to_arrow(), can't be read by DuckDB, and df.equals(df) is False.
    The keys link back to the real orders through the order records:
        - the order manager (in memory, not built yet): event-driven backtesting and live trading
        - pfund.db (persistent, not built yet): both write their orders there through the engine feed,
          so they survive an engine restart and can be looked up after a run.
    Look up the order manager first, then fall back to pfund.db.
    The order manager appends fills to order.trades, so the df never needs an update when a fill arrives.

Vectorized backtesting: the backtest df is always the expanded form already
    backtested_df = strategy.backtest(strategy.X)
    strategy.update_df(backtested_df)
    strategy.save_df()
    It is the special case of the expanded form: at most one order and one trade per bar (the kernel places
    one order per bar at its close and fills it on the next bar), so no bar repeats,
    and it has no order_type, order_key or trade_id. Its signal is the kernel's per bar signal (±1, 0, ±0.1, nan).
    It is stored and saved as is, never through expand_orders(). Nobody uses the in-memory trading df
    in vectorized backtesting, so it not being the unexpanded shape is fine:
    both modes write the same expanded shape to DuckLake.
"""


def _get_bar_date(data: BarData) -> datetime.datetime:
    """The bar's value in the date column: its open time, in UTC without a time zone, like the stored market data."""
    if data.bar is None:
        raise ValueError(f"{data} has no bar yet")
    return data.bar.start_dt.replace(tzinfo=None)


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
        # component's datalake (built lazily on first access, see setup_lakehouse())
        self._datalake: TableIO | None = None
        self._datalake_factory: Callable[[], TableIO] | None = None
        self._blob_io: BlobIO | None = None

    @property
    def logger(self):
        return self._component.logger

    @property
    def datalake(self) -> TableIO:
        """The component's datalake, e.g. its <component_path>/trading_df dir."""
        if self._datalake is None:
            assert self._datalake_factory is not None, "lakehouse has not been set up"
            self._datalake = self._datalake_factory()
        return self._datalake

    @property
    def blob_io(self) -> BlobIO:
        assert self._blob_io is not None, "blob_io has not been initialized"
        return self._blob_io

    def setup_lakehouse(self) -> None:
        """Creates the blob IO and configures the table IO, built lazily on first access, see datalake.

        Called after the component's name is final, it is in the datalake's path:
        - <lakehouse_path>/<PFundBaseDataModel.RUNS_DIR_NAME>: the blob IO, with plain dataset dirs, i.e. runs/BACKTEST/...
        - <lakehouse_path>/<component_path>/<component._get_artifact_relative_path(data)>: the component's datalake,
          e.g. <component_path>/trading_df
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
        component = self._component
        data_model = component._feed.create_data_model(component, ArtifactType.data)
        artifact_dir = (
            data_model.component_path
            / component._get_artifact_relative_path(ArtifactType.data)
        )
        datalake_path = posixpath.join(lakehouse_path, artifact_dir.as_posix())

        # DuckLakeIO creates its catalog (pfeed.db) on construction, so it's deferred to first access
        self._datalake = None
        self._datalake_factory = lambda: DataLakeIO(base_path=datalake_path, **options)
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
                (pl.col(INDEX_COL) == _get_bar_date(data))
                & (pl.col("product") == data.product.name)
                & (pl.col("resolution") == str(data.resolution))
            )
        elif component.df_form == "wide":
            predicate = pl.col(INDEX_COL) == _get_bar_date(data)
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
            from pfund.components.bar_dataframe import tail_bars

            df = tail_bars(df, window_size)
        return df

    def get_signals(self, data: BarData) -> Signals | None:
        df = self._df
        if df is None:
            return None

        if self._component.df_form == "long":
            predicate = (
                (pl.col("date") == _get_bar_date(data))
                & (pl.col("product") == data.product.name)
                & (pl.col("resolution") == str(data.resolution))
            )
        else:
            predicate = pl.col("date") == _get_bar_date(data)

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
        date = _get_bar_date(data)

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
                {INDEX_COL: [date], **{col: [v] for col, v in row_values.items()}}
            )
        else:
            row_exists = not df.filter(pl.col(INDEX_COL) == date).is_empty()
            if row_exists:
                df = df.with_columns(
                    pl.when(pl.col(INDEX_COL) == date)
                    .then(pl.lit(v))
                    .otherwise(pl.col(col) if col in df.columns else pl.lit(None))
                    .alias(col)
                    for col, v in row_values.items()
                )
            else:
                new_row = pl.DataFrame(
                    {INDEX_COL: [date], **{col: [v] for col, v in row_values.items()}}
                    # the time unit of the stored dates can differ, e.g. ns
                ).cast({INDEX_COL: df.schema[INDEX_COL]})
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
        """Compacts the component's datalake tables, see ``TableIO.optimize()``."""
        self.datalake.optimize()

    def vacuum_datalake(
        self, retention_hours: int | None = None, dry_run: bool = True
    ) -> VacuumResult:
        """Deletes the component's datalake history older than ``retention_hours``, see ``TableIO.vacuum()``.

        Pfeed's safe defaults apply: ``dry_run=True`` and ``TableIO.DEFAULT_VACUUM_RETENTION``.
        """
        if retention_hours is None:
            return self.datalake.vacuum(dry_run=dry_run)
        return self.datalake.vacuum(
            retention=datetime.timedelta(hours=retention_hours), dry_run=dry_run
        )
