# ty: ignore[missing-attribute]
from typing import Literal, cast

import datetime
from collections.abc import Callable

import narwhals as nw
import numpy as np
from narwhals.typing import IntoDataFrameT, IntoSeries

from pfund.backtest.product_backtest_kernel import (
    BUY_SIGNAL,
    CLOSE_LONG_SIGNAL,
    CLOSE_SHORT_SIGNAL,
    CLOSE_SIGNAL,
    SELL_SIGNAL,
    backtest_loop_kernel,
)
from pfund.components.bar_dataframe import PIVOT_COLS

_ALLOWED_SIGNALS = np.array(
    [BUY_SIGNAL, SELL_SIGNAL, CLOSE_SIGNAL, CLOSE_SHORT_SIGNAL, CLOSE_LONG_SIGNAL],
    dtype=np.float64,
)
_SIGNAL_ATOL = 1e-6

# what a registration is keyed by, minus its data_range: a (product, resolution)
# combo for product backtesting, a bare product string for portfolio
_Identity = tuple[str, str] | str

# (product, resolution) = a combo; one entry per create_signal() call
# (= one time SEGMENT of a combo). Registration controls INSTRUCTIONS, never
# data: backtest() always runs the kernel over a combo's FULL rows and
# scatters each segment's values onto them, so positions carry across
# CONTIGUOUS segments and stops are evaluated on every covered bar; a position
# on an uncovered (gap) row is closed — out of the universe (close-on-exit).
# columns backtest() writes to the result df, in this order
OUTPUT_COLS = (
    "signal",
    "order_price",
    "order_size",
    "trade_price",
    "trade_size",
    "position",
    "avg_price",
    "stop_price",
)

_registry: dict[tuple, dict] = {}
# ((start_date, end_date), "BTC", "1d"): {  # key = (data_range, *combo); combo in PIVOT_COLS order
#   "signal": np.array([1.0, nan, -1.0, ...]),  # positional over the entry's rows
#   "dates":  np.array([date1, date2, ...]),  # the entry's rows' dates, pin row alignment
#   "open":   {"order_quantity": 2, "order_price": None, "first_only": False, ...},  # open_position kwargs
#   "close":  {"stop_loss": 0.05, "take_profit": None, ...},  # close_position kwargs
# }
# open_position()/close_position() attach to the combo's most recently
# registered segment:
_latest_key_by_combo: dict[tuple, tuple] = {}

_PATTERN = (
    "# fixed period — configure each (product, resolution) combo once\n"
    "# (partition_by splits the df in one pass, unlike one filter() per combo):\n"
    "for df_product in df.partition_by('product', 'resolution'):\n"
    "    (\n"
    "        df_product\n"
    "        .create_signal(...)\n"
    "        .open_position(...)\n"
    "        .close_position(...)\n"
    "    )\n"
    "\n"
    "# dynamic periods (optional) — point-in-time configuration per period:\n"
    "stride = '1d'  # trading period: '1d', '1w', '1mo', ...\n"
    "periods = sorted(df['date'].dt.truncate(stride).unique().to_list())\n"
    "for period in periods:\n"
    "    # expanding point-in-time window: history up to the current period\n"
    "    periodic_df = df.filter(pl.col('date').dt.truncate(stride) <= period)\n"
    "    universe = sorted(periodic_df['product'].unique().to_list())\n"
    "    # NOTE: add custom screening logic to shortlist the universe\n"
    "    for product in universe:\n"
    "        (\n"
    "            periodic_df\n"
    "            .filter(pl.col('product') == product)\n"
    "            .create_signal(..., data_range=(period_start, period_end))\n"
    "            .open_position(...)\n"
    "            .close_position(...)\n"
    "        )\n"
    "\n"
    "df.backtest()"
)


def _clear_registry() -> None:
    _registry.clear()
    _latest_key_by_combo.clear()


def _get_single_combo(df: nw.DataFrame) -> tuple | None:
    """The (product, resolution) combo if every row holds the first row's, else None.

    Compares each value to the first one on the native Series: much cheaper
    than unique() on string columns, and no query plan per call. Nulls count as
    different, so a df with null pivot values returns None and falls through to
    the slower unique()-based paths.
    """
    if len(df) == 0:
        return None
    combo = []
    for c in PIVOT_COLS:
        col = df.get_column(c)
        # null_count is O(1) metadata; with no nulls, == yields no nulls, so
        # .all() is exact without a costly fill_null
        if col.null_count() > 0:
            return None
        first = col.item(0)
        if not (col == first).all():
            return None
        combo.append(first)
    return tuple(combo)


def _get_current_combo(df: nw.DataFrame) -> tuple:
    """Return the single (product, resolution) combo's values in PIVOT_COLS order."""
    single_combo = _get_single_combo(df)
    if single_combo is not None:
        return single_combo
    combos = df.select(*PIVOT_COLS).unique().rows()
    if len(combos) != 1:
        raise ValueError(
            "Multiple (product, resolution)s detected — backtest one (product, resolution) at a time:\n"
            + _PATTERN
        )
    return combos[0]


def _get_registry_key(
    df: nw.DataFrame, data_range: tuple[datetime.date, datetime.date] | None
) -> tuple[tuple[datetime.date, datetime.date], str, str]:
    """Build the real registry key (data_range, *combo) for one create_signal()
    call — the combo from the df (which must hold exactly one product and one
    resolution) in PIVOT_COLS order, the range as passed (None → the df's
    first/last dates)."""
    combo = _get_current_combo(df)
    if data_range is None:
        date_col = df.get_column("date")
        data_range = (date_col.item(0), date_col.item(len(date_col) - 1))
    return (data_range, *combo)


def _to_naive_utc(bound: datetime.date) -> datetime.date:
    """Convert timezone-aware datetimes to naive UTC to match Polars' .to_numpy() without NumPy warnings."""
    if isinstance(bound, datetime.datetime) and bound.tzinfo is not None:
        return bound.astimezone(datetime.UTC).replace(tzinfo=None)
    return bound


def _validate_data_range(
    data_range: tuple[datetime.date, datetime.date],
) -> tuple[datetime.date, datetime.date]:
    if not (isinstance(data_range, tuple) and len(data_range) == 2):
        raise ValueError("'data_range' must be a (start_date, end_date) tuple")
    start, end = data_range
    for bound in (start, end):
        # datetime.datetime is a datetime.date subclass: both are accepted
        if not isinstance(bound, datetime.date):
            raise ValueError(
                f"'data_range' bounds must be date/datetime, got {type(bound).__name__}"
            )
    if np.datetime64(_to_naive_utc(start)) > np.datetime64(_to_naive_utc(end)):
        raise ValueError(f"'data_range' start {start} is after its end {end}")
    return start, end


def _data_range_mask(
    date_arr: np.ndarray, start: datetime.date, end: datetime.date
) -> np.ndarray:
    """Boolean mask of rows within [start, end], both bounds inclusive.

    A plain-date bound compares at DAY precision, covering the whole day
    regardless of the bars' intraday timestamps; a datetime bound compares
    exactly.
    """

    def _compare(bound: datetime.date, is_start: bool) -> np.ndarray:
        if isinstance(bound, datetime.datetime):
            arr, b = date_arr, np.datetime64(_to_naive_utc(bound))
        else:
            arr, b = date_arr.astype("datetime64[D]"), np.datetime64(bound, "D")
        return (arr >= b) if is_start else (arr <= b)

    return _compare(start, True) & _compare(end, False)


def _to_float64(series: nw.Series) -> np.ndarray:
    """Convert a narwhals Series to a numpy float64 array."""
    arr = series.to_numpy()
    return arr.astype(np.float64, copy=False)


def _cond_to_bool(cond: IntoSeries | None, n: int, name: str) -> np.ndarray:
    """Convert an optional boolean condition Series to a positional bool array."""
    if cond is None:
        return np.zeros(n, dtype=np.bool_)
    nw_series = nw.from_native(cond, series_only=True)
    if len(nw_series) != n:
        raise ValueError(
            f"'{name}' length ({len(nw_series)}) does not match dataframe length ({n}). "
            f"Ensure '{name}' has the same number of rows as the dataframe."
        )
    if nw_series.dtype != nw.Boolean:
        raise ValueError(
            f"'{name}' must be a boolean series, got dtype {nw_series.dtype}"
        )
    return (~nw_series.is_null() & nw_series).to_numpy().astype(np.bool_, copy=False)


def _normalize_signal_array(signal_series: nw.Series, n: int) -> np.ndarray:
    """Validate and snap a user signal Series to canonical float64 codes.

    Matches non-null/non-NaN values to the nearest allowed code in
    ``{1, -1, 0, 0.1, -0.1}`` within ``_SIGNAL_ATOL`` (handling e.g. float32
    inputs where 0.1 is 0.100000001...) and writes the exact float64 code.
    """
    if len(signal_series) != n:
        raise ValueError(
            f"'signal' length ({len(signal_series)}) does not match dataframe length ({n}). "
            "Ensure 'signal' has the same number of rows as the dataframe."
        )
    arr = _to_float64(signal_series)
    out = np.full(n, np.nan, dtype=np.float64)
    valid_mask = ~np.isnan(arr)
    if not valid_mask.any():
        return out
    vals = arr[valid_mask]
    diffs = np.abs(vals[:, None] - _ALLOWED_SIGNALS[None, :])
    nearest_idx = np.argmin(diffs, axis=1)
    min_diff = diffs[np.arange(len(vals)), nearest_idx]
    if not np.all(min_diff <= _SIGNAL_ATOL):
        raise ValueError("'signal' must only contain 1, -1, 0, 0.1, -0.1, null")
    out[valid_mask] = _ALLOWED_SIGNALS[nearest_idx]
    return out


def _slice_series_to_data_range[T: IntoSeries | int | float | None](
    df: nw.DataFrame,
    data_range: tuple[datetime.date, datetime.date],
    series_input: T,
    name: str,
) -> T:
    """Slice a full-window series down to its data_range rows.

    Mirrors create_signal: every series passed in the chain is positional over
    the SAME df the method was called on (the expanding point-in-time window),
    so order_price/order_quantity are built the same shape as the conditions —
    one rule for the whole chain. The full length is validated, then only the
    data_range rows (the rows actually registered) are kept, so the stored
    series lines up positionally with the segment. Scalars and None pass through
    unchanged.
    """
    if series_input is None or isinstance(series_input, (int, float, np.number)):
        return series_input
    nw_series = nw.from_native(series_input, series_only=True)
    n = len(df)
    if len(nw_series) != n:
        raise ValueError(
            f"'{name}' length ({len(nw_series)}) must match the dataframe length "
            f"({n}) — a series passed to open_position() is positional over the "
            "same df create_signal() was called on (it is sliced internally to "
            "the data_range rows)."
        )
    start, end = _validate_data_range(data_range)
    mask = _data_range_mask(df.get_column("date").to_numpy(), start, end)
    backend = nw.get_native_namespace(nw_series)
    nmask = nw.new_series("_mask", mask, nw.Boolean, backend=backend)
    return cast(T, nw_series.filter(nmask).to_native())


def _group_positions(pivot_arrs: list[np.ndarray], n: int) -> dict[tuple, np.ndarray]:
    """Map each (product, resolution) combo to its row positions in ONE pass.

    A stable lexsort over the pivot columns groups identical combos into
    contiguous runs (O(n log n)); within a run the original row order is
    preserved, so the returned positions are in ascending row order — matching
    the old boolean-mask semantics that backtest()'s date check relies on.
    Replaces the previous O(combos * n) per-combo full-df masking.
    """
    if n == 0:
        return {}
    # lexsort's LAST key is primary; reverse so PIVOT_COLS[0] sorts first.
    order = np.lexsort(tuple(pivot_arrs[::-1]))
    sorted_cols = [a[order] for a in pivot_arrs]
    change = np.zeros(n, dtype=np.bool_)
    change[0] = True
    for sc in sorted_cols:
        change[1:] |= sc[1:] != sc[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)
    positions: dict[tuple, np.ndarray] = {}
    for s, e in zip(starts, ends, strict=True):
        # normalize numpy scalars to python types so the key matches the
        # registry key built from df.select(*PIVOT_COLS).unique().rows();
        # object-dtype arrays (pandas strings) already yield python objects
        key = tuple(
            v.item() if isinstance(v, np.generic) else v
            for v in (col[s] for col in sorted_cols)
        )
        positions[key] = order[s:e]
    return positions


def _group_combo_positions(df: nw.DataFrame) -> dict[tuple, np.ndarray]:
    """Map each (product, resolution) combo to its row positions (ascending).

    Grouping runs in the native backend: converting string pivot columns to
    numpy object arrays costs far more than the backtest itself on large dfs.
    A single-combo df (the common case) is detected with a cheap equality check.
    """
    n = len(df)
    if n == 0:
        return {}
    single_combo = _get_single_combo(df)
    if single_combo is not None:
        return {single_combo: np.arange(n)}
    if df.implementation == nw.Implementation.POLARS:
        import polars as pl

        # one native aggregation instead of building a sub-df per combo
        groups = (
            df.select(*PIVOT_COLS)
            .to_native()
            .with_row_index("_row")
            .group_by(*PIVOT_COLS)
            .agg(pl.col("_row"))
        )
        rows_per_combo = groups.get_column("_row")
        all_rows = rows_per_combo.explode().to_numpy().astype(np.int64)
        splits = np.cumsum(rows_per_combo.list.len().to_numpy())[:-1]
        return dict(
            zip(
                groups.select(*PIVOT_COLS).rows(),
                np.split(all_rows, splits),
                strict=True,
            )
        )
    indexed_df = df.select(*PIVOT_COLS).with_row_index("_row")
    return {
        combo: group.get_column("_row").to_numpy().astype(np.int64, copy=False)
        for combo, group in indexed_df.group_by(*PIVOT_COLS)
    }


def _grouped_layout(
    groups: dict[tuple, np.ndarray], *columns: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Gather OHLCV into contiguous combo blocks and return the inverse row map first."""
    import polars as pl

    order = np.concatenate(list(groups.values()))
    restore = np.empty_like(order)
    restore[order] = np.arange(len(order))
    grouped = pl.DataFrame(columns, orient="col")[order]
    return restore, *(col.to_numpy() for col in grouped)


def _series_to_positional_float64(
    input_series: IntoSeries, n: int, name: str
) -> np.ndarray:
    """Convert a native Series to a positional float64 array, with length validation.

    Uses .values (positional) instead of index-aligned operations to match
    the hybrid kernel's positional semantics.

    Args:
        input_series: A native Series (pandas or polars) to convert.
        n: Expected length of the series (must match dataframe length).
        name: Name of the series, used in error messages for length mismatches.

    Returns:
        A float64 numpy array of the series values.

    Raises:
        ValueError: If the series length does not match ``n``.
    """
    nw_series = nw.from_native(input_series, series_only=True)
    arr = _to_float64(nw_series)
    if len(arr) != n:
        raise ValueError(
            f"'{name}' length ({len(arr)}) does not match dataframe length ({n}). "
            f"Ensure '{name}' has the same number of rows as the dataframe."
        )
    return arr


def _scatter_order_inputs(
    open_inputs: dict,
    seg_rows: slice | np.ndarray,
    combo_close: np.ndarray,
    order_price_arr: np.ndarray,
    order_quantity_arr: np.ndarray,
) -> None:
    """Scatter one segment's order_price/order_quantity onto its rows.

    seg_rows = the segment's row indices within the combo's full row sequence.
    Series args are positional over those rows; scalars are broadcast. Rows
    covered by no segment stay nan — the kernel skips order placement on nan
    price/quantity (no instruction).
    """
    num_rows = (
        seg_rows.stop - seg_rows.start if isinstance(seg_rows, slice) else len(seg_rows)
    )
    order_price_input = open_inputs["order_price"]
    # order_price: None → use close prices (market orders); Series → convert
    # positionally with validation
    if order_price_input is None:
        order_price_arr[seg_rows] = combo_close[seg_rows]
    else:
        arr = _series_to_positional_float64(order_price_input, num_rows, "order_price")
        # Validate: order_price must be positive finite or nan
        valid = np.isnan(arr) | (np.isfinite(arr) & (arr > 0))
        if not valid.all():
            raise ValueError("'order_price' must be positive or nan")
        order_price_arr[seg_rows] = arr

    order_quantity_input = open_inputs["order_quantity"]
    # order_quantity: scalar → broadcast; Series → convert positionally with validation
    if isinstance(order_quantity_input, (int, float, np.number)):
        if not (np.isfinite(order_quantity_input) and order_quantity_input > 0):
            raise ValueError("'order_quantity' must be positive")
        order_quantity_arr[seg_rows] = float(order_quantity_input)
    else:
        arr = _series_to_positional_float64(
            order_quantity_input, num_rows, "order_quantity"
        )
        # Validate: order_quantity must be positive finite or nan
        valid = np.isnan(arr) | (np.isfinite(arr) & (arr > 0))
        if not valid.all():
            raise ValueError("'order_quantity' values must be positive or nan")
        order_quantity_arr[seg_rows] = arr


def _resolve_targets(
    registry: dict[tuple, dict],
    identity: _Identity,
    key_identity: Callable[[tuple], _Identity],
    df: nw.DataFrame,
    data_range: tuple[datetime.date, datetime.date],
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve one registration call's target rows and enforce register-once rules.

    Shared by product (create_signal) and portfolio (create_weight): both
    register one identity's rows for a (already-resolved) data_range into a
    module-global registry keyed by (data_range, *identity). The caller's
    _get_registry_key resolves None→the df's first/last span, so the range
    here is always concrete.

    First the df is validated: it must carry a 'date' column (it pins the rows
    so backtest() can verify alignment) and be sorted ascending by it —
    registration is positional (signal ffill/shift; a scalar weight lands on the
    range's last row) and a segment's first row anchors backtest()'s
    extend-forward rule, so an unsorted df would silently misalign. Then the
    in-range rows are covered and any OVERLAP with an already-registered range
    of this identity is rejected (a row's instruction/weight is registered once
    — the past is never rewritten).

    Duplicate dates in the covered rows are rejected: they would double-scatter
    onto the same row at backtest() (searchsorted maps every duplicate to its
    first occurrence — last value silently wins).

    Args:
        registry: the caller's module-global registry dict.
        identity: the combo/product this call registers; its str() prefixes the
            error messages and it is matched against existing keys via key_identity.
        key_identity: maps a stored registry key to its identity, so entries of the
            SAME identity can be found (product: ``k[1:]``; portfolio: ``k[1]``).
        df: the df the registration method was called on (must hold a sorted
            'date' column).
        data_range: the resolved (start, end), both inclusive.

    Returns:
        (target_pos, target_dates) — the covered rows' positions in the df and
        their dates (to pin alignment).
    """
    if "date" not in df.columns:
        raise ValueError(
            "backtesting requires a 'date' column — it pins the registered rows "
            "so backtest() can verify row alignment"
        )
    date_col = df.get_column("date")
    if not date_col.is_sorted():
        raise ValueError(
            "the dataframe passed to backtesting must be sorted by 'date' (ascending)"
        )
    start, end = _validate_data_range(data_range)
    date_arr = date_col.to_numpy()
    target_pos = np.flatnonzero(_data_range_mask(date_arr, start, end))
    target_dates = date_arr[target_pos]
    # date column is sorted, so a duplicate always sits next to its twin
    has_duplicate_dates = bool((target_dates[1:] == target_dates[:-1]).any())
    if has_duplicate_dates:
        raise ValueError(
            f"{identity}: duplicate dates in the registered rows — backtesting "
            "requires one row per date per product (a single resolution)"
        )

    # a row is registered once — the past is never rewritten
    for registered_key, entry in registry.items():
        if key_identity(registered_key) != identity:
            continue
        registered_dates = entry["dates"]
        if not len(target_dates) or not len(registered_dates):
            continue
        # both sorted: look each target date up in the registered dates
        idx = np.searchsorted(registered_dates, target_dates).clip(
            max=len(registered_dates) - 1
        )
        overlaps_registered = bool((registered_dates[idx] == target_dates).any())
        if overlaps_registered:
            raise ValueError(
                f"{identity}: data_range {data_range} overlaps the already-registered "
                f"{registered_key[0]} — a row can only be registered once"
            )
    return target_pos, target_dates


class ProductBacktestMixin:
    def create_signal(
        self: IntoDataFrameT,
        buy_condition: IntoSeries | None = None,
        sell_condition: IntoSeries | None = None,
        close_condition: IntoSeries | None = None,
        close_long_condition: IntoSeries | None = None,
        close_short_condition: IntoSeries | None = None,
        signal: IntoSeries | None = None,
        first_only: bool = False,
        data_range: tuple[datetime.date, datetime.date] | None = None,
    ) -> IntoDataFrameT:
        """
        A signal is a sequence of float64 codes (plus null/NaN = hold):
            +1.0 : buy (open long, or flip short → long)
            -1.0 : sell (open short, or flip long → short)
             0.0 : flatten any open position (no-op if flat)
            +0.1 : close short only (buy-to-close; no-op if long or flat)
            -0.1 : close long only (sell-to-close; no-op if short or flat)

        All series arguments are native series (pandas or polars), matching the dataframe's backend.
        Args:
            buy_condition: boolean condition to create a buy signal (+1.0)
            sell_condition: boolean condition to create a sell signal (-1.0)
            close_condition: boolean condition to flatten any open position (0.0)
            close_long_condition: boolean condition to close an open long position (-0.1)
            close_short_condition: boolean condition to close an open short position (+0.1)
            signal: provides self-defined signals in {1, -1, 0, 0.1, -0.1, null};
                condition arguments are ignored if provided. Values are matched
                within 1e-6 to handle float32 precision.
            first_only: only the first signal is retained in each consecutive run
                of identical non-null signals (value-based thinning).
            data_range: (start_date, end_date), both inclusive — the rows this
                call covers (one time SEGMENT of the combo). Conditions/signals
                (incl. first_only thinning) are still computed over the WHOLE
                df (an expanding point-in-time window provides history for
                indicators); only the rows inside data_range are registered.
                Registration controls instructions, never data: backtest()
                always runs the kernel over the combo's FULL rows, so positions
                carry across CONTIGUOUS segments and stops are evaluated on
                every covered bar. A row covered by NO segment is out of the
                universe: an open position there is CLOSED at that bar's close
                (close-on-exit) — to hold across a gap, register those rows
                (a nan signal = hold while in the universe).
                A range overlapping an already-registered range of the same
                combo raises — a row's instruction is registered once. A range
                selecting no rows (e.g. a product not yet listed in that
                period) is a no-op.
                None (default) → configure over ALL rows of this df (full
                span). Registration is still register-once: this raises if it
                would overlap an already-registered segment of the combo.

        Pure REGISTRATION step: computes this combo's signal series and
        registers the rows in data_range (with their dates) in the session
        registry — no column is written to any df and self is returned
        unchanged. The signal appears as a column in the result df produced by
        backtest(). Must be called on a df holding exactly one
        (product, resolution) combo (a bare OHLCV df is one combo).
        """
        df = nw.from_native(self)
        key = _get_registry_key(df, data_range)
        data_range, combo = key[0], key[1:]
        target_pos, target_dates = _resolve_targets(
            _registry,
            combo,
            lambda k: k[1:],
            df,
            data_range,
        )
        n = len(df)

        # compute signal array
        if signal is None:
            if (
                buy_condition is None
                and sell_condition is None
                and close_condition is None
                and close_long_condition is None
                and close_short_condition is None
            ):
                raise ValueError(
                    "At least one condition (buy, sell, close, close_long, close_short) must be provided"
                )
            buy_arr = _cond_to_bool(buy_condition, n, "buy_condition")
            sell_arr = _cond_to_bool(sell_condition, n, "sell_condition")
            close_arr = _cond_to_bool(close_condition, n, "close_condition")
            close_long_arr = _cond_to_bool(
                close_long_condition, n, "close_long_condition"
            )
            close_short_arr = _cond_to_bool(
                close_short_condition, n, "close_short_condition"
            )

            if (buy_arr & sell_arr).any():
                raise ValueError(
                    "Overlapping buy and sell condition detected.\n"
                    + "Please make sure that buy and sell conditions are mutually exclusive."
                )
            if (buy_arr & close_arr).any() or (sell_arr & close_arr).any():
                raise ValueError(
                    "Overlapping buy/sell and close condition detected.\n"
                    + "Please make sure that buy/sell and close conditions are mutually exclusive."
                )
            if (buy_arr & close_long_arr).any():
                raise ValueError(
                    "Overlapping buy and close_long condition detected.\n"
                    + "Please make sure that buy and close_long conditions are mutually exclusive."
                )
            if (sell_arr & close_short_arr).any():
                raise ValueError(
                    "Overlapping sell and close_short condition detected.\n"
                    + "Please make sure that sell and close_short conditions are mutually exclusive."
                )

            # Deterministic collapse of valid overlaps:
            #   buy (+ close_short)          → +1.0
            #   sell (+ close_long)          → -1.0
            #   close | (close_long & short) →  0.0
            #   close_short                  → +0.1
            #   close_long                   → -0.1
            signal_arr = np.full(n, np.nan, dtype=np.float64)
            signal_arr[close_long_arr] = CLOSE_LONG_SIGNAL
            signal_arr[close_short_arr] = CLOSE_SHORT_SIGNAL
            signal_arr[close_arr | (close_long_arr & close_short_arr)] = CLOSE_SIGNAL
            signal_arr[sell_arr] = SELL_SIGNAL
            signal_arr[buy_arr] = BUY_SIGNAL
        else:
            signal_series = nw.from_native(signal, series_only=True)
            signal_arr = _normalize_signal_array(signal_series, n)

        if first_only:
            # Value-based thinning: keep the first bar of each consecutive run
            # of identical non-nan signals (sign-based thinning would wrongly
            # drop -1 in [+1, -0.1, -1]).
            non_nan_idx = np.flatnonzero(~np.isnan(signal_arr))
            if len(non_nan_idx) > 1:
                vals = signal_arr[non_nan_idx]
                is_dup = vals[1:] == vals[:-1]
                signal_arr[non_nan_idx[1:][is_dup]] = np.nan

        # register signal series and its target dates
        _registry[key] = {
            "dates": target_dates,
            "signal": signal_arr[target_pos],
            "open": None,
            "close": None,
        }
        _latest_key_by_combo[combo] = key

        # dynamically add backtest methods to the dataframe class
        df_class = type(self)
        df_class.open_position = ProductBacktestMixin.open_position
        df_class.close_position = ProductBacktestMixin.close_position
        df_class.backtest = ProductBacktestMixin.backtest
        return self

    def open_position(
        self: IntoDataFrameT,
        order_price: IntoSeries | None = None,
        order_quantity: IntoSeries | int | float = 1,
        first_only: bool = False,
        fill_price: Literal["open", "close"] = "close",
    ) -> IntoDataFrameT:
        """
        Sets up position-opening orders; the actual backtest runs in backtest().
        Conceptually, this function places orders at the end of bar/candlestick N.
        For example, for a buy order:
        - If the order price >= close price of bar N, it is a market order,
            by assuming that the close price is the current best price; otherwise it is a limit order.
        Then the orders are opened at the beginning of bar N+1,
        and filled during bar N+1 if high >= order price >= low.
        If bar N+1 gaps through the limit (order price is outside [low, high]),
        the order is treated as a marketable gap-through and fills at N+1 open.
        Opened orders are considered as cancelled at the end of bar N+1 if not filled.
        Pure REGISTRATION step: validates and registers the kwargs for this
        combo's MOST RECENTLY registered segment (create_signal must have been
        called on it first); self is returned unchanged. All params may vary
        per segment. Series args (order_price/order_quantity) are positional
        over the SAME df create_signal() was called on (the full expanding
        point-in-time window) and are sliced internally to the segment's
        data_range rows — build them the same shape as create_signal's
        conditions; no manual slicing needed.
        Args:
            order_price: price to place the order.
                If None, use 'close' price (market order).
                A Series may contain nan = no order on that bar; this also
                gates close-only signals (0, 0.1, -0.1) — a nan on a close bar
                means hold through the signal (stops stay live).
            order_quantity: quantity to place the order (ignored for close-only signals).
            first_only: first entry/flip trade only per sign-based signal streak;
                do not place another entry/flip until sign(signal) changes.
                Close-only signals (0, 0.1, -0.1) are never blocked by first_only.
            fill_price: fill price for market orders.
                An order is placed at bar N's close. 'close' fills at bar N's close price,
                'open' fills at bar N+1's open price.
                Applies to regular market orders (aggressive vs close).
                Gap-through limits always fill at bar N+1 open.
                In-range limit orders fill at their limit price.
                Default is 'close', which avoids gap exposure (e.g. overnight gaps on daily bars).
        """
        if fill_price not in ("open", "close"):
            raise ValueError("'fill_price' must be 'open' or 'close'")
        # bool is an int subclass: True would silently become quantity 1.0
        if isinstance(order_quantity, bool):
            raise ValueError(
                "'order_quantity' must be a number or a Series, not a bool"
            )

        df = nw.from_native(self)
        combo = _get_current_combo(df)
        latest_key = _latest_key_by_combo.get(combo)
        if latest_key is None:
            raise ValueError(
                "open_position() requires create_signal() to be called first:\n"
                + _PATTERN
            )
        # series are positional over the SAME df create_signal() was called on
        # (the expanding window); slice them down to the segment's data_range
        # rows here, exactly as create_signal does for its signal series
        data_range = latest_key[0]
        order_price = _slice_series_to_data_range(
            df, data_range, order_price, "order_price"
        )
        order_quantity = _slice_series_to_data_range(
            df, data_range, order_quantity, "order_quantity"
        )
        _registry[latest_key]["open"] = {
            "order_price": order_price,
            "order_quantity": order_quantity,
            "first_only": first_only,
            "fill_price": fill_price,
        }
        return self

    def close_position(
        self: IntoDataFrameT,
        take_profit: float | None = None,
        stop_loss: float | None = None,
        trailing_stop: float | None = None,
        time_window: int | None = None,
        fill_price: Literal["open", "close"] = "close",
    ) -> IntoDataFrameT:
        """
        Sets up position-closing conditions; the actual backtest runs in backtest().
        Conceptually, this function places stop market orders at the end of each bar, after placing orders in open_position().
        Pure REGISTRATION step: validates and registers the kwargs for this
        combo's MOST RECENTLY registered segment (create_signal must have been
        called on it first); self is returned unchanged. All params may vary
        per segment; each segment's params govern from its first row until the
        next segment begins. A position is closed on the first row covered by
        no segment (close-on-exit), so stops only ever apply within covered
        rows.
        Args:
            take_profit: take profit percentage (e.g. 0.1 = 10%).
            stop_loss: stop loss percentage between 0 and 1 (e.g. 0.05 = 5%).
            trailing_stop: trailing stop percentage between 0 and 1 (e.g. 0.05 = 5%).
                A dynamic stop that follows the price in a favorable direction but does not move against it.
                When price reverses by the trailing percentage from its best level since entry,
                a market order is triggered to close the position.
                Mutually exclusive with stop_loss.
            time_window: max number of bars to hold a position before auto-closing.
            fill_price: fill price for market close orders (immediately triggered SL/TP and time_window).
                These trigger at bar N's close. 'close' fills at bar N's close price,
                'open' fills at bar N+1's open price.
                Gap-through immediate SL/TP (stop outside [low, high]) always fill at bar N+1 open.
                Non-immediately triggered SL/TP (high/low breach during bar) always fill at their trigger price.
                Default is 'close', which avoids gap exposure (e.g. overnight gaps on daily bars).
        """
        if take_profit is not None and (
            isinstance(take_profit, bool)
            or not (np.isfinite(take_profit) and take_profit > 0)
        ):
            raise ValueError("'take_profit' must be positive")
        if stop_loss is not None:
            if isinstance(stop_loss, bool):
                raise ValueError("'stop_loss' must be between 0 and 1")
            stop_loss = abs(stop_loss)
            if not 1 > stop_loss > 0:
                raise ValueError("'stop_loss' must be between 0 and 1")
        if trailing_stop is not None:
            if isinstance(trailing_stop, bool) or not 0 < trailing_stop < 1:
                raise ValueError("'trailing_stop' must be between 0 and 1 (exclusive)")
            if stop_loss is not None:
                raise ValueError(
                    "'stop_loss' and 'trailing_stop' are mutually exclusive"
                )
        if time_window is not None and (
            isinstance(time_window, bool)
            or not (isinstance(time_window, int) and time_window > 0)
        ):
            raise ValueError("'time_window' must be a positive integer")
        if fill_price not in ("open", "close"):
            raise ValueError("'fill_price' must be 'open' or 'close'")

        combo = _get_current_combo(nw.from_native(self))
        latest_key = _latest_key_by_combo.get(combo)
        if latest_key is None:
            raise ValueError(
                "close_position() requires create_signal() to be called first:\n"
                + _PATTERN
            )
        _registry[latest_key]["close"] = {
            "take_profit": take_profit,
            "stop_loss": stop_loss,
            "trailing_stop": trailing_stop,
            "time_window": time_window,
            "fill_price": fill_price,
        }
        return self

    def backtest(self: IntoDataFrameT) -> IntoDataFrameT:
        if not _registry:
            raise ValueError(
                "backtest() cannot run, setup should have been called properly:\n"
                + _PATTERN
            )
        from pfund.backtest._mixins import portfolio_backtest_mixin

        # the two modes have separate registries, a chain of the other mode would be silently ignored
        if portfolio_backtest_mixin._registry:
            raise ValueError(
                "cannot mix create_signal() and create_weight() in one backtest, "
                + "use either one per backtest()"
            )
        # Consume the configuration: one configuration feeds exactly one
        # backtest() call (cleared even if this call fails), so nothing is
        # carried over into a later run that skips the setup step.
        registry = dict(_registry)
        _clear_registry()

        df = nw.from_native(self)
        native_backend = nw.get_native_namespace(df)
        n = len(df)

        open_arr = _to_float64(df.get_column("open"))
        high_arr = _to_float64(df.get_column("high"))
        low_arr = _to_float64(df.get_column("low"))
        close_arr = _to_float64(df.get_column("close"))
        # volume is optional (fills never depend on it), all-nan when the df has no volume column
        volume_arr = (
            _to_float64(df.get_column("volume"))
            if "volume" in df.columns
            else np.full(n, np.nan)
        )
        date_col = df.get_column("date")
        if date_col.null_count() > 0:
            raise ValueError(
                "null dates in the dataframe passed to backtest() — "
                "every bar must have a valid date"
            )
        date_arr = date_col.to_numpy()

        # Group rows by combo once
        positions_by_combo = _group_combo_positions(df)

        restore = None
        if (
            len(positions_by_combo) > 1
            and df.implementation == nw.Implementation.POLARS
        ):
            restore, open_arr, high_arr, low_arr, close_arr, volume_arr = (
                _grouped_layout(
                    positions_by_combo,
                    open_arr,
                    high_arr,
                    low_arr,
                    close_arr,
                    volume_arr,
                )
            )

        # Outputs: nan = row not backtested (its combo was never configured)
        signal_out = np.full(n, np.nan)
        order_price_out = np.full(n, np.nan)
        order_size_out = np.full(n, np.nan)
        trade_price_out = np.full(n, np.nan)
        trade_size_out = np.full(n, np.nan)
        position_out = np.full(n, np.nan)
        avg_price_out = np.full(n, np.nan)
        stop_price_out = np.full(n, np.nan)
        output_arrs = (
            order_price_out,
            order_size_out,
            trade_price_out,
            trade_size_out,
            position_out,
            avg_price_out,
            stop_price_out,
        )

        # ================================================================
        # Run the numba kernel ONCE per combo (product, resolution) over the
        # combo's FULL rows; each registered segment scatters its values onto
        # per-bar input arrays (registration controls instructions, not data:
        # positions carry across segments, stops are evaluated on every bar)
        #
        # Regroup the flat registry into {combo -> [(date_range, reg), ...]},
        # bucketing every segment under its (product, resolution):
        #   _registry = {
        #       (jan, "AAPL", "1d"): reg1,  reg = {"signal": +1, "stop_loss": 0.02, ...},
        #       (feb, "AAPL", "1d"): reg2,
        #       (jan, "TSLA", "1d"): reg3,
        #   }
        #   entries_by_combo = {
        #       ("AAPL", "1d"): [(jan, reg1), (feb, reg2)],   # 2 segments
        #       ("TSLA", "1d"): [(jan, reg3)],                # 1 segment
        #   }
        # ================================================================
        entries_by_combo: dict[tuple, list[tuple]] = {}
        for registry_key, reg in registry.items():
            entries_by_combo.setdefault(registry_key[1:], []).append(
                (registry_key[0], reg)
            )

        for combo, entries in entries_by_combo.items():
            # positions of this combo's rows (ascending), computed once above
            pos: np.ndarray | None = positions_by_combo.get(combo)
            if pos is None:
                raise ValueError(
                    f"{combo} has no rows in the dataframe passed to backtest()"
                )
            num_rows = len(pos)
            # pos is ascending and unique, so covering n rows means pos == arange(n):
            # a slice then gives views instead of copies
            rows = slice(None) if num_rows == n else pos
            combo_dates = date_arr[rows]
            if restore is not None:
                # Dates stay in original order. Inputs and outputs share a block.
                start = int(restore[pos[0]])
                rows = slice(start, start + num_rows)
            combo_close = close_arr[rows]
            if num_rows > 1 and not (combo_dates[1:] > combo_dates[:-1]).all():
                if (combo_dates[1:] < combo_dates[:-1]).any():
                    raise ValueError(
                        f"{combo}: dates in the dataframe passed to backtest() must be sorted ascending"
                    )
                raise ValueError(
                    f"{combo}: duplicate dates in the dataframe passed to backtest() — "
                    "product backtesting requires one row per date per "
                    "(product, resolution)"
                )

            # ------------------------------------------------------------
            # Resolve each segment's row indices within the combo's full
            # row sequence (seg_rows below)
            # ------------------------------------------------------------
            segments: list[tuple] = []
            for key_range, reg in entries:
                if reg["open"] is None or reg["close"] is None:
                    raise ValueError(
                        f"{combo} is missing open_position()/close_position():\n"
                        + _PATTERN
                    )
                if len(reg["dates"]) == 0:
                    # the segment's data_range selected no rows at registration
                    # (e.g. a product not yet listed in that period) — no-op
                    continue
                # min. safe guard to avoid attaching values to the wrong rows:
                # every registered date must be present in the combo's rows
                reg_dates = reg["dates"]
                # usual case: the segment is one contiguous block of the combo's
                # rows, so locate its first date and compare the block at once
                seg_start = int(np.searchsorted(combo_dates, reg_dates[0]))
                seg_stop = seg_start + len(reg_dates)
                is_contiguous_block = seg_stop <= num_rows and np.array_equal(
                    combo_dates[seg_start:seg_stop], reg_dates
                )
                if is_contiguous_block:
                    # rows for the current time_segment/period
                    seg_rows = slice(seg_start, seg_stop)
                    all_dates_present = True
                else:
                    seg_rows = np.searchsorted(combo_dates, reg_dates)
                    # combo_dates is strictly ascending: a date is present iff it
                    # sits exactly at its searchsorted position
                    all_dates_present = bool(
                        (seg_rows < num_rows).all()
                        and (combo_dates[seg_rows] == reg_dates).all()
                    )
                if not all_dates_present:
                    raise ValueError(
                        f"{combo}: registered dates from data_range {key_range} "
                        "are missing from the dataframe passed to backtest()"
                    )
                segments.append((seg_start, reg, seg_rows))
            if not segments:
                continue
            # segments are non-overlapping date intervals → their row blocks
            # are disjoint; order by first row for the extend-forward rule
            segments.sort(key=lambda item: item[0])

            # ------------------------------------------------------------
            # Per-bar kernel inputs over the combo's full rows.
            # Inert defaults rule rows before the first segment (no signal →
            # no order → no position, so close params there are never read).
            # ------------------------------------------------------------
            signal_arr = np.full(num_rows, np.nan)
            order_price_arr = np.full(num_rows, np.nan)
            order_quantity_arr = np.full(num_rows, np.nan)
            first_only_arr = np.zeros(num_rows, dtype=np.bool_)
            take_profit_arr = np.full(num_rows, np.nan)
            stop_loss_arr = np.full(num_rows, np.nan)
            time_window_arr = np.full(num_rows, -1, dtype=np.int64)
            trailing_stop_arr = np.full(num_rows, np.nan)
            market_fill_at_open_arr = np.zeros(num_rows, dtype=np.bool_)
            exit_market_fill_at_open_arr = np.zeros(num_rows, dtype=np.bool_)

            for seg_idx, (seg_start, reg, seg_rows) in enumerate(segments):
                # instructions: nan outside segments (the kernel skips them)
                signal_arr[seg_rows] = reg["signal"]
                _scatter_order_inputs(
                    reg["open"],
                    seg_rows,
                    combo_close,
                    order_price_arr,
                    order_quantity_arr,
                )

                # flags/risk params EXTEND FORWARD: from this segment's first
                # row until the next segment's first row (the last segment
                # extends to the end of the series). A position never survives
                # onto uncovered rows now (close-on-exit), so this only matters
                # across CONTIGUOUS segments — the gap portion is inert
                seg_end = (
                    segments[seg_idx + 1][0]
                    if seg_idx + 1 < len(segments)
                    else num_rows
                )
                open_inputs, close_inputs = reg["open"], reg["close"]
                first_only_arr[seg_start:seg_end] = open_inputs["first_only"]
                # fill_price: convert 'open'/'close' to bool for numba
                # (True = fill at open)
                market_fill_at_open_arr[seg_start:seg_end] = (
                    open_inputs["fill_price"] == "open"
                )
                exit_market_fill_at_open_arr[seg_start:seg_end] = (
                    close_inputs["fill_price"] == "open"
                )
                # None → nan/-1 sentinels: a segment passing None genuinely
                # disables the feature for its stretch (distinguishable from
                # uncovered rows because extension is by segment)
                take_profit = close_inputs["take_profit"]
                stop_loss = close_inputs["stop_loss"]
                trailing_stop = close_inputs["trailing_stop"]
                time_window = close_inputs["time_window"]
                take_profit_arr[seg_start:seg_end] = (
                    np.nan if take_profit is None else float(take_profit)
                )
                stop_loss_arr[seg_start:seg_end] = (
                    np.nan if stop_loss is None else float(stop_loss)
                )
                trailing_stop_arr[seg_start:seg_end] = (
                    np.nan if trailing_stop is None else float(trailing_stop)
                )
                time_window_arr[seg_start:seg_end] = (
                    -1 if time_window is None else int(time_window)
                )

            # universe membership over the combo's rows: True on bars a
            # create_signal() segment registered, False on uncovered (gap)
            # bars. The kernel closes an open position on a False bar (the
            # product left the period's universe) and carries it across
            # contiguous covered bars. To hold across a gap, register those
            # rows (a nan signal = hold while in the universe).
            in_universe = np.zeros(num_rows, dtype=np.bool_)
            for _, _reg, seg_rows in segments:
                in_universe[seg_rows] = True

            combo_outs = backtest_loop_kernel(
                open_arr[rows],
                high_arr[rows],
                low_arr[rows],
                combo_close,
                volume_arr[rows],
                signal_arr,
                in_universe,
                order_price_arr,
                order_quantity_arr,
                first_only_arr,
                take_profit_arr,
                stop_loss_arr,
                time_window_arr,
                trailing_stop_arr,
                market_fill_at_open_arr,
                exit_market_fill_at_open_arr,
                num_rows,
            )

            signal_out[rows] = signal_arr
            for full_arr, combo_arr in zip(output_arrs, combo_outs, strict=True):
                full_arr[rows] = combo_arr

        # ================================================================
        # Assign output arrays back to dataframe columns
        # ================================================================
        if restore is not None:
            # Release grouped inputs before allocating the reordered output columns.
            del open_arr, high_arr, low_arr, close_arr, volume_arr, combo_close
            outputs = dict(zip(OUTPUT_COLS, (signal_out, *output_arrs), strict=True))
            return self.with_columns(
                native_backend.DataFrame(outputs)[restore].get_columns()
            )

        def _make_series(name: str, values: np.ndarray) -> nw.Series:
            return nw.new_series(name, values, nw.Float64, backend=native_backend)

        # stop_price is added unconditionally (all-nan when no stop ever
        # triggered) so the output schema never depends on the data
        result_df = df.with_columns(
            _make_series(name, values)
            for name, values in zip(
                OUTPUT_COLS, (signal_out, *output_arrs), strict=True
            )
        )
        return result_df.to_native()
