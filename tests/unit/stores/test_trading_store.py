"""The bar by bar update of the trading df, used by step() in event-driven and live trading."""

from __future__ import annotations

from typing import Any

import datetime
from types import SimpleNamespace

import polars as pl
import pytest
from pfund_blocks.datas import Bar, BarData
from pfund_blocks.resolution import Resolution

from pfund.signals import Signals
from pfund.stores.trading_store import TradingStore

RESOLUTION = Resolution("1m")
NS_PER_MINUTE = 60 * 10**9
START = datetime.datetime(2025, 1, 1)
START_TS = int(START.replace(tzinfo=datetime.UTC).timestamp()) * 10**9


def _bar_data(minute: int | None) -> BarData:
    """The data at its closed bar `minute` minutes after START, None for a data without a bar yet."""
    product: Any = SimpleNamespace(name="BTC_USDT_PERP")
    data = BarData(product=product, resolution=RESOLUTION)
    if minute is not None:
        start_ts = START_TS + minute * NS_PER_MINUTE
        end_ts = start_ts + NS_PER_MINUTE
        data.update(
            Bar(
                resolution=RESOLUTION,
                start_ts=start_ts,
                end_ts=end_ts,
                updated_ts=end_ts,
                open=1.0,
                high=1.0,
                low=1.0,
                close=1.0,
                volume=1.0,
                is_closed=True,
            )
        )
    return data


@pytest.fixture
def store() -> TradingStore:
    component: Any = SimpleNamespace(
        name="model",
        df_form="wide",
        resolution=RESOLUTION,
        config={"max_rows": None},
        _signal_cols=["signal"],
    )
    return TradingStore(component)


def test_update_df_adds_one_row_per_bar(store: TradingStore) -> None:
    first, second = _bar_data(0), _bar_data(1)
    assert not store.has_updated(first)

    store.update_df(Signals({"feature": 1.0}), first)
    store.update_df(Signals({"signal": 2.0}), first)
    assert store.has_updated(first)
    assert not store.has_updated(second)
    store.update_df(Signals({"signal": 3.0}), second)

    assert store.get_df().to_dicts() == [
        {"date": START, "feature": 1.0, "signal": 2.0},
        {
            "date": START + datetime.timedelta(minutes=1),
            "feature": None,
            "signal": 3.0,
        },
    ]
    assert store.get_signals(first) == {"signal": 2.0}


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_update_df_continues_a_stored_df(store: TradingStore, time_unit: Any) -> None:
    """Stored dates have no time zone, and any time unit."""
    dates = pl.Series([START]).dt.cast_time_unit(time_unit)
    store.set_df(pl.DataFrame({"date": dates, "signal": [1.0]}))
    assert store.has_updated(_bar_data(0))

    store.update_df(Signals({"signal": 2.0}), _bar_data(1))

    assert store.get_df()["signal"].to_list() == [1.0, 2.0]


def test_data_without_a_bar_raises(store: TradingStore) -> None:
    with pytest.raises(ValueError, match="has no bar yet"):
        store.update_df(Signals({"signal": 1.0}), _bar_data(None))
