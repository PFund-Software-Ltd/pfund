"""Tests what both backtesting modes share: the check that one backtest doesn't mix them."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

import datetime

import polars as pl
import pytest

from pfund.backtest._mixins.portfolio_backtest_mixin import PortfolioBacktestMixin
from pfund.backtest._mixins.product_backtest_mixin import ProductBacktestMixin
from pfund.backtest.registries import portfolio_registry, product_registry


@pytest.fixture(autouse=True)
def fresh_registries() -> Iterator[None]:
    product_registry.clear()
    portfolio_registry.clear()
    yield
    product_registry.clear()
    portfolio_registry.clear()


@pytest.mark.parametrize("mode", [ProductBacktestMixin, PortfolioBacktestMixin])
def test_mixing_both_modes_is_rejected(
    mode: type[ProductBacktestMixin | PortfolioBacktestMixin],
) -> None:
    prices = [100.0, 101.0, 102.0]
    df = pl.DataFrame(
        {
            "date": [datetime.datetime(2025, 1, day) for day in (1, 2, 3)],
            "product": "BTC",
            "resolution": "1d",
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
        }
    )
    ProductBacktestMixin.create_signal(df, signal=pl.Series([1.0, None, None]))
    PortfolioBacktestMixin.create_weight(df, weight=pl.Series([0.5, 0.5, 0.5]))

    with pytest.raises(ValueError, match="cannot mix"):
        mode.backtest(df)
