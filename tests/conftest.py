from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

from importlib.metadata import EntryPoint

import pytest

import pfund as pf
from pfund.config import get_config
from pfund.engines.backtest_engine import BacktestEngine
from pfund.engines.trade_engine import TradeEngine


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Points pfund's data/log/cache paths to a temp dir, so nothing real is read, written or cleared.

    Engines write logs and lakehouse files there. Not config_path: it holds logging.yaml, which every engine needs.
    """
    config = get_config()
    for attr in ("data_path", "log_path", "cache_path"):
        path = tmp_path / attr
        path.mkdir()
        monkeypatch.setattr(config, attr, path)


@pytest.fixture(autouse=True)
def reset_engine_singletons() -> Iterator[None]:
    yield
    TradeEngine._remove_singleton()
    BacktestEngine._remove_singleton()


@pytest.fixture
def fake_data_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> pf.DataConfig:
    """A data config taking the market data from pfeed's fake source, pass it as add_data(config=...).

    The fake source is registered as the "FAKE" data source, like a plugin's entry point,
    and its data is downloaded (generated) into the test's tmp_path on first use.
    """
    import pfeed as pe
    from pfeed.registry import ENTRY_POINT_GROUP, plugin_registry

    fake_entry_point = EntryPoint(
        name="fake",
        value="pfeed.testing.fake_source:FakeSource",
        group=ENTRY_POINT_GROUP,
    )
    monkeypatch.setitem(plugin_registry.get_entry_points(), "FAKE", fake_entry_point)
    return pf.DataConfig(
        data_source="FAKE", io=pe.ParquetIO(base_path=str(tmp_path / "market_data"))
    )
