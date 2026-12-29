from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

import shutil
from importlib.metadata import EntryPoint

import pytest
from pfeed.config import get_config as get_pfeed_config

import pfund as pf
from pfund.config import get_config
from pfund.data_config import get_default_io
from pfund.engines.backtest_engine import BacktestEngine
from pfund.engines.trade_engine import TradeEngine


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Points pfund's and pfeed's data/log/cache/config paths to a temp dir and resets their settings
    to the defaults, so nothing real is read, written or cleared.

    Engines write logs, lakehouse files and their settings.toml there.
    logging.yaml is copied to the temp config_paths, since every engine needs it.
    pfeed's data_path is where the default io of market data is, see get_default_io().
    """
    config = get_config()
    config_path = tmp_path / "config_path"
    config_path.mkdir()
    shutil.copy(config.logging_config_file_path, config_path)
    monkeypatch.setattr(config, "config_path", config_path)
    for attr in ("data_path", "log_path", "cache_path"):
        path = tmp_path / attr
        path.mkdir()
        monkeypatch.setattr(config, attr, path)

    pfeed_config = get_pfeed_config()
    pfeed_config_path = tmp_path / "pfeed" / "config_path"
    pfeed_config_path.mkdir(parents=True)
    shutil.copy(pfeed_config.logging_config_file_path, pfeed_config_path)
    monkeypatch.setattr(pfeed_config, "config_path", pfeed_config_path)
    for attr in ("data_path", "log_path", "cache_path"):
        path = tmp_path / "pfeed" / attr
        path.mkdir(parents=True)
        monkeypatch.setattr(pfeed_config, attr, path)
    # cached per process, it would keep the data_path of the first test that used it
    get_default_io.cache_clear()

    # the settings were already loaded from the user's config.yaml, e.g. allow_timestamp_precision_loss
    for cfg in (config, pfeed_config):
        monkeypatch.setattr(cfg, "_data", {})
        cfg._initialize_from_data()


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
