"""Fixtures of the integration tests: real engines, components, feeds and file IO, nothing mocked.

Every test runs in its own pfund root (data, log, cache paths under tmp_path), so a test can never
clear or overwrite a real run, e.g. default_run, see BacktestEngine._prepare_run().

Market data comes from pfeed's fake source (pfeed.testing.fake_source): generated, no network, the same on every run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from importlib.metadata import EntryPoint

import pytest

import pfund as pf


@pytest.fixture
def fake_data_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> pf.DataConfig:
    """A data config taking the market data from pfeed's fake source, pass it as add_data(config=...).

    The fake source is registered as the "FAKE" data source, like a plugin's entry point,
    and its data is downloaded (generated) into the test's tmp_path on first use.
    """
    import pfeed as pe
    from pfeed.registry import ENTRY_POINT_GROUP, plugin_registry

    fake_entry_point = EntryPoint(
        name="fake", value="pfeed.testing.fake_source:FakeSource", group=ENTRY_POINT_GROUP
    )
    monkeypatch.setitem(plugin_registry.get_entry_points(), "FAKE", fake_entry_point)
    return pf.DataConfig(
        data_source="FAKE", io=pe.ParquetIO(base_path=str(tmp_path / "market_data"))
    )
