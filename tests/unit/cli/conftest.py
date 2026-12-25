from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import Result

import pytest
from click.testing import CliRunner

from pfund.cli import pfund_group
from pfund.config import get_config


class RunCli(Protocol):
    def __call__(self, *args: str) -> Result: ...


@pytest.fixture
def config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Points pfund's config path to a temp dir too, so no real settings file is read or removed."""
    path = tmp_path / "config_path"
    path.mkdir()
    monkeypatch.setattr(get_config(), "config_path", path)
    return path


@pytest.fixture
def run_cli(config_path: Path) -> RunCli:
    """Runs `pfund <args>`."""

    def _run_cli(*args: str) -> Result:
        return CliRunner().invoke(pfund_group, args, obj={})

    return _run_cli
