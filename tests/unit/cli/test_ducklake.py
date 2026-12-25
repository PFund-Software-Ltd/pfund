"""Tests which datalake `pfund ducklake` maintains."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .conftest import RunCli

from pathlib import Path

from pfund.config import get_config


def test_component_name_is_required(run_cli: RunCli) -> None:
    result = run_cli("ducklake", "optimize")
    assert result.exit_code == 2
    assert "--component-name is required" in result.output


def test_options_locate_the_components_datalake(run_cli: RunCli) -> None:
    result = run_cli(
        *("ducklake", "-e", "my_engine", "--project", "P", "--run", "R"),
        *("--component-type", "model", "--component-name", "MyModel", "optimize"),
    )
    assert result.exit_code == 1
    path = Path(
        *(get_config().data_path, "my_engine", "runs", "BACKTEST"),
        *("p", "r", "models", "MyModel"),
    )
    # click may wrap the message
    assert str(path) in result.output.replace("\n", "")
