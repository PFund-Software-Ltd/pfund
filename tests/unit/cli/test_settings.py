"""Tests `pfund settings where|reset|open`."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from .conftest import RunCli

import pytest

COMMANDS_MODULE = "pfund.cli.commands.settings"


@pytest.fixture
def settings_file(config_path: Path) -> Path:
    path = config_path / "my_engine" / "settings.toml"
    path.parent.mkdir()
    path.write_text("a = 1")
    return path


def test_where_prints_the_engines_file(run_cli: RunCli, config_path: Path) -> None:
    result = run_cli("settings", "where", "-e", "my_engine")
    assert result.exit_code == 0
    assert result.output.strip() == str(config_path / "my_engine" / "settings.toml")


def test_reset_backs_up_and_removes_the_file(
    run_cli: RunCli, settings_file: Path
) -> None:
    result = run_cli("settings", "reset", "-e", "my_engine")
    assert result.exit_code == 0
    assert not settings_file.exists()
    assert settings_file.with_name("settings.toml.bak").read_text() == "a = 1"


def test_reset_without_a_file_does_nothing(run_cli: RunCli) -> None:
    result = run_cli("settings", "reset")
    assert result.exit_code == 0
    assert "nothing to reset" in result.output


def test_open_uses_the_given_editor(
    run_cli: RunCli, settings_file: Path, mocker: MockerFixture
) -> None:
    open_file = mocker.patch(f"{COMMANDS_MODULE}.open_file_with_editor")
    result = run_cli("settings", "open", "-e", "my_engine", "code")
    open_file.assert_called_once_with(settings_file, "code")
    assert "with VS Code" in result.output


def test_open_uses_the_default_editor(
    run_cli: RunCli, settings_file: Path, mocker: MockerFixture
) -> None:
    edit = mocker.patch("click.edit")
    run_cli("settings", "open", "-e", "my_engine", "-E")
    edit.assert_called_once_with(filename=str(settings_file))


def test_open_without_an_editor_prints_the_path(
    run_cli: RunCli, settings_file: Path, mocker: MockerFixture
) -> None:
    mocker.patch(f"{COMMANDS_MODULE}.auto_detect_editor", return_value=None)
    result = run_cli("settings", "open", "-e", "my_engine")
    assert "No code editor detected" in result.output
    assert str(settings_file) in result.output


def test_open_without_a_file_says_how_to_create_it(run_cli: RunCli) -> None:
    result = run_cli("settings", "open")
    assert "run the engine once to create it" in result.output
