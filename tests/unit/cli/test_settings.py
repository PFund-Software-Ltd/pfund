from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import subprocess

import pytest
from click.testing import CliRunner, Result

from pfund.cli.commands import settings as settings_module
from pfund.config import get_config


@pytest.fixture
def settings_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The settings file of the default engine, in a temp dir instead of the real config path."""
    config = get_config()
    monkeypatch.setattr(config, "config_path", tmp_path)
    file_path = config.get_settings_file_path("engine")
    file_path.parent.mkdir()
    file_path.touch()
    return file_path


def _open(*args: str) -> Result:
    return CliRunner().invoke(
        settings_module.settings, ["open", *args], obj={"config": get_config()}
    )


class TestOpen:
    def test_opens_the_file(
        self, settings_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opened: list[tuple[Path, str]] = []
        monkeypatch.setattr(
            settings_module,
            "open_file_with_editor",
            lambda path, editor: opened.append((path, editor)),
        )
        result = _open("code")
        assert result.exit_code == 0
        assert opened == [(settings_file, "code")]

    def test_missing_file_fails(self, settings_file: Path) -> None:
        settings_file.unlink()
        result = _open("code")
        assert result.exit_code == 1
        assert "No settings file for engine 'engine'" in result.stderr

    @pytest.mark.parametrize(
        "error",
        [FileNotFoundError(), subprocess.CalledProcessError(1, "code")],
        ids=["not found", "failed"],
    )
    @pytest.mark.usefixtures("settings_file")
    def test_editor_error_fails(
        self, error: Exception, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*_args: object) -> None:
            raise error

        monkeypatch.setattr(settings_module, "open_file_with_editor", fail)
        result = _open("code")
        assert result.exit_code == 1

    @pytest.mark.usefixtures("settings_file")
    def test_no_editor_detected_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings_module, "auto_detect_editor", lambda: None)
        result = _open()
        assert result.exit_code == 1
        assert "No code editor detected" in result.stderr
