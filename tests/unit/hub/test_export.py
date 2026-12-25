"""Tests pf.hub.export_html() without running marimo: the command it runs, and what is written."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

import subprocess
from pathlib import Path

import pytest

import pfund as pf

from .test_template import OFFICIAL, OFFICIAL_PARAMS

pytestmark = pytest.mark.filterwarnings("ignore:.*not an official:UserWarning")


@pytest.fixture
def notebook(tmp_path: Path) -> str:
    path = tmp_path / "notebook.py"
    path.write_text("import marimo\n")
    return str(path)


@pytest.fixture
def run(mocker: MockerFixture) -> Any:
    """Replaces marimo's export, which writes the page even if a cell failed."""

    def _run(command: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        output = next(arg for arg in command if arg.startswith("--output="))
        Path(output.removeprefix("--output=")).write_text("page")
        return subprocess.CompletedProcess(command, run.returncode)

    run = mocker.patch("subprocess.run", side_effect=_run)
    run.returncode = 0
    return run


@pytest.mark.usefixtures("fake_marimo")
class TestExportHtml:
    def test_page_is_written(self, run: Any, notebook: str, tmp_path: Path) -> None:
        dest = tmp_path / "new" / "report.html"
        template = pf.Template(notebook, {"x": "007"})
        assert pf.hub.export_html(template, str(dest)) == str(dest)
        assert dest.read_text() == "page"
        command = run.call_args.args[0]
        assert "--no-include-code" in command
        assert command[-3:] == [notebook, "--", '--x="007"']

    def test_failed_export_keeps_the_existing_file(
        self, run: Any, notebook: str, tmp_path: Path
    ) -> None:
        dest = tmp_path / "report.html"
        dest.write_text("old")
        run.returncode = 1
        with pytest.raises(RuntimeError, match="failed to export"):
            pf.hub.export_html(notebook, str(dest), overwrite=True)
        assert dest.read_text() == "old"

    def test_existing_file_is_only_replaced_if_asked(
        self, run: Any, notebook: str, tmp_path: Path
    ) -> None:
        dest = tmp_path / "report.html"
        dest.write_text("old")
        with pytest.raises(FileExistsError, match="overwrite=True"):
            pf.hub.export_html(notebook, str(dest))
        run.assert_not_called()
        pf.hub.export_html(notebook, str(dest), include_code=True, overwrite=True)
        assert dest.read_text() == "page"
        assert "--include-code" in run.call_args.args[0]

    def test_official_template_is_exported_from_a_copy(
        self, run: Any, tmp_path: Path
    ) -> None:
        # marimo writes next to the notebook, which must not be the installed package
        template = pf.Template(OFFICIAL, OFFICIAL_PARAMS)
        pf.hub.export_html(template, str(tmp_path / "report.html"))
        command = run.call_args.args[0]
        notebook = command[command.index("--") - 1]
        assert Path(notebook).name == template.path.name
        assert Path(notebook) != template.path


@pytest.mark.usefixtures("no_marimo")
def test_missing_marimo_is_reported(notebook: str) -> None:
    with pytest.raises(ImportError, match="pip install marimo"):
        pf.hub.export_html(notebook, "report.html")
