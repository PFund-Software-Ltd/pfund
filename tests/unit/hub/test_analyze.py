"""Tests pf.analyze() without starting a marimo server: the commands it runs, and computing metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

import subprocess
import sys

import pytest

import pfund as pf
from pfund.hub.analyze import _stop_server

pytestmark = pytest.mark.filterwarnings("ignore:.*not an official:UserWarning")


@pytest.fixture
def notebook(tmp_path: Path) -> str:
    path = tmp_path / "notebook.py"
    path.write_text("def compute_metrics(x=1):\n    return x\n")
    return str(path)


@pytest.fixture
def popen(mocker: MockerFixture) -> Any:
    """Replaces the servers with ones that have already exited."""
    popen = mocker.patch("subprocess.Popen")
    popen.return_value.poll.return_value = 0
    return popen


@pytest.mark.usefixtures("fake_marimo")
class TestShow:
    def test_each_template_gets_its_own_server(self, popen: Any, notebook: str) -> None:
        templates = [notebook, pf.Template(notebook, {"x": "007"})]
        assert pf.analyze(templates, port=8000, headless=True) is None

        first, second = (call.args[0] for call in popen.call_args_list)
        assert first == [
            *(sys.executable, "-m", "marimo", "run", "--sandbox=uv"),
            *("--host=127.0.0.1", "--port=8000", "--headless"),
            *(notebook, "--"),
        ]
        assert "--port=8001" in second
        assert second[-1] == '--x="007"'

    def test_edit_and_watch(self, popen: Any, notebook: str) -> None:
        pf.analyze(notebook, edit=True, watch=True)
        command = popen.call_args.args[0]
        assert "edit" in command
        assert "--watch" in command
        assert not any(arg.startswith("--port") for arg in command)

    def test_waits_until_the_server_exits(self, popen: Any, notebook: str) -> None:
        wait = popen.return_value.wait
        wait.side_effect = [subprocess.TimeoutExpired("marimo", 0.5), 0]
        pf.analyze(notebook)
        assert wait.call_count == 2

    def test_servers_are_stopped_on_ctrl_c(
        self, popen: Any, notebook: str, mocker: MockerFixture
    ) -> None:
        stop_server = mocker.patch("pfund.hub.analyze._stop_server")
        popen.return_value.wait.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            pf.analyze([notebook, notebook])
        assert stop_server.call_count == 2

    def test_unknown_template_opens_nothing(self, popen: Any, notebook: str) -> None:
        with pytest.raises(FileNotFoundError):
            pf.analyze([notebook, "unknown"])
        popen.assert_not_called()


@pytest.mark.usefixtures("fake_marimo")
class TestComputeOnly:
    def test_results_keep_the_order(self, popen: Any, notebook: str) -> None:
        templates: list[pf.Template | str] = [
            pf.Template(notebook, {"x": x}) for x in (3, 1, 2)
        ]
        assert pf.analyze(templates, show=False) == [3, 1, 2]
        popen.assert_not_called()

    def test_server_options_are_rejected(self, notebook: str) -> None:
        with pytest.raises(ValueError, match="only apply to show=True"):
            pf.analyze(notebook, show=False, port=8000)


@pytest.mark.usefixtures("no_marimo")
def test_missing_marimo_is_reported(notebook: str) -> None:
    with pytest.raises(ImportError, match="pip install marimo"):
        pf.analyze(notebook)


def test_stop_server_stops_a_running_process() -> None:
    server = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        _stop_server(server)
        assert server.wait(timeout=10) != 0
        # stopping it again does nothing
        _stop_server(server)
    finally:
        server.kill()
