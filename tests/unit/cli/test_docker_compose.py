"""Tests that `pfund compose` starts containers only with an explicit trading env."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from .conftest import RunCli

import pytest

from pfund.config import get_config


@pytest.fixture
def docker(config_path: Path, mocker: MockerFixture) -> Any:
    """Replaces docker, returns the mock of the command run."""
    get_config().docker_compose_file_path.write_text("services: {}")
    mocker.patch("shutil.which", return_value="docker")
    run = mocker.patch("subprocess.run")
    run.return_value.returncode = 0
    return run


@pytest.mark.parametrize("subcommand", ["up", "create", "run"])
def test_starting_containers_needs_an_env_file(
    run_cli: RunCli, docker: Any, subcommand: str
) -> None:
    result = run_cli("compose", subcommand)
    assert result.exit_code == 2
    assert "requires an explicit --env-file" in result.output
    docker.assert_not_called()


@pytest.mark.parametrize(
    "env_file", [("--env-file", ".env.paper"), ("--env-file=.env.paper",)]
)
def test_starting_containers_warns_about_the_image(
    run_cli: RunCli, docker: Any, env_file: tuple[str, ...]
) -> None:
    result = run_cli("compose", *env_file, "up")
    assert result.exit_code == 0
    assert "THIRD-PARTY image" in result.output
    assert docker.call_args.args[0][-len(env_file) - 1 :] == [*env_file, "up"]


def test_other_subcommands_need_no_env_file(run_cli: RunCli, docker: Any) -> None:
    result = run_cli("docker-compose", "down")
    assert result.exit_code == 0
    assert "THIRD-PARTY" not in result.output
    assert docker.call_args.args[0][-1] == "down"
