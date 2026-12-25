"""Tests creating, copying and resolving notebook templates, and running one's compute_metrics()."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

import warnings

import pytest

import pfund as pf
from pfund.hub import template as template_module

OFFICIAL = "pfund_official/backtest_analysis"
OFFICIAL_PARAMS: dict[str, str | int | float | bool] = {
    "strategy": "SMACross",
    "engine": "engine",
    "project": "default_project",
    "run": "default_run",
    "split": "721_1d/test",
    "mode": "vectorized",
    "datalake_path": "data",
}


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # template names are looked up in the current directory first
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(template_module, "_warned_paths", set())


def write_notebook(path: Path, body: str = "", dependencies: str = "") -> str:
    path.write_text(f"# /// script\n# dependencies = [{dependencies}]\n# ///\n{body}")
    return str(path)


class TestCreateTemplate:
    def test_created_template_can_be_used(self, tmp_path: Path) -> None:
        path = pf.hub.create_template("new/my_template.py")
        assert (tmp_path / path).is_file()
        template = pf.Template(path, {"anything": 1})
        assert template.spec is None
        assert not template.is_official

    def test_existing_file_is_kept(self, tmp_path: Path) -> None:
        (tmp_path / "mine.py").write_text("mine")
        with pytest.raises(FileExistsError):
            pf.hub.create_template("mine.py")
        assert (tmp_path / "mine.py").read_text() == "mine"


class TestCopyTemplate:
    @pytest.mark.parametrize("name", [OFFICIAL, f"{OFFICIAL}.py"])
    def test_copy_equals_the_official_template(self, tmp_path: Path, name: str) -> None:
        path = pf.hub.copy_template(name)
        assert path == "backtest_analysis.py"
        official = pf.Template(OFFICIAL, OFFICIAL_PARAMS)
        assert (tmp_path / path).read_bytes() == official.path.read_bytes()

    def test_output_path_is_used(self, tmp_path: Path) -> None:
        pf.hub.copy_template(OFFICIAL, "new/copy.py")
        assert (tmp_path / "new" / "copy.py").is_file()

    def test_existing_file_is_kept(self, tmp_path: Path) -> None:
        (tmp_path / "mine.py").write_text("mine")
        with pytest.raises(FileExistsError):
            pf.hub.copy_template(OFFICIAL, "mine.py")
        assert (tmp_path / "mine.py").read_text() == "mine"

    def test_unknown_template_is_rejected(self) -> None:
        with pytest.raises(FileNotFoundError, match="no official template"):
            pf.hub.copy_template("pfund_official/unknown")


class TestTemplate:
    def test_official_template_validates_its_parameters(self) -> None:
        template = pf.Template(OFFICIAL, OFFICIAL_PARAMS)
        assert template.is_official
        assert template.params == OFFICIAL_PARAMS
        assert OFFICIAL in repr(template)
        with pytest.raises(ValueError, match="requires parameter"):
            pf.Template(OFFICIAL)

    def test_unknown_name_is_rejected(self) -> None:
        with pytest.raises(FileNotFoundError, match="no notebook file"):
            pf.Template("unknown/template")

    def test_users_file_wins_over_a_bundled_template(self, tmp_path: Path) -> None:
        (tmp_path / "pfund_official").mkdir()
        write_notebook(tmp_path / f"{OFFICIAL}.py")
        assert not pf.Template(OFFICIAL).is_official

    def test_only_official_templates_take_a_component(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        name = write_notebook(tmp_path / "mine.py")
        with pytest.raises(TypeError, match="can't build its parameters"):
            pf.Template(name, mocker.MagicMock())

    def test_third_party_template_warns_once(self, tmp_path: Path) -> None:
        template = pf.Template(write_notebook(tmp_path / "mine.py"))
        with pytest.warns(UserWarning, match="not an official pfund template"):
            template._warn_if_third_party()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            template._warn_if_third_party()
            pf.Template(OFFICIAL, OFFICIAL_PARAMS)._warn_if_third_party()


class TestCheckDependencies:
    def test_installed_packages_pass(self, tmp_path: Path) -> None:
        # the marker never applies, so the package it's on isn't needed
        dependencies = '"pytest>=1", "not-a-package; python_version < \'3\'"'
        name = write_notebook(tmp_path / "mine.py", dependencies=dependencies)
        pf.Template(name)._check_dependencies()

    def test_missing_and_outdated_packages_are_listed(self, tmp_path: Path) -> None:
        dependencies = '"not-a-package[extra]", "pytest<1"'
        name = write_notebook(tmp_path / "mine.py", dependencies=dependencies)
        with pytest.raises(ImportError) as exc_info:
            pf.Template(name)._check_dependencies()
        message = str(exc_info.value)
        assert "not installed" in message
        assert f"installed: {pytest.__version__}" in message
        assert 'uv add "not-a-package[extra]" "pytest<1"' in message
        assert "third-party code" in message

    def test_other_python_version_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "mine.py"
        path.write_text('# /// script\n# requires-python = "<3"\n# ///\n')
        with pytest.raises(ImportError, match="requires Python <3"):
            pf.Template(str(path))._check_dependencies()


class TestComputeMetrics:
    def test_parameters_are_passed(self, tmp_path: Path) -> None:
        body = "def compute_metrics(x):\n    return {'double': 2 * x}\n"
        name = write_notebook(tmp_path / "mine.py", body)
        results: list[Any] = [
            pf.Template(name, {"x": x})._compute_metrics() for x in (1, 2)
        ]
        assert results == [{"double": 2}, {"double": 4}]

    def test_template_without_metrics_is_rejected(self, tmp_path: Path) -> None:
        name = write_notebook(tmp_path / "mine.py")
        with pytest.raises(NotImplementedError, match="no compute_metrics"):
            pf.Template(name)._compute_metrics()
