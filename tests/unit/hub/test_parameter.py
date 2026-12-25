"""Tests reading, validating and passing the parameters of a notebook template."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from .conftest import FakeMarimo

import pytest

import pfund as pf
from pfund.hub.parameter import (
    _decode_parameter,
    _encode_parameter,
    _validate_parameters,
    get_template_parameters,
    load_params,
)

HEADER = """# /// script
# dependencies = ["marimo"]
#
# [tool.pfund.parameters]
# name = { type = "str", required = true }
# rate = { type = "float", default = 0.5 }
# count = { type = "int" }
# ///
"""


@pytest.fixture
def notebook(tmp_path: Path) -> Path:
    path = tmp_path / "notebook.py"
    path.write_text(HEADER)
    return path


class TestGetTemplateParameters:
    def test_declared_parameters_are_read(self, notebook: Path) -> None:
        assert get_template_parameters(notebook) == {
            "name": {"type": "str", "required": True},
            "rate": {"type": "float", "default": 0.5},
            "count": {"type": "int"},
        }

    @pytest.mark.parametrize(
        "source",
        ["import marimo\n", '# /// script\n# dependencies = ["marimo"]\n# ///\n'],
        ids=["no_header", "no_parameters_table"],
    )
    def test_nothing_declared_is_none(self, tmp_path: Path, source: str) -> None:
        path = tmp_path / "notebook.py"
        path.write_text(source)
        assert get_template_parameters(path) is None

    def test_two_headers_are_rejected(self, notebook: Path) -> None:
        notebook.write_text(f"{HEADER}\n{HEADER}")
        with pytest.raises(ValueError, match="more than one"):
            get_template_parameters(notebook)


class TestValidateParameters:
    @pytest.mark.parametrize(
        ("type_name", "value"),
        [("str", "a"), ("int", 1), ("float", 1.5), ("float", 1), ("bool", True)],
    )
    def test_matching_type_is_accepted(self, type_name: str, value: Any) -> None:
        _validate_parameters("nb.py", {"x": {"type": type_name}}, {"x": value})

    @pytest.mark.parametrize(
        ("type_name", "value"),
        [("str", 1), ("int", 1.5), ("int", True), ("float", True), ("bool", 1)],
    )
    def test_other_type_is_rejected(self, type_name: str, value: Any) -> None:
        with pytest.raises(TypeError, match=f"must be {type_name}"):
            _validate_parameters("nb.py", {"x": {"type": type_name}}, {"x": value})

    @pytest.mark.parametrize(
        ("spec", "params", "message"),
        [
            ({"x": {}}, {"y": "a"}, "does not declare"),
            ({"x": {"required": True}}, {}, "requires parameter 'x'"),
            ({"x": {"type": "date"}}, {"x": "a"}, "unknown type 'date'"),
        ],
        ids=["undeclared", "missing", "unknown_type"],
    )
    def test_parameters_not_matching_the_spec_are_rejected(
        self, spec: dict[str, Any], params: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _validate_parameters("nb.py", spec, params)


class TestEncodeParameter:
    @pytest.mark.parametrize("text", ["007", "1e5", "true", "False", '"quoted"', "nan"])
    def test_text_marimo_would_convert_is_quoted(self, text: str) -> None:
        encoded = _encode_parameter(text)
        assert encoded.startswith('"')
        assert encoded != text
        assert _decode_parameter(encoded) == text

    @pytest.mark.parametrize(
        ("value", "expected"), [("BTC", "BTC"), (7, "7"), (0.5, "0.5"), (True, "True")]
    )
    def test_other_values_are_sent_as_is(self, value: Any, expected: str) -> None:
        assert _encode_parameter(value) == expected

    @pytest.mark.parametrize("value", ["BTC", 7, '"', '"not json\\"'])
    def test_decode_keeps_what_was_not_quoted(self, value: Any) -> None:
        assert _decode_parameter(value) == value


class TestLoadParams:
    def test_values_get_their_declared_types_and_defaults(
        self, fake_marimo: FakeMarimo, notebook: Path
    ) -> None:
        # the "" key is what marimo reads from a bare "--"
        fake_marimo.args = {"name": '"007"', "": "", "undeclared": 1}
        assert load_params(notebook) == {"name": "007", "rate": 0.5}

    def test_numbers_typed_by_hand_are_converted(
        self, fake_marimo: FakeMarimo, notebook: Path
    ) -> None:
        fake_marimo.args = {"name": 7, "rate": 2}
        params = load_params(notebook)
        assert params == {"name": "7", "rate": 2.0}
        assert isinstance(params["rate"], float)

    def test_missing_required_parameter_is_rejected(
        self, fake_marimo: FakeMarimo, notebook: Path
    ) -> None:
        fake_marimo.args = {}
        with pytest.raises(ValueError, match="requires parameter 'name'"):
            load_params(notebook)

    def test_notebook_declaring_nothing_gets_every_argument(
        self, fake_marimo: FakeMarimo, tmp_path: Path
    ) -> None:
        path = tmp_path / "notebook.py"
        path.write_text("import marimo\n")
        fake_marimo.args = {"anything": 1}
        assert load_params(path) == {"anything": 1}

    @pytest.mark.usefixtures("fake_marimo")
    def test_imported_notebook_gets_no_parameters(self, notebook: Path) -> None:
        assert pf.hub.load_params(notebook) == {}
