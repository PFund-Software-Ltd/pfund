from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

import json
import re
import tomllib
from pathlib import Path

# PEP 723 reference regex for an inline script metadata block, e.g. "# /// script" ... "# ///"
_SCRIPT_METADATA_REGEX = re.compile(
    r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$"
)


def _read_script_metadata(path: str | Path) -> dict[str, Any] | None:
    """Read a notebook's PEP 723 header (its "# /// script" block) as a dict, without running it.

    Returns:
        The parsed TOML, or None if the file has no "script" metadata block.

    Raises:
        ValueError: If the file has more than one "script" metadata block (invalid under PEP 723).
    """
    blocks = [
        m
        for m in _SCRIPT_METADATA_REGEX.finditer(Path(path).read_text())
        if m.group("type") == "script"
    ]
    if not blocks:
        return None
    if len(blocks) > 1:
        raise ValueError(f"{path} has more than one '# /// script' metadata block")
    content = "".join(
        line[2:] if line.startswith("# ") else line[1:]
        for line in blocks[0].group("content").splitlines(keepends=True)
    )
    return tomllib.loads(content)


def get_template_parameters(path: str | Path) -> dict[str, dict[str, object]] | None:
    """Read the parameters a template declares in its PEP 723 header, without running it.

    A template declares them under `[tool.pfund.parameters]`, e.g.:

        # /// script
        # dependencies = ["marimo", "pfund"]
        #
        # [tool.pfund.parameters]
        # component_name = { type = "str", required = true }
        # risk_free_rate = { type = "float", default = 0.0 }
        # ///

    Args:
        path: The template's file path.

    Returns:
        Each declared parameter name mapped to its spec, or None if the template declares
        no `[tool.pfund.parameters]` table (it then accepts any parameters).

    Raises:
        ValueError: If the file has more than one "script" metadata block (invalid under PEP 723).
    """
    metadata = _read_script_metadata(path)
    if metadata is None:
        return None
    return metadata.get("tool", {}).get("pfund", {}).get("parameters")


# Python types a template can declare a parameter or setting as, e.g. `{ type = "float" }`
_PARAMETER_TYPES: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
}


def _validate_parameters(
    path: str | Path,
    spec: dict[str, dict[str, object]],
    parameters: Mapping[str, object],
    kind: str = "parameter",
) -> None:
    """Check `parameters` against a template's declared `spec`. `kind` is what the errors call them.

    Raises:
        ValueError: If a parameter is not declared, a required one is missing,
            or the spec names an unknown type.
        TypeError: If a value does not match its declared type.
    """
    if undeclared := parameters.keys() - spec.keys():
        raise ValueError(
            f"{path} does not declare parameters {sorted(undeclared)}, "
            + f"it declares {sorted(spec)}"
        )
    for name, param in spec.items():
        type_name = param.get("type", "str")
        if type_name not in _PARAMETER_TYPES:
            raise ValueError(
                f"{path} declares {kind} {name!r} with unknown type {type_name!r}, "
                + f"expected one of {list(_PARAMETER_TYPES)}"
            )
        if name not in parameters:
            if param.get("required", False):
                raise ValueError(f"{path} requires {kind} {name!r}")
            continue
        value = parameters[name]
        expected = _PARAMETER_TYPES[str(type_name)]
        # bool is a subclass of int, so it must not pass as an int or float; an int passes as a float
        is_valid = (
            isinstance(value, bool)
            if expected is bool
            else not isinstance(value, bool)
            and (
                isinstance(value, expected)
                or (expected is float and isinstance(value, int))
            )
        )
        if not is_valid:
            raise TypeError(
                f"{kind} {name!r} of {path} must be {type_name}, got {type(value).__name__} ({value!r})"
            )


def _encode_parameter(value: object) -> str:
    """Encode a parameter value as the text of its "--key=value" CLI arg.

    `mo.cli_args()` converts numeric and "true"/"false" text, e.g. "007" arrives as 7, so a str
    value it would convert (or one already wrapped in double quotes) is sent JSON-quoted;
    load_params() unquotes it. Other values are sent as is, so `mo.cli_args()` alone still reads them.
    """
    if not isinstance(value, str):
        return str(value)
    is_converted_by_marimo = value in (
        "true",
        "True",
        "false",
        "False",
    ) or value.startswith('"')
    for convert in (int, float):
        try:
            convert(value)
            is_converted_by_marimo = True
        except ValueError:
            pass
    return json.dumps(value) if is_converted_by_marimo else value


def _decode_parameter(value: object) -> object:
    """Undo _encode_parameter() on a value read by `mo.cli_args()`."""
    if (
        isinstance(value, str)
        and len(value) >= 2
        and value.startswith('"')
        and value.endswith('"')
    ):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _read_cli_args() -> dict[str, object] | None:
    """Read the parameters and settings passed to the running notebook, None if it is imported instead of run by marimo.

    It is imported by template.compute_metrics(), which passes them to the notebook's compute_metrics() directly.
    """
    import marimo as mo
    from marimo._runtime.context import ContextNotInitializedError

    try:
        cli_args = mo.cli_args()
    except ContextNotInitializedError:
        return None
    return {name: _decode_parameter(value) for name, value in cli_args.items()}


def _select_declared(
    values: dict[str, object], spec: dict[str, dict[str, object]]
) -> dict[str, object]:
    """Select the CLI args declared in `spec`, with their declared types where marimo changed them."""
    # CLI args the notebook does not declare are ignored, e.g. the "" key marimo reads from a bare "--"
    values = {name: value for name, value in values.items() if name in spec}
    for name, value in values.items():
        type_name = spec[name].get("type", "str")
        # e.g. "--name=007" typed by hand (not via pf.analyze) arrives as 7; the leading zeros are lost
        if type_name == "str" and isinstance(value, int | float):
            values[name] = str(value)
        elif (
            type_name == "float"
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            values[name] = float(value)
    return values


def load_params(path: str | Path) -> dict[str, Any]:
    """Read the parameters passed to a notebook by pf.analyze(), from inside that notebook.

    Use it in place of `mo.cli_args()`, which turns e.g. a str "007" into the int 7:

        params = pf.hub.load_params(__file__)

    Args:
        path: The notebook's own file path, i.e. `__file__`.

    Returns:
        The parameters. If the notebook declares `[tool.pfund.parameters]` in its PEP 723 header,
        only the declared ones, with their declared types and with defaults filled in for
        missing ones; otherwise every CLI arg as `mo.cli_args()` read it.
        An empty dict if the notebook is imported instead of run by marimo.

    Raises:
        ValueError: If a required parameter is missing.
        TypeError: If a value does not match its declared type.
    """
    values = _read_cli_args()
    if values is None:
        return {}
    spec = get_template_parameters(path)
    if spec is None:
        from pfund.hub.setting import get_template_settings

        settings = get_template_settings(path)
        return {name: value for name, value in values.items() if name not in settings}
    values = _select_declared(values, spec)
    _validate_parameters(path, spec, values)
    params = dict(values)
    for name, param in spec.items():
        if name not in params and "default" in param:
            params[name] = param["default"]
    return params
