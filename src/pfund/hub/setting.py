from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

from pfund.hub.parameter import (
    _read_cli_args,
    _read_script_metadata,
    _select_declared,
    _validate_parameters,
)


def get_template_settings(name: str | Path) -> dict[str, dict[str, object]]:
    """Read the settings a template declares in its PEP 723 header, without running it.

    A template declares them under `[tool.pfund.settings]`, e.g.:

        # [tool.pfund.settings]
        # slippage_bps = { type = "float", default = 0.0, description = "slippage in bps" }

    Args:
        name: The template's file path, or its name if bundled, e.g. "pfund_official/backtest_analysis".

    Returns:
        Each setting's name mapped to its spec, i.e. its type, default and description.
        Empty if the template declares none.

    Raises:
        FileNotFoundError: If `name` is neither a notebook file nor a bundled template.
        ValueError: If a setting has the same name as a parameter.
    """
    from pfund.hub.template import Template

    metadata = _read_script_metadata(Template._resolve_path(str(name))) or {}
    declared = metadata.get("tool", {}).get("pfund", {})
    settings = declared.get("settings", {})
    # both are passed to the notebook as "--key=value" CLI args, where the same name would clash
    if shared := settings.keys() & declared.get("parameters", {}).keys():
        raise ValueError(
            f"{name} declares {sorted(shared)} as both parameters and settings"
        )
    return settings


def _resolve_settings(
    path: str | Path, settings: Mapping[str, object]
) -> dict[str, Any]:
    """Check `settings` against the ones a template declares and fill in the others.

    Returns:
        Every declared setting; None if it is not given and has no default.

    Raises:
        ValueError: If a setting is not declared.
        TypeError: If a value does not match its declared type.
    """
    spec = get_template_settings(path)
    if undeclared := settings.keys() - spec.keys():
        available = "".join(
            f"\n  {name} ({setting.get('type', 'str')}): {setting.get('description', '')}"
            for name, setting in spec.items()
        )
        raise ValueError(
            f"{path} has no settings {sorted(undeclared)}, "
            + (f"it has:{available}" if spec else "it declares none")
        )
    given = {name: value for name, value in settings.items() if value is not None}
    _validate_parameters(path, spec, given, kind="setting")
    return {name: setting.get("default") for name, setting in spec.items()} | given


def load_settings(path: str | Path) -> dict[str, Any]:
    """Read the settings a notebook is opened with, from inside that notebook, e.g. as its controls' initial values.

        settings = pf.hub.load_settings(__file__)

    Args:
        path: The notebook's own file path, i.e. `__file__`.

    Returns:
        Every setting declared in `[tool.pfund.settings]`: the value passed by pf.analyze(), or its default,
        or None if it has neither.

    Raises:
        TypeError: If a value does not match its declared type.
    """
    values = _read_cli_args() or {}
    return _resolve_settings(
        path, _select_declared(values, get_template_settings(path))
    )
