from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from pfund.components.strategies.strategy_base import BaseStrategy

import importlib.util
import warnings
from importlib.resources import files
from pathlib import Path

from pfund.hub import _NOTEBOOKS_ROOT
from pfund.hub.component_params import get_backtest_params
from pfund.hub.parameter import (
    _encode_parameter,
    _read_script_metadata,
    _validate_parameters,
    get_template_parameters,
)
from pfund.hub.setting import _resolve_settings

# Group of the templates bundled with and reviewed by pfund, e.g. "pfund_official/backtest_analysis"
_OFFICIAL_GROUP = "pfund_official"

# Shown for every template outside the official group, see Template._warn_if_third_party()
_THIRD_PARTY_WARNING = (
    "Warning: templates and the packages they require are third-party code that pfund does not review.\n"
    + "Only use templates from authors you trust, and check every package {packages} before installing it."
)

# What builds each official template's parameters from a component, see Template(name, component)
_OFFICIAL_PARAM_BUILDERS: dict[str, Callable[[BaseStrategy], dict[str, str]]] = {
    f"{_OFFICIAL_GROUP}/backtest_analysis": get_backtest_params,
}

# Templates already warned about in this process, so each is warned about once
_warned_paths: set[Path] = set()


class Template:
    """An analytics notebook template together with its parameters and settings.

    Open it with pf.analyze(template), or get its metrics without opening it with template.compute_metrics().

    - params: what to analyze. They identify the data, e.g. which strategy, engine and run. They usually come
      from your component, and the notebook can't change them.
    - settings: how to analyze it. They are choices about the same data, e.g. the dataset split, initial AUM
      or costs. They are always optional, and the notebook's controls start from them.

    As a rule of thumb, if the notebook has a control for it, it is a setting.

    Both are checked against what the template declares in its header, `[tool.pfund.parameters]` and
    `[tool.pfund.settings]`, when the Template is created, so a mistake fails here, before any notebook is opened.
    See the available settings with pf.hub.get_template_settings(name).

    Examples:
        pf.Template("pfund_official/backtest_analysis", strategy)
        pf.Template("pfund_official/backtest_analysis", strategy, settings={"split": "val", "slippage_bps": 5})
        pf.Template("pfund_official/backtest_analysis", pf.hub.get_backtest_params(strategy))
        pf.Template("my_experiment/my_template.py", {"threshold": 0.5})
    """

    def __init__(
        self,
        name: str,
        params: dict[str, str | int | float | bool] | BaseStrategy | None = None,
        settings: dict[str, str | int | float | bool | None] | None = None,
    ) -> None:
        """
        Args:
            name: Either a path to the user's own notebook file (relative to the current working
                directory or absolute, checked first) or a bundled one as "<group>/<notebook>",
                e.g. "pfund_official/backtest_analysis". The ".py" suffix is optional for both.
            params: Passed to the notebook, which reads them with pf.hub.load_params(__file__).
                If the template declares `[tool.pfund.parameters]` in its PEP 723 header,
                they must match it (declared keys, required keys, types);
                otherwise any parameters are accepted.
                An official template also takes the component it analyzes, e.g. a strategy,
                and builds its parameters from it, e.g. with pf.hub.get_backtest_params().
            settings: The template's settings to change, the others keep their default.
                The notebook reads them with pf.hub.load_settings(__file__).

        Raises:
            FileNotFoundError: If `name` is neither a notebook file nor a bundled template.
            TypeError: If a component is passed to a template that can't build its parameters from one.
            ValueError: If a parameter or setting is not declared, or a required parameter is missing.
            TypeError: If the value of a parameter or setting does not match its declared type.
        """
        self.name = name
        self.path = self._resolve_path(name)
        self.params = (
            dict(params)
            if isinstance(params, dict)
            else self._build_params(params)
            if params is not None
            else {}
        )
        # None if the template declares no parameters, i.e. it accepts any
        self.spec = get_template_parameters(self.path)
        if self.spec is not None:
            _validate_parameters(self.path, self.spec, self.params)
            defaults = {
                name: param["default"]
                for name, param in self.spec.items()
                if "default" in param
            }
            self.params = defaults | self.params
        # every declared setting, None if it is not given and has no default
        self.settings = _resolve_settings(self.path, settings or {})

    @staticmethod
    def _resolve_path(name: str) -> Path:
        filename = name if name.endswith(".py") else f"{name}.py"
        if Path(filename).is_file():
            return Path(filename)
        bundled = files(_NOTEBOOKS_ROOT) / filename
        if not bundled.is_file():
            raise FileNotFoundError(
                f"no notebook file or bundled template named {name!r}"
            )
        return Path(str(bundled))

    def _build_params(self, component: BaseStrategy) -> dict[str, str]:
        """Builds an official template's parameters from the component it analyzes, see _OFFICIAL_PARAM_BUILDERS."""
        # NOTE: relative to the group's dir, files() of the root (a namespace package) isn't a plain path
        official_dir = Path(str(files(_NOTEBOOKS_ROOT) / _OFFICIAL_GROUP)).resolve()
        official_name = (
            f"{_OFFICIAL_GROUP}/{self.path.resolve().relative_to(official_dir).with_suffix('').as_posix()}"
            if self.is_official
            else None
        )
        if official_name not in _OFFICIAL_PARAM_BUILDERS:
            raise TypeError(
                f"pf.Template({self.name!r}) can't build its parameters from a component, pass a params dict instead, "
                + "e.g. pf.hub.get_backtest_params(strategy) if it declares the same parameters as "
                + f"{list(_OFFICIAL_PARAM_BUILDERS)}"
            )
        return _OFFICIAL_PARAM_BUILDERS[official_name](component)

    @property
    def is_official(self) -> bool:
        """Whether this is a template bundled with pfund (not a user's file of the same name)."""
        official_dir = Path(str(files(_NOTEBOOKS_ROOT) / _OFFICIAL_GROUP)).resolve()
        return self.path.resolve().is_relative_to(official_dir)

    def _warn_if_third_party(self) -> None:
        """Warn, once per template per process, that a non-official template is third-party code."""
        path = self.path.resolve()
        if self.is_official or path in _warned_paths:
            return
        _warned_paths.add(path)
        warnings.warn(
            f"pf.Template({self.name!r}) is not an official pfund template.\n"
            + _THIRD_PARTY_WARNING.format(packages="it requires"),
            UserWarning,
            stacklevel=3,
        )

    def _check_dependencies(self) -> None:
        """Check that this environment has the packages the template's PEP 723 header requires.

        Used when the template runs in the current environment, i.e. pf.analyze(..., show=False),
        instead of in its own sandbox; pfund never installs them.

        Raises:
            ImportError: If a required package is missing or at a version the header does not allow,
                or the running Python does not match the header's `requires-python`.
        """
        import importlib.metadata
        import platform

        try:
            from packaging.requirements import Requirement
            from packaging.specifiers import SpecifierSet
        except ImportError as err:
            raise ImportError(
                "packaging is required to check a template's dependencies. "
                + "Install it with: pip install packaging"
            ) from err

        metadata = _read_script_metadata(self.path) or {}
        label = f"pf.Template({self.name!r})"
        python_version = platform.python_version()
        if (requires_python := metadata.get("requires-python")) and not SpecifierSet(
            requires_python
        ).contains(python_version, prereleases=True):
            raise ImportError(
                f"{label} requires Python {requires_python}, this environment runs {python_version}"
            )

        problems: list[tuple[str, str]] = []  # (requirement, why)
        for dependency in metadata.get("dependencies", []):
            requirement = Requirement(dependency)
            if requirement.marker is not None and not requirement.marker.evaluate():
                continue
            extras = (
                f"[{','.join(sorted(requirement.extras))}]"
                if requirement.extras
                else ""
            )
            spec = f"{requirement.name}{extras}{requirement.specifier}"
            try:
                installed = importlib.metadata.version(requirement.name)
            except importlib.metadata.PackageNotFoundError:
                problems.append((spec, "not installed"))
                continue
            if not requirement.specifier.contains(installed, prereleases=True):
                problems.append((spec, f"installed: {installed}"))
        if not problems:
            return

        width = max(len(spec) for spec, _ in problems)
        packages = " ".join(f'"{spec}"' for spec, _ in problems)
        message = (
            f"{label} needs packages that are missing or at the wrong version in this environment:\n"
            + "".join(f"  {spec:<{width}}  ({why})\n" for spec, why in problems)
            + "Add them with your package manager, e.g.:\n"
            + f"  pip install {packages}\n"
            + f"  uv add {packages}\n"
            + f"  pixi add --pypi {packages}"
        )
        if not self.is_official:
            message += "\n\n" + _THIRD_PARTY_WARNING.format(packages="above")
        raise ImportError(message)

    @property
    def _cli_args(self) -> list[str]:
        """The parameters and settings as the "--key=value" CLI args the notebook is run with."""
        values = self.params | self.settings
        return [
            f"--{name}={_encode_parameter(value)}"
            for name, value in values.items()
            if value is not None
        ]

    def compute_metrics(self) -> Any:
        """Compute the template's metrics without opening the notebook.

        The notebook is imported in the current environment (no UI, no server), which must have the packages
        its PEP 723 header requires, and its compute_metrics(params, settings) is called.

        A fresh module is loaded on every call and never added to sys.modules, so the same template
        used twice with different parameters never shares state.

        Examples:
            template = pf.Template("pfund_official/backtest_analysis", strategy, settings={"split": "val"})
            template.compute_metrics()

        Returns:
            The result of the notebook's compute_metrics(), e.g. {"Sharpe": 0.62, ...}.

        Raises:
            ImportError: If the current environment lacks the template's packages.
            NotImplementedError: If the template defines no compute_metrics(), i.e. it can only be
                opened as a notebook.
        """
        self._check_dependencies()
        self._warn_if_third_party()
        module_name = f"_pfund_template_{self.path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, self.path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {self.path} as a Python module")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        compute_metrics = getattr(module, "compute_metrics", None)
        if not callable(compute_metrics):
            raise NotImplementedError(
                f"pf.Template({self.name!r}) defines no compute_metrics(), "
                + "so it can only be opened as a notebook (show=True)"
            )
        return compute_metrics(params=self.params, settings=self.settings)

    def __repr__(self) -> str:
        return f"Template({self.name!r}, params={self.params!r}, settings={self.settings!r})"
