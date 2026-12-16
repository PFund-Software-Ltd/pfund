from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from pfund.hub import _NOTEBOOKS_ROOT
from pfund.hub.parameter import _validate_parameters, get_template_parameters


class Template:
    """An analytics notebook template together with the parameters to open it with, see pf.analyze().

    The parameters are checked against the template's declared `[tool.pfund.parameters]`
    when the Template is created, so a mistake fails here, before any notebook is opened.

    Examples:
        pf.Template("pfund_official/backtest_analysis", params={"test_param": 1})
        pf.Template("my_experiment/my_template.py")
    """

    def __init__(
        self,
        name: str,
        params: dict[str, str | int | float | bool] | None = None,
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

        Raises:
            FileNotFoundError: If `name` is neither a notebook file nor a bundled template.
            ValueError: If a parameter is not declared, or a required one is missing.
            TypeError: If a parameter's value does not match its declared type.
        """
        self.name = name
        self.path = self._resolve_path(name)
        self.params = dict(params or {})
        # None if the template declares no parameters, i.e. it accepts any
        self.spec = get_template_parameters(self.path)
        if self.spec is not None:
            _validate_parameters(self.path, self.spec, self.params)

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

    def __repr__(self) -> str:
        return f"Template({self.name!r}, params={self.params!r})"
