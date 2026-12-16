from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pfund.hub.template import Template


def analyze(
    templates: list[Template | str],
    watch: bool = False,
    edit: bool = False,
) -> None:
    """Open analytics notebooks (marimo apps), each with its template's parameters.

    Every template is launched as its own `marimo run --sandbox` (or `marimo edit --sandbox`) server,
    i.e. in an isolated env built by uv from the notebook's PEP 723 header, so each notebook brings
    its own dependencies; this call does not wait for them. The parameters are passed as the
    notebook's "--key=value" CLI args; read them in the notebook with pf.hub.load_params(__file__),
    which keeps str values such as "007" as str (`mo.cli_args()` alone would turn it into 7).

    Args:
        templates: Notebooks to open, each a pf.Template (a notebook with its parameters), e.g.
            pf.Template("pfund_official/backtest_analysis", params={...}),
            or just its name for a template opened without parameters.
            The same template may appear more than once, e.g. with different parameters.
        watch: If True, reload the app whenever the notebook file is saved,
            e.g. while developing your own template in another editor.
        edit: If True, open the notebook in marimo's editor instead of as a read-only app.
            Edits are saved back to the notebook file, so for a bundled template this
            modifies the installed pfund package; use pf.hub.copy_template() to edit a copy instead.

    Raises:
        FileNotFoundError: If a template name is neither a notebook file nor a bundled template.
        ValueError, TypeError: If a template name's parameters are invalid, see pf.Template.
    """
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("marimo") is None:
        raise ImportError(
            "marimo is required to run the analytics notebooks but is not installed. "
            + "Install it with: pip install marimo"
        )

    from pfund.hub.parameter import _encode_parameter
    from pfund.hub.template import Template

    # resolve every template before launching any, so a bad one opens nothing
    resolved = [t if isinstance(t, Template) else Template(t) for t in templates]
    for template in resolved:
        notebook_args = [
            f"--{k}={_encode_parameter(v)}" for k, v in template.params.items()
        ]
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "marimo",
                "edit" if edit else "run",
                "--sandbox=uv",
                *(["--watch"] if watch else []),
                str(template.path),
                "--",
                *notebook_args,
            ]
        )
