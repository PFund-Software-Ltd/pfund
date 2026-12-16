from __future__ import annotations

# import importlib.util  # used by download_templates()
# from concurrent.futures import ThreadPoolExecutor  # used by download_templates()
from importlib.resources import files
from pathlib import Path

from pfund.hub.component_params import get_backtest_params
from pfund.hub.parameter import get_template_parameters, load_params

__all__ = [
    "copy_template",
    "create_template",
    "get_backtest_params",
    "get_template_parameters",
    "load_params",
]

# Root package holding the bundled, official notebooks: pfund.hub.notebooks.<group>.<name>.py
_NOTEBOOKS_ROOT = "pfund.hub.notebooks"

# Stub of a new analytics notebook template, see create_template()
_TEMPLATE_STUB = """# /// script
# dependencies = [
#     "marimo",
#     "pfund",
# ]
#
# # Parameters this notebook accepts from pf.analyze(), read with pf.hub.load_params(__file__).
# # Uncomment to declare them; without this table the notebook accepts any parameters.
# # Types: str, int, float, bool.
# # [tool.pfund.parameters]
# # component_name = { type = "str", required = true }
# # risk_free_rate = { type = "float", default = 0.0 }
# ///
import marimo

app = marimo.App()

with app.setup:
    import marimo as mo

    import pfund as pf

    # parameters passed by pf.analyze(), declared in [tool.pfund.parameters] in the header above;
    # empty when the notebook is imported instead of run by marimo
    params = pf.hub.load_params(__file__)


@app.function
def compute_metrics() -> dict:
    \"\"\"Compute this template's metrics: the template's entry point for programmatic use.

    pf.analyze(..., show=False) imports this notebook without opening it, calls
    compute_metrics(**template.params) and returns its result. The cells below call it too,
    with `params`, so the notebook and programmatic use share the same computation.

    Guidelines:
        - Take each parameter declared in [tool.pfund.parameters] as a keyword argument,
          with the same default, e.g. `def compute_metrics(run_name: str, slippage: float = 0.0)`.
        - Use only names from the setup cell and other @app.function's (marimo's rule for
          functions reusable outside the notebook): put every import in the setup cell.
        - Do not read UI elements: if a UI control should change the result,
          make it a parameter and pass the control's value in from a cell.
        - Return the results as a dict, e.g. {"sharpe_ratio": 1.2, "max_drawdown": -0.18}.
    \"\"\"
    return {}


@app.cell
def _():
    metrics = compute_metrics(**params)
    metrics
    return


if __name__ == "__main__":
    app.run()
"""


def create_template(path: str) -> str:
    """Create a new analytics notebook template, to be opened with pf.analyze().

    Args:
        path: Where to write the template, relative to the current working directory
            or absolute, e.g. "my_template.py".

    Returns:
        The path of the created template.

    Raises:
        FileExistsError: If a file already exists at `path`, it is never overwritten.
    """
    dest = Path(path)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(_TEMPLATE_STUB)
    return str(dest)


def copy_template(name: str, output_path: str | None = None) -> str:
    """Copy an official template to a user-owned path, as the starting point of your own template.

    Args:
        name: The official template as "<group>/<template>" (the ".py" suffix is optional),
            e.g. "pfund_official/backtest_analysis".
        output_path: Where to write the copy, relative to the current working directory or absolute.
            Defaults to the template's file name in the current working directory,
            e.g. "./backtest_analysis.py".

    Returns:
        The path of the copy.

    Raises:
        FileNotFoundError: If there is no official template named `name`.
        FileExistsError: If a file already exists at the destination, it is never overwritten.
    """
    filename = name if name.endswith(".py") else f"{name}.py"
    source = files(_NOTEBOOKS_ROOT) / filename
    if not source.is_file():
        raise FileNotFoundError(f"no official template named {name!r}")
    dest = Path(output_path) if output_path is not None else Path(Path(filename).name)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(source.read_bytes())
    return str(dest)


# TODO: move to pfund_hub (separate package), downloading templates from the community server.
# _download() was removed; the copy logic of a bundled template is in copy_template().
# def download_templates(
#     names: list[str],
#     *,
#     local_dir: str = "./pfund_hub/notebooks",
#     force: bool = False,
#     num_workers: int = 8,
# ) -> list[str]:
#     """Download official notebooks into a local, user-owned dir.
#
#     Args:
#         names: Notebooks to download, each as "<group>/<notebook>" (the ".py"
#             suffix is optional), e.g. ["pfund_official/default_backtest"]. The
#             group is required; a bare "default_backtest" raises ValueError.
#         local_dir: Directory to copy the notebooks into. Each notebook keeps its
#             "<group>/<notebook>.py" sub-path under here, so groups never collide.
#         force: If False (default), an already-downloaded notebook is left
#             untouched so your local edits survive. If True, overwrite it with the
#             pristine official version, discarding local changes.
#         num_workers: Max notebooks fetched concurrently.
#
#     Returns:
#         The local path of each downloaded notebook, in the order of `names`.
#
#     Running the notebooks is the user's job, e.g.:
#
#         marimo edit ./pfund_hub/notebooks/pfund_official/default_backtest.py
#
#     Raises:
#         ImportError: If marimo is not installed (needed to run the notebooks).
#     """
#     if importlib.util.find_spec("marimo") is None:
#         raise ImportError(
#             "marimo is required to run the notebooks but is not installed. "
#             + "Install it with: pip install marimo"
#         )
#
#     dest = Path(local_dir)
#
#     def _fetch(name: str) -> str:
#         return _download(name, local_dir=dest, force=force)
#
#     with ThreadPoolExecutor(max_workers=num_workers) as executor:
#         paths = list(executor.map(_fetch, names))
#
#     print(
#         f"Downloaded {len(paths)} notebook(s) to {dest}/. Run one with:\n"
#         + f"    marimo edit {paths[0]}"
#         if paths
#         else f"No notebooks downloaded to {dest}/."
#     )
#     return paths
