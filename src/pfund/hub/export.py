from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pfund.hub.template import Template

from pathlib import Path


def export_html(
    template: Template | str,
    output_path: str,
    include_code: bool = False,
    overwrite: bool = False,
) -> str:
    """Run a template and save the result as an HTML file, e.g. to keep or share a report.

    The notebook runs in an isolated env, like in pf.analyze(). The file can be opened without
    pfund, but needs internet, because it loads marimo's page code from a CDN. Charts stay
    interactive, but controls such as inputs and dropdowns do nothing and keep their default
    values, because no Python runs behind the page.

    Args:
        template: The notebook to export, see pf.Template, or just its name if it needs no parameters.
        output_path: Where to write the HTML file, relative to the current working directory
            or absolute, e.g. "report.html".
        include_code: If True, the file also contains the notebook's code.
        overwrite: If True, replace an existing file at `output_path`.

    Returns:
        The path of the HTML file.

    Raises:
        ImportError: If marimo is not installed.
        FileExistsError: If a file already exists at `output_path` and `overwrite` is False.
        RuntimeError: If the notebook fails to run; nothing is written, an existing file is kept.
    """
    import importlib.util
    import shutil
    import subprocess
    import sys
    import tempfile

    from pfund.hub.parameter import _encode_parameter
    from pfund.hub.template import Template

    if importlib.util.find_spec("marimo") is None:
        raise ImportError(
            "marimo is required to export the analytics notebooks but is not installed. "
            + "Install it with: pip install marimo"
        )
    dest = Path(output_path)
    if dest.exists() and not overwrite:
        raise FileExistsError(f"{dest} already exists, pass overwrite=True to replace it")
    if not isinstance(template, Template):
        template = Template(template)
    template._warn_if_third_party()

    # marimo writes the file even if a cell failed, so only move it to `dest` once the export succeeded
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "export.html"
        notebook_path = template.path
        if template.is_official:
            # marimo also saves the outputs in __marimo__/ next to the notebook:
            # export a copy, so a user's results never end up in the installed pfund package
            notebook_path = Path(tmp_dir) / template.path.name
            shutil.copyfile(template.path, notebook_path)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "marimo",
                "export",
                "html",
                "--sandbox",
                "--include-code" if include_code else "--no-include-code",
                f"--output={tmp_path}",
                str(notebook_path),
                "--",
                *(f"--{k}={_encode_parameter(v)}" for k, v in template.params.items()),
            ],
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"failed to export {template.name!r}, see marimo's output above"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp_path, dest)
    return str(dest)
