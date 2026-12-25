from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload

if TYPE_CHECKING:
    import subprocess

    from pfund.hub.template import Template


@overload
def analyze(
    templates: Template | str | list[Template | str],
    show: Literal[True] = ...,
    watch: bool = ...,
    edit: bool = ...,
    host: str = ...,
    port: int | None = ...,
    headless: bool = ...,
) -> None: ...


@overload
def analyze(
    templates: Template | str | list[Template | str],
    show: Literal[False],
    watch: bool = ...,
    edit: bool = ...,
    host: str = ...,
    port: int | None = ...,
    headless: bool = ...,
) -> list[Any]: ...


def analyze(
    templates: Template | str | list[Template | str],
    show: bool = True,
    watch: bool = False,
    edit: bool = False,
    host: str = "127.0.0.1",
    port: int | None = None,
    headless: bool = False,
) -> list[Any] | None:
    """Open analytics notebooks (marimo apps), or compute their metrics programmatically.

    show=True (default): every template is launched as its own `marimo run --sandbox` (or `marimo edit --sandbox`) server,
    i.e. in an isolated env built by uv from the notebook's PEP 723 header, so each notebook brings
    its own dependencies. This call blocks until every server has exited, e.g. shut down from
    marimo's UI; Ctrl+C stops all of them. The parameters are passed as the
    notebook's "--key=value" CLI args; read them in the notebook with pf.hub.load_params(__file__),
    which keeps str values such as "007" as str (`mo.cli_args()` alone would turn it into 7).

    show=False (programmatic use): no notebook is opened and no sandbox is used. Each template
    is imported in the current environment and its compute_metrics(**template.params) is called,
    e.g. by an agent or an optimization loop:

        templates = [pf.Template("pfund_official/backtest_analysis", params={...}), ...]
        for template, metrics in zip(templates, pf.analyze(templates, show=False)):
            ...

    The current environment must have the packages each template's PEP 723 header requires;
    pfund checks them first and never installs them.

    Templates other than the official ones ("pfund_official/...") are third-party code that pfund
    does not review; a warning is shown once per template, in both modes.

    Args:
        templates: Notebooks to open, each a pf.Template (a notebook with its parameters), e.g.
            pf.Template("pfund_official/backtest_analysis", params={...}),
            or just its name for a template opened without parameters.
            A single template or name may be passed on its own instead of a list.
            The same template may appear more than once, e.g. with different parameters.
        show: If True, open the notebooks and block until they are closed.
            If False, return each template's compute_metrics() result instead.
        watch: If True, reload the app whenever the notebook file is saved,
            e.g. while developing your own template in another editor.
        edit: If True, open the notebook in marimo's editor instead of as a read-only app.
            Edits are saved back to the notebook file, so for a bundled template this
            modifies the installed pfund package; use pf.hub.copy_template() to edit a copy instead.
        host: Address the servers listen on. The default is only reachable from this machine;
            "0.0.0.0" opens them to the network. Without `edit`, no token is required, so anyone
            who can reach the address can see the notebook.
        port: Port of the first template's server; each further template uses the next one,
            e.g. port=8000 opens three templates on 8000, 8001 and 8002.
            If None, marimo picks a free port for each.
        headless: If True, don't open a browser, e.g. on a remote server.

    Returns:
        None if `show` is True; otherwise each template's compute_metrics() result,
        in the order of `templates`.

    Raises:
        FileNotFoundError: If a template name is neither a notebook file nor a bundled template.
        ValueError, TypeError: If a template name's parameters are invalid, see pf.Template,
            or an option of the notebook servers, e.g. `watch` or `port`, is passed with show=False.
        ImportError: If show=False and the current environment lacks a template's packages.
        NotImplementedError: If show=False and a template defines no compute_metrics().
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

    if isinstance(templates, (Template, str)):
        templates = [templates]
    # resolve every template before launching any, so a bad one opens nothing
    resolved = [t if isinstance(t, Template) else Template(t) for t in templates]

    if not show:
        if watch or edit or host != "127.0.0.1" or port is not None or headless:
            raise ValueError(
                "watch, edit, host, port and headless only apply to show=True"
            )
        # check every template's packages before importing any
        for template in resolved:
            template._check_dependencies()
        for template in resolved:
            template._warn_if_third_party()
        return [template._compute_metrics() for template in resolved]

    for template in resolved:
        template._warn_if_third_party()
    servers: list[subprocess.Popen[bytes]] = []
    try:
        for i, template in enumerate(resolved):
            notebook_args = [
                f"--{k}={_encode_parameter(v)}" for k, v in template.params.items()
            ]
            servers.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "marimo",
                        "edit" if edit else "run",
                        "--sandbox=uv",
                        *(["--watch"] if watch else []),
                        f"--host={host}",
                        *([f"--port={port + i}"] if port is not None else []),
                        *(["--headless"] if headless else []),
                        str(template.path),
                        "--",
                        *notebook_args,
                    ],
                    # own process group, so _stop_server() can stop its uv and kernel processes too
                    start_new_session=True,
                )
            )
        # wait in short timeouts, not one blocking wait(): with many native threads (e.g. after
        # engine.run()), Ctrl+C can land on a worker thread and never wake a blocking wait()
        for server in servers:
            while True:
                try:
                    server.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
    finally:
        # on Ctrl+C or any error, never leave a server running
        for server in servers:
            _stop_server(server)


def _stop_server(server: subprocess.Popen[bytes], timeout: float = 5.0) -> None:
    """Stop a marimo server started by analyze() together with the processes it started."""
    import os
    import signal
    import subprocess

    if server.poll() is not None:
        return
    if os.name == "nt":
        # /T stops the whole process tree, /F forces it
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(server.pid)], capture_output=True
        )
        return
    try:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
