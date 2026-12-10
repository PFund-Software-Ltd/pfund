"""`pfund model list|show`: the models and checkpoints stored in pfund's data path, to pick one for model.load(artifact_path=...)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pfund._pfeed_source.component.data_handler import ModelArtifactMetadata

import json
from pathlib import Path

import click


def _read_manifest(dir_path: Path) -> dict[str, dict[str, Any]]:
    """The committed files of a BlobIO partition dir with their stamps, {} if it has none, see BlobIO."""
    from pfeed.io.blob_io import BlobIO

    manifest_path = dir_path / BlobIO.METADATA_FILE_NAME
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text())[BlobIO.FILES_KEY]


def _parse_stamp(stamp: dict[str, Any]) -> ModelArtifactMetadata:
    from pfund._pfeed_source.component.data_handler import ModelArtifactMetadata

    return ModelArtifactMetadata.model_validate(stamp)


def _format_time(stamp: ModelArtifactMetadata) -> str:
    return stamp.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")


def _iter_split_dirs(component_dir: Path):
    """The split dirs of a component that can hold a model, sorted, e.g. split=721_1d/train, split=WalkForward_1d/train/fold=3.

    See BacktestMixin._get_split_relative_path().
    """
    for recipe_dir in _iter_dirs(component_dir):
        if not recipe_dir.name.startswith("split="):
            continue
        for part_dir in _iter_dirs(recipe_dir):
            yield part_dir
            for fold_dir in _iter_dirs(part_dir):
                if fold_dir.name.startswith("fold="):
                    yield fold_dir


def _iter_dirs(path: Path, name: str | None = None):
    """The sub dirs of `path`, sorted, only `name` if given (case-insensitive)."""
    if not path.is_dir():
        return
    for child in sorted(path.iterdir()):
        if child.is_dir() and (name is None or child.name.lower() == name.lower()):
            yield child


@click.group()
def model():
    """List and inspect the stored models and checkpoints."""


@model.command("list")
@click.option("--engine", "-e", "engine_name", help="Only this engine's models")
@click.option("--env", help="Only this environment, e.g. BACKTEST")
@click.option("--project", help="Only this project")
@click.option("--run", help="Only this run")
@click.option("--name", "-n", "model_name", help="Only the models with this name")
@click.option(
    "--data-path",
    type=click.Path(path_type=Path),
    help="pfund's data path, defaults to the config's, e.g. if a datalake with its own base_path was used",
)
def list_models(
    engine_name: str | None,
    env: str | None,
    project: str | None,
    run: str | None,
    model_name: str | None,
    data_path: Path | None,
):
    """Show the stored models and checkpoints as a tree, with what each was trained on."""
    from rich.console import Console
    from rich.markup import escape
    from rich.text import Text
    from rich.tree import Tree

    from pfund._pfeed_source.base.data_model import PFundBaseDataModel
    from pfund._pfeed_source.component.data_model import CheckpointArtifact
    from pfund.config import get_config
    from pfund.enums import ComponentType

    data_path = data_path or Path(get_config().data_path)
    models_dir_name = ComponentType.model.to_plural()
    checkpoints_dir_name = CheckpointArtifact.CHECKPOINTS_DIR_NAME

    def file_label(file_path: Path, stamp: ModelArtifactMetadata, label: str) -> Text:
        # the full path on its own line, unwrapped, so it copies as one line into model.load(artifact_path=...)
        # or `pfund model show`; a Text, not markup, so a "[" in the path isn't read as a style
        return Text.assemble(
            label,
            "  ",
            (_format_time(stamp), "dim"),
            "\n",
            (str(file_path), "blue"),
            no_wrap=True,
            overflow="ignore",
        )

    num_files = 0
    root = Tree(f"[bold]{data_path}[/bold]")
    # <data_path>/<engine>/runs/<env>/<project>/<run>/models/<name>/split=<recipe>_<res>/<part>/[fold=<n>/]..., see PFundComponentDataHandler._create_dataset_key()
    for engine_dir in _iter_dirs(data_path, engine_name):
        runs_dir = engine_dir / PFundBaseDataModel.RUNS_DIR_NAME
        engine_tree: Tree | None = None
        for env_dir in _iter_dirs(runs_dir, env):
            for project_dir in _iter_dirs(env_dir, project):
                for run_dir in _iter_dirs(project_dir, run):
                    run_tree: Tree | None = None
                    for model_dir in _iter_dirs(run_dir / models_dir_name, model_name):
                        model_tree: Tree | None = None
                        for data_dir in _iter_split_dirs(model_dir):
                            models = {
                                file_name: _parse_stamp(stamp)
                                for file_name, stamp in _read_manifest(data_dir).items()
                            }
                            checkpoints: list[
                                tuple[int, Path, ModelArtifactMetadata]
                            ] = []
                            for step_dir in _iter_dirs(data_dir / checkpoints_dir_name):
                                step = step_dir.name.removeprefix("step=")
                                if step == step_dir.name or not step.isdigit():
                                    continue
                                for file_name, stamp in _read_manifest(
                                    step_dir
                                ).items():
                                    checkpoints.append(
                                        (
                                            int(step),
                                            step_dir / file_name,
                                            _parse_stamp(stamp),
                                        )
                                    )
                            if not models and not checkpoints:
                                continue
                            checkpoints.sort(key=lambda checkpoint: checkpoint[0])
                            # one split, so its model and checkpoints are trained on the same rows,
                            # after the same loaded history in the usual flow; the model's is shown first
                            stamps = [
                                *models.values(),
                                *(stamp for *_, stamp in checkpoints),
                            ]
                            trained_on = next(
                                (
                                    stamp.trained_on
                                    for stamp in stamps
                                    if stamp.trained_on
                                ),
                                [],
                            )
                            if engine_tree is None:
                                engine_tree = root.add(
                                    f"[bold]{engine_dir.name}[/bold]  [dim](engine)[/dim]"
                                )
                            if run_tree is None:
                                run_tree = engine_tree.add(
                                    f"{env_dir.name} / {project_dir.name} / {run_dir.name}"
                                )
                            if model_tree is None:
                                model_tree = run_tree.add(
                                    f"[bold cyan]{model_dir.name}[/bold cyan]"
                                )
                            # one line per training, oldest first, see BaseModel.trained_on
                            trained_on_lines = (
                                "".join(
                                    f"\n[green]{escape(str(entry))}[/green]"
                                    for entry in trained_on
                                )
                                if trained_on
                                else "  [green]trained on: unknown[/green]"
                            )
                            data_tree = model_tree.add(
                                f"{data_dir.relative_to(model_dir).as_posix()}{trained_on_lines}"
                            )
                            for file_name, stamp in models.items():
                                data_tree.add(
                                    file_label(data_dir / file_name, stamp, file_name)
                                )
                                num_files += 1
                            if checkpoints:
                                checkpoints_tree = data_tree.add(checkpoints_dir_name)
                                for step, file_path, stamp in checkpoints:
                                    # the step dir holds the file, like the split dir holds the model's
                                    checkpoints_tree.add(f"step={step}").add(
                                        file_label(file_path, stamp, file_path.name)
                                    )
                                    num_files += 1
    if num_files == 0:
        click.echo(f"No stored models found in {data_path}")
        return
    # unlimited width: the tree never wraps a path itself (that would indent it mid-path), the terminal soft-wraps it,
    # so a path copies as one line. NOTE: print(width=...) can't do it, rich caps it at the console's width
    Console(width=10_000).print(root, crop=False)


@model.command("show")
@click.argument(
    "artifact_path", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
def show_model(artifact_path: Path):
    """Show the details of a stored model or checkpoint file: its stamp and its component's metadata.json.

    ARTIFACT_PATH is the file's path, e.g. one printed by `pfund model list`.
    """
    from rich.console import Console
    from rich.markup import escape
    from rich.pretty import Pretty
    from rich.table import Table

    from pfund._pfeed_source.component.data_handler import PFundComponentDataHandler
    from pfund.enums import ComponentType

    path = artifact_path.expanduser().resolve()
    # models and checkpoints are in a split=<recipe>_<res> dir, the component dir's own files (source.py, metadata.json) aren't
    is_in_data_dir = any(parent.name.startswith("split=") for parent in path.parents)
    stamp = _read_manifest(path.parent).get(path.name)
    if not is_in_data_dir or stamp is None:
        raise click.ClickException(
            f"{path} is not a stored model or checkpoint file, see `pfund model list`"
        )
    metadata = _parse_stamp(stamp)

    console = Console()
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column(style="bold")
    table.add_column(overflow="fold")
    table.add_row("file", str(path))
    table.add_row("size", f"{path.stat().st_size:,} bytes")
    table.add_row("created at", _format_time(metadata))
    table.add_row("pfund version", metadata.pfund_version)
    # one row per training, oldest first, see BaseModel.trained_on
    if not metadata.trained_on:
        table.add_row("trained on", "unknown (not recorded)")
    for i, entry in enumerate(metadata.trained_on):
        table.add_row("trained on" if i == 0 else "", escape(str(entry)))
    table.add_row("component sha256", str(metadata.component_sha256))
    table.add_row("source sha256", str(metadata.source_sha256))
    console.print(table)

    # the component's dir is the one under models/, e.g. .../models/<name>/split=721_1d/train/model.safetensors
    models_dir_name = ComponentType.model.to_plural()
    component_dir = next(
        (parent for parent in path.parents if parent.parent.name == models_dir_name),
        None,
    )
    component_metadata_path = (
        component_dir / PFundComponentDataHandler.METADATA_FILE_NAME
        if component_dir
        else None
    )
    if component_metadata_path is None or not component_metadata_path.is_file():
        click.echo("\nNo metadata.json found for its component")
        return
    console.print(f"\n[bold]{component_metadata_path}[/bold]")
    console.print(Pretty(json.loads(component_metadata_path.read_text())))
