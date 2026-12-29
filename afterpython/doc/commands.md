# CLI Commands

| Command | Description |
| --- | --- |
| [`pfund settings`](#pfund-settings) | Manage per-engine `settings.toml` files |
| [`pfund model`](#pfund-model) | List and inspect stored models and checkpoints |
| [`pfund ducklake`](#pfund-ducklake) | Maintain a component's DuckLake tables |
| [`pfund config`](#pfund-config) | View and change the configuration |
| [`pfund remove`](#pfund-remove) | Remove caches, data, and logs |

Run `pfund <command> --help` for the full details of any command.

---

(pfund-settings)=
## `pfund settings`

Manage an engine's `settings.toml` file under `~/.pfund/config/<engine_name>/settings.toml`.

| Command | Description |
| --- | --- |
| `where` | Print the `settings.toml` file path |
| `open [EDITOR]` | Open `settings.toml` in your editor (or `-E` for `$VISUAL` / `$EDITOR`) |
| `reset` | Back up `settings.toml` to `settings.toml.bak` and remove it (recreated with defaults on the engine's next run) |

Every subcommand accepts `--engine-name` / `-e` (default: `engine`).

```bash
pfund settings where
pfund settings open -e my_engine
pfund settings reset
```

See [Engine Settings](config.md#engine-settings) for details.

---

(pfund-model)=
## `pfund model`

List and inspect models and checkpoints stored in `pfund`'s data path.

### `pfund model list`

```text
pfund model list [OPTIONS]
```

Prints stored models and checkpoints as a tree, along with what each was trained on and the full artifact path (ready to pass to `model.load(artifact_path=...)` or `pfund model show`).

```{warning}
Only load a scikit-learn model (`.joblib`) from a source you trust. The file is a pickle, which can run any code on your computer when it's loaded. This applies to both `model.load(artifact_path=...)` and `add_model(..., load=...)`.
```

| Option | Description | Default |
| --- | --- | --- |
| `--engine`, `-e` | Filter by engine name | all |
| `--env` | Filter by environment, e.g. `BACKTEST` | all |
| `--project` | Filter by project | all |
| `--run` | Filter by run | all |
| `--name`, `-n` | Filter by model name | all |
| `--data-path` | Override `pfund`'s data path | `pfund`'s data path |

### `pfund model show`

```text
pfund model show ARTIFACT_PATH
```

Prints the artifact's stamp (size, creation time, `pfund` version, `trained_on` history, hashes) and its component's `metadata.json`.

```bash
pfund model list --env BACKTEST --name MyModel
pfund model show ~/.pfund/data/engine/runs/BACKTEST/.../model.safetensors
```

---

(pfund-ducklake)=
## `pfund ducklake`

```text
pfund ducklake [OPTIONS] COMMAND
```

Maintains a component's DuckLake tables stored under `pfund`'s engine-scoped data path.

| Option | Description | Default |
| --- | --- | --- |
| `--component-name` | Component name (required unless `--base-path` is given) | |
| `--component-type` | Component type: `strategy`, `model`, or `feature` | `strategy` |
| `--engine-name`, `-e` | Engine name scoping the storage path | `engine` |
| `--env` | Environment of the run, e.g. `BACKTEST`, `SANDBOX` | `BACKTEST` |
| `--project` | Project of the run | `default_project` |
| `--run` | Run of the component | `default_run` |
| `--base-path` | Override the DuckLake directory directly | resolved from options above |

| Command | Description |
| --- | --- |
| `optimize` | Compact all tables into fewer, larger Parquet files to speed up reads |
| `vacuum` | Delete history older than the retention period (`--retention-hours`, default `168`). Dry run by default; add `--no-dry-run` (`-n`) to actually delete |

```bash
pfund ducklake --component-name SMACross optimize
pfund ducklake --component-name SMACross vacuum --no-dry-run
```

```{tip}
Run `vacuum` after `optimize`: `optimize` only adds files, and the replaced ones stay on disk until `vacuum` deletes them.
```

---

(pfund-config)=
## `pfund config`

| Command | Description |
| --- | --- |
| `list` | Print the config and the config file's path |
| `where` | Print the config directory |
| `set` | Change the data (`--data`), log (`--log`), or cache (`--cache`) path |
| `open` | Open the config file (`-c`) or `logging.yaml` (`-l`) in your editor |
| `reset` | Reset the config file (`-c`) or `logging.yaml` (`-l`) to defaults, all of them if no flag is given |

See [Configuration](config.md) for details.

---

(pfund-remove)=
## `pfund remove`

Alias: `pfund rm`

| Command | Description |
| --- | --- |
| `data [TARGET]` | Remove a file/folder under the data path, or empty it if no `TARGET` is given |
| `log [TARGET]` | Remove a file/folder under the log path, or empty it if no `TARGET` is given |
| `cache [TARGET]` | Remove a file/folder under the cache path, or empty it if no `TARGET` is given |

Asks for confirmation first; add `-y` to skip it.

```bash
pfund rm data some_folder
pfund rm cache -y
```

---

## `pfund-shell`

`pfund` comes with `pfund-shell`, an interactive shell that brings together the commands of every installed package in the PFund ecosystem (e.g. `pfund`, `pfeed`) in one place, with autocompletion:

```bash
pfund-shell
```
