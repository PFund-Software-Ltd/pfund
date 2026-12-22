# Configuration

`pfund` creates a config file at `~/.pfund/config/` on first use.

## View Config

```python
import pfund as pf

config = pf.get_config()
```

Or from the command line:
```bash
pfund config list   # print the config and the config file's path
pfund config where  # print the config directory
```

```{note} Can I change the config directory?
:class: dropdown
Unlike the data, log, and cache paths, the config directory (`~/.pfund/config/`) is fixed, since `pfund` needs it to find the config file.
```

---

## Change Config

### In Python

Call `pf.configure()` **before** anything else. Only the options you pass are changed:
```python
pf.configure(
    data_path="path/to/data",
    log_path="path/to/logs",
    cache_path="path/to/cache",
    show_progress_bar=False,
)
```

Changes apply to the current session only. Pass `persist=True` to also save them to the config file.

| Option | Default | Description |
| --- | --- | --- |
| `data_path` | `~/.pfund/data/` | where data is stored |
| `log_path` | `~/.pfund/logs/` | where logs are written |
| `cache_path` | `~/.pfund/cache/` | where cached materialized data is stored |
| `show_progress_bar` | `True` | whether progress bars are shown |

### From the Command Line

This changes the config file directly:
```bash
pfund config set --data path/to/data --log path/to/logs --cache path/to/cache
```

Or open the config file in your editor:
```bash
pfund config open --config-file
```

To restore the defaults:
```bash
pfund config reset --config-file
```

---

## Logging

`pfund` logs follow the [Python logging config](https://docs.python.org/3/library/logging.config.html) format, defined in a `logging.yaml` file in the config directory.

To change it for the current session, call `pf.configure_logging()` before creating an engine. Your settings are merged on top of `logging.yaml`:
```python
# only print WARNING and above to the console
pf.configure_logging({"handlers": {"stream_handler": {"level": "WARNING"}}})

# or set every logger and handler to DEBUG
pf.configure_logging(debug=True)
```

To change it permanently, edit `logging.yaml`:
```bash
pfund config open --logging-file
```

---

## Engine Settings

While `config.yaml` holds global paths and preferences, each engine has its own settings file at `~/.pfund/config/<engine_name>/settings.toml`.

In Python, pass `pf.BacktestEngineSettings` or `pf.TradeEngineSettings` when creating an engine to override options like `auto_download_data` or `cache_materialized_data`.

You can also inspect or manage an engine's `settings.toml` from the command line (defaults to `--engine-name engine`):
```bash
pfund settings where                   # print the settings.toml path
pfund settings open                    # open settings.toml in your editor
pfund settings reset                   # back up and remove settings.toml (recreated on next run)
pfund settings open -e my_engine       # target a specific engine by name
```
