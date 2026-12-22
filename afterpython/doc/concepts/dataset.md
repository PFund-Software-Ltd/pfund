# Dataset Splits

Evaluating a strategy or ML model on the same data you used to train or tune it leads to **overfitting** and **look-ahead leakage**.

In `pfund`, dataset splitting is a first-class concept on `BacktestEngine` (in [vectorized mode](backtesting.md)) — not something each strategy, model, or feature does on its own. You define the split **once** on the engine, and `pfund` cuts every strategy, model, and feature along the exact same time boundaries and enforces split discipline automatically.

By default (`dataset_splits=None`, equivalent to `100`), 100% of your `data_range` is treated as the training set so quick experiments work without extra boilerplate.

```{tip} New to dataset splitting?
:class: dropdown
Train/validation/test splits, holdout, and walk-forward cross-validation are standard concepts from machine learning and quantitative finance — not specific to `pfund`. If you want deeper background before diving into how `pfund` implements them, search for **"train validation test split"**, **"time series cross-validation"**, or **"walk-forward analysis"**.
```

---

## The Four Split Parts

Every split divides your `data_range` chronologically into up to four named parts:

- **`"train"` (training set)** — Used to train models and strategies, such as fitting model weights or strategy parameters.
- **`"val"` (validation set)** — Used to compare models, tune hyperparameters, and iterate on ideas without touching the test set.
- **`"trainval"` (training + validation set)** — Everything before the test tail. Once you settle on a final model or parameter set, refit on `"trainval"` before the final evaluation.
- **`"test"` (test set)** — A **sealed tail** carved off the end of your date range first and kept untouched until the very end for an honest out-of-sample check.


---

## Holdout vs. Cross-Validation

```{iframe} /dataset-splits.html
:width: 100%
```

- **Holdout**: Pass a **3-digit shorthand** for `train`/`val`/`test` weights (e.g. `721` = 70/20/10, `802` = 80/0/20) or a **ratio dict** (e.g. `{"train": 0.7, "val": 0.2, "test": 0.1}`, or any two keys such as `{"train": 0.8, "test": 0.2}` where the missing third takes the remainder).
- **Cross-Validation**: Pass `{"test": 0.1, "folds": pf.WalkForward(n_splits=3)}` to carve off the sealed `"test"` tail and fold `"trainval"` — or pass `pf.WalkForward(n_splits=3)` directly with `test=0`. `pf.WalkForward` (built on scikit-learn's `TimeSeriesSplit`) is expanding by default, rolling with `max_train_size`, uses `val_size` for each fold's validation window, and supports `gap` to skip boundary bars when targets span multiple bars.
- **Any scikit-learn splitter**: Anything implementing `.split()` and `.get_n_splits()` (e.g. `TimeSeriesSplit`, `KFold`) works in place of `pf.WalkForward`. Randomized splitters require an integer `random_state` for reproducibility.

```python
import pfund as pf

# Holdout: 70% train / 20% val / 10% test (or e.g. {"train": 0.8, "test": 0.2})
engine = pf.BacktestEngine(data_range=("2024-01-01", "2024-12-31"), dataset_splits=721)

# Walk-forward cross-validation with a 10% sealed test tail
engine = pf.BacktestEngine(
    data_range=("2024-01-01", "2024-12-31"),
    dataset_splits={
        "test": 0.1,
        "folds": pf.WalkForward(n_splits=3, max_train_size=None, val_size=None, gap=0),
    },
)
```

---

## Using Splits & Built-in Guardrails

Under any split with a `"val"` or `"test"` set, reading any DataFrame (`data_df`, `features_df` / `X`, `signals_df`, `trading_df` / `df`, `full_df`) after `engine.run()` is **blocked** until you enter `engine.use_split()`:

```python
engine.run()

# Cross-validate across folds (omit fold= under holdout, "trainval", or "test")
for fold in range(engine.dataset_splits.num_folds):
    model.reset()  # restore initial weights so each fold starts from scratch
    with engine.use_split("train", fold=fold):
        ...  # fit model on model.X (or run strategy.backtest(strategy.X))
        model.save()

    with engine.use_split("val", fold=fold):
        model.load()  # automatically loads fold's "train" model
        preds = model.predict(model.X)

# Final refit on trainval, then evaluate once on the sealed test tail
model.reset()
with engine.use_split("trainval"):
    ...
    model.save()

with engine.use_split("test"):
    model.load()  # automatically loads the "trainval" refit
    test_preds = model.predict(model.X)
```

Using `with engine.use_split(...)` is recommended because it clears the active split automatically when the block exits.

```{warning} Using splits across notebook cells
In a notebook, a `with` block cannot span multiple cells. You can call `engine.use_split("train")` directly to keep that split active across subsequent cells, but remember to call `engine.clear_split()` when you are done — otherwise the active split stays set and may silently affect cells you run later.
```

---

## `split_resolution`

`pfund` cuts dataset splits on a single calendar time grid defined by `split_resolution` (default `"1d"` in `BacktestEngineSettings`), and every strategy, model, and feature maps its rows onto that grid by `date`.

- **Aligned across resolutions**: Even if a strategy runs on `1h` bars while a model runs on `1d` bars, they always share the exact same split boundaries — a timestamp can never fall in `"train"` for one and `"val"` for the other.
- **Must be equal to or coarser than every resolution**: Otherwise a split boundary would cut through the middle of a bar. For example, if any strategy, model, or feature runs on `1w` bars, set `split_resolution="1w"`:

```python
import pfund as pf

engine = pf.BacktestEngine(
    data_range=("2024-01-01", "2024-12-31"),
    dataset_splits=721,
    settings=pf.BacktestEngineSettings(split_resolution="1w"),
)
```
