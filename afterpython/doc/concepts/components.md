# Components

## Component
A component is a building block of your trading logic. There are three types, each with its own methods for you to write:

| Component | You write | Used in | What it returns |
| --- | --- | --- | --- |
| `pf.Strategy` | `backtest(X)` | vectorized backtesting | `X` with the backtest results added as columns, e.g. `signal`, `order_price`, `trade_price` and `position` |
| `pf.Strategy` | `trade(X)` | event-driven backtesting, sandbox, paper and live trading | a list of orders to place |
| `pf.Model` | `predict(X)` | everywhere | an array or tensor of predictions, with one row per row of `X` |
| `pf.Feature` | `transform(X)` | everywhere | one column of values, or a dict of columns if there is more than one |

`X` is a Polars DataFrame with the component's input features. See [Types of DataFrames](dataframes.md) for `X` and the other DataFrames a component has.

```{tip} Prototype fast, then write the real thing
A strategy has two versions of the same logic, one in `backtest()` and one in `trade()`. Most trading ideas don't work out, so you write the quick one first:
1. **Start with `backtest()`**: the vectorized version, written with Polars DataFrame operations that compute all signals on the whole dataset at once. It takes little code and runs fast, so you can try many ideas and drop the bad ones early.
2. **Move on to `trade()`**: once a strategy looks worth keeping, write its event-driven version, which decides what to order one bar at a time. Here you can build on your idea with details that aren't available in `backtest()`, e.g. reacting to your current positions, balances, open orders and fills. You only do this for your best ideas, and the same `trade()` takes you from event-driven backtesting all the way to live trading.

While you are still prototyping, just leave the body of `trade()` as `pass`.

See [Vectorized vs Event-Driven Backtesting](backtesting.md) for how the two differ.
```

---

## Signal

A signal is the output of a component. When a component is added to another one, its signals become columns in the parent's `X`:

- **Features and models** can output any values, e.g. a moving average or a predicted return.
- **Strategies** output trading decisions, e.g. buy or sell, see [Strategy Signals](#strategy-signals).

By default, a signal column is named after its component, e.g. a feature named `momentum` outputs the column `momentum`. If there is more than one column:

- a feature returns a dict, and its keys are the column names.
- a model's columns are numbered, e.g. `YourModel-0` and `YourModel-1`. Call `set_signal_cols()` to name them yourself.

### Strategy Signals

Where a strategy's signals come from depends on which method is running:

- **`backtest()`** (vectorized backtesting): you create the signals yourself, as the `signal` column of the DataFrame, usually with `create_signal()`. `pfund` then simulates the orders from them. These are not real order objects, only values in DataFrame columns such as `order_price` and `order_size`. See [Strategy Prototyping](prototyping.md) for how it works.
- **`trade()`** (event-driven backtesting and live trading): you return a list of orders, not signals. `pfund` derives the signal from those orders, e.g. buy orders give a buy signal, and no orders means no signal.

### Signals in `backtest()`
```{mermaid}
flowchart LR
    SIG["<b>signal</b>"]
    SIG -->|"NaN"| HOLD["<b>Hold</b><br/>No order"]
    SIG -->|"1.0 / -1.0"| OPEN["<b>Open or Flip</b><br/>Open long / short, or flip opposite"]
    SIG -->|"0.0"| FLAT["<b>Close Any</b><br/>Flatten any open position"]
    SIG -->|"+0.1 / -0.1"| DIR["<b>Directional Close</b><br/>Close short / close long only"]
```

| Value | Meaning | Behavior |
| --- | --- | --- |
| `1.0` | Buy | Open long or flip from short |
| `-1.0` | Sell | Open short or flip from long |
| `0.0` | Close any | Flatten any open position (long or short) |
| `0.1` | Close short | Close only if currently short |
| `-0.1` | Close long | Close only if currently long |
| `NaN` | Hold | Do nothing (keep current position) |

---

## Initialize Your Component

Write a normal `__init__` with your own parameters. Don't call `super().__init__()`, `pfund` does it for you:

```python
import polars as pl
import pfund as pf


class YourStrategy(pf.Strategy):
    def __init__(self, fast: int = 10, slow: int = 30):
        self.fast = fast
        self.slow = slow

    def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
        sma_fast = X["close"].rolling_mean(self.fast)
        sma_slow = X["close"].rolling_mean(self.slow)
        ...

    def trade(self, X: pl.DataFrame):
        pass


strategy = engine.add_strategy(YourStrategy(fast=5, slow=20), resolution="1m")
```

```{note} How does this work?
:class: dropdown
A metaclass wraps your `__init__`. It runs `pfund`'s own setup first, then your code, both with the same arguments.

`pfund` also records those arguments, so that it can tell `YourStrategy(fast=5)` from `YourStrategy(fast=10)` when it saves and loads results. Calling `super().__init__()` yourself runs the setup a second time and overwrites the recorded arguments.
```

A few rules to know:

- **Models and indicators have a required first argument**: `model` for a model, and `indicator` for a subclass of `pf.Indicator`.

---

## Primary Resolution & Extra Resolutions
- Every component runs on a **primary resolution**, which must be a **bar** resolution (e.g. `1m`, `5m`, `1h`, `1d`) — this drives `backtest(X)` and `trade(X)` across `BACKTEST`, `SANDBOX`, `PAPER`, and `LIVE`.
- **Extra resolutions** let a component also subscribe to other resolutions — including **tick** and **quote** data (handled via lifecycle hooks like `on_tick` / `on_quote`), e.g. for faster entries/exits or checking real-time bid-ask spreads.
- **Trade-off**: `BACKTEST` only replays bar data, so tick/quote hooks (`on_tick` / `on_quote`) are not executed in `BACKTEST` — they are tested in `SANDBOX` (including historical replay), `PAPER`, and `LIVE`.

```python
# primary resolution: 1m
strategy = engine.add_strategy(YourStrategy(), resolution="1m")
# extra resolutions: ticks and quotes
strategy.add_data("BYBIT", "BTC_USDT_PERP", resolutions=["1t", "1q"])
```

---

## Nesting Components

Components can be nested like LEGO bricks. A strategy can use models and features, and models and features can also use other models and features:

```text
strategy (1m)
├── feature (1m)
└── model (5m)
    └── feature (5m)
```

```python
feature = strategy.add_feature(YourFeature(), df_form="long")  # 1m, same as the strategy
feature.add_data("BYBIT", "BTC_USDT_PERP")

# a PyTorch or scikit-learn model can be added directly
model = strategy.add_model(your_sklearn_model, resolution="5m")
model.add_data("BYBIT", "BTC_USDT_PERP")

model_feature = model.add_feature(YourFeature(), name="model_feature", df_form="long")
model_feature.add_data("BYBIT", "BTC_USDT_PERP")
```

- **Resolution**: a child uses its parent's resolution by default. It can be coarser (e.g. a `5m` model in a `1m` strategy), but never finer.
- **Name**: a component is named after its class by default. Pass `name=` to use the same class more than once.

```{warning}
Only load a scikit-learn model (`.joblib`) from a source you trust. The file is a pickle, which can run any code on your computer when it's loaded. This applies to both `model.load(artifact_path=...)` and `add_model(..., load=...)`.
```

---

## `params` and `config`

Besides `__init__`, a component has two dicts that you can declare on the class:

```python
class YourFeature(pf.Feature):
    params = {"window": 20}
    config = {"lookback_period": 20}

    def transform(self, X: pl.DataFrame):
        return X["close"].rolling_mean(self.params["window"])
```

- **`params`** is for your own values, with any keys you like.
- **`config`** is for `pfund`'s settings, and only accepts these keys:

| `config` key | Meaning | Default (`None`) |
| --- | --- | --- |
| `lookback_period` | Number of latest rows passed to your method as `X` | the whole dataset |
| `warmup_period` | Number of rows needed before the component starts to compute signals | same as `lookback_period` |
| `max_rows` | Maximum number of rows kept in memory | no limit |

These settings apply when bars are processed one at a time, i.e. in event-driven backtesting and live trading. In vectorized backtesting, `X` always has the whole dataset.

To override them without changing the class, pass a dict or a TOML file before `engine.run()`. Keys you leave out keep their values:

```python
feature = YourFeature().load_params({"window": 50})
feature = YourFeature().load_params(file_path="params.toml")
```

```{tip} \_\_init\_\_ or params?
Both work. `params` is handy when you want to keep the values in a TOML file, separate from your code.
```

---

## Adding Data

Use `add_data()` to give a component its market data:

```python
strategy.add_data("BYBIT", "BTC_USDT_PERP")
strategy.add_data("BYBIT", "ETH_USDT_PERP")
```

- Each component has **its own data**. A child doesn't get its parent's data, so it can use different products.
- Add each product **once per component**, with all its [extra resolutions](#primary-resolution-extra-resolutions) in the same call.

See [Product](product.md) for how to write a product.

### `as_features`

`as_features` decides whether the raw data columns (e.g. `open`, `close`, `volume`) are included in `X`:

- **`as_features=True`** (default): `X` has the raw data columns and the signals of child components.
- **`as_features=False`**: `X` only has the signals of child components, so the component needs at least one child.

```python
# the model only learns from its features, not from the raw prices
model.add_data("BYBIT", "BTC_USDT_PERP", as_features=False)
```

The value must be the same in every `add_data()` call of a component. For strategies in vectorized backtesting it is always `True`, since the prices are needed to simulate the orders.

### `df_form`

`df_form` decides how multiple products are laid out in `X`: stacked as rows (`"long"`) or side by side as columns (`"wide"`). Strategies are always `"long"`, while models and custom features are `"wide"` by default. Set it when you add the component:

```python
feature = strategy.add_feature(YourFeature(), df_form="long")
```

```{important}
In `"wide"` form there is no `close` column, it is e.g. `BYBIT_BTC_USDT_PERPETUAL:1_MINUTE:close` instead. If your model or feature reads `X["close"]`, as `YourFeature` above does, use `df_form="long"`.

In `"long"` form, the products are stacked in the same column. With more than one product, compute rolling values per product, e.g. with `.over("product")` in Polars.
```

See [`df_form`](dataframes.md#df-form) for examples of both forms.

---

## Inherit from Your Own Component

You can build a new component on top of one you already wrote. Say you have a `SmaStrategy`, and you write a `SmaRsiStrategy` on top of it with one more parameter, `rsi_period`:

```python
class SmaStrategy(pf.Strategy):
    def __init__(self, fast: int = 10, slow: int = 30, **kwargs):  # **kwargs is needed, see below
        self.fast = fast
        self.slow = slow

    def trade(self, X: pl.DataFrame):
        pass


class SmaRsiStrategy(SmaStrategy):
    def __init__(self, fast: int = 10, slow: int = 30, rsi_period: int = 14):
        self.rsi_period = rsi_period  # self.fast and self.slow are already set by SmaStrategy


strategy = SmaRsiStrategy(fast=5, slow=20, rsi_period=7)
```

`pfund` calls `SmaStrategy.__init__()` for you, with everything you passed to `SmaRsiStrategy`, including `rsi_period`. Without `**kwargs`, `SmaStrategy` doesn't know what `rsi_period` is, and you get this error:

```text
TypeError: SmaStrategy.__init__() got an unexpected keyword argument 'rsi_period'
```
