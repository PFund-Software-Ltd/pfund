# Types of DataFrames

In `pfund`, every strategy, model, and feature works on Polars DataFrames. Instead of mixing raw market data, input features, and output signals into one big table every time, `pfund` lets you access **five DataFrames** — either directly as properties (such as `strategy.data_df`, `strategy.features_df`, `strategy.full_df`) or via `get_df()` (such as `strategy.get_df(kind="signals")`).

## The Five DataFrames

Click through the tabs below to see which columns each DataFrame contains:

```{iframe} /dataframe-types.html
:width: 100%
```

- **`data_df`** — Raw input data added via `add_data()` (e.g. OHLCV market data, news), merged across categories.
- **`features_df`** — The input features fed into your strategy, model, or feature (such as signals from child features or models, and any input data used as features).
- **`signals_df`** — Key columns and the output signal columns produced by your strategy, model, or feature.
- **`trading_df`** — The working DataFrame combining inputs and outputs, and what `save_df()` persists.
- **`full_df`** — Raw data, features, and signals all joined together without duplicate columns.

```text
features_df + signals_df = trading_df
data_df     + trading_df = full_df
```

```{note} Aliases
- `X` is an alias for `features_df` (e.g. `strategy.X` is `strategy.features_df`)
- `df` is an alias for `trading_df` (e.g. `strategy.df` is `strategy.trading_df`)
- `complete_df` is an alias for `full_df` (e.g. `strategy.complete_df` is `strategy.full_df`)
```

---

## `df_form`

`df_form` controls how multiple products and resolutions are shaped in a DataFrame. Here is the **exact same data** (2 timestamps × 2 products) in both forms:

### `"long"`

Row key is `(date, product, resolution)` — products stack vertically as rows.

| date | product | resolution | close |
| --- | --- | --- | --- |
| `10:00` | `BYBIT_BTC_USDT_PERPETUAL` | `1_MINUTE` | `100` |
| `10:00` | `BYBIT_ETH_USDT_PERPETUAL` | `1_MINUTE` | `20` |
| `10:01` | `BYBIT_BTC_USDT_PERPETUAL` | `1_MINUTE` | `102` |
| `10:01` | `BYBIT_ETH_USDT_PERPETUAL` | `1_MINUTE` | `21` |

### `"wide"`

Row key is `date` — `product` and `resolution` are folded into flat column names (`{product}:{resolution}:{field}`).

| date | `BYBIT_BTC_USDT_PERPETUAL:1_MINUTE:close` | `BYBIT_ETH_USDT_PERPETUAL:1_MINUTE:close` |
| --- | --- | --- |
| `10:00` | `100` | `20` |
| `10:01` | `102` | `21` |

### Defaults by Type

| Type | Default `df_form` | Notes |
| --- | --- | --- |
| `Strategy` | `"long"` | Always `"long"` |
| `Indicator` (TA-Lib) | `"long"` | Always `"long"` |
| `Model` & custom `Feature` | `"wide"` | Configurable via `df_form="wide"` or `"long"` |
