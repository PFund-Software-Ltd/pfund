# Quickstart

> Want to try first? Run `pfund` in your browser — no install needed — at **[pfund.pfund.ai](https://pfund.pfund.ai/)**.


## 1. Vectorized Backtesting (Strategy Prototyping)

```python
import polars as pl
import pfund as pf


class YourStrategy(pf.Strategy):
    # `X` is a convention in machine learning for input features (market data, features, and model signals)
    def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
        sma_fast = X["close"].rolling_mean(10)
        sma_slow = X["close"].rolling_mean(30)
        buy_cond = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
        sell_cond = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
        return (
            # wrapping `X` in pf.BacktestDataFrame is optional — purely for type checking and IDE autocomplete
            pf.BacktestDataFrame(X)
            .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
            .open_position(
                order_quantity=1,
                fill_price="close",
            )
            .close_position(
                take_profit=0.05,  # close at +5% from entry price
                stop_loss=0.02,  # close at -2% from entry price
            )
            .backtest()
        )

    # (NOT SUPPORTED YET) used for event-driven backtesting and live trading
    def trade(self, X: pl.DataFrame):
        pass


trading_venue, product, resolution = "BYBIT", "BTC_USDT_PERP", "1m"
engine = pf.BacktestEngine(
    mode="vectorized",
    data_range=("2025-01-01", "2025-01-07"),
)
strategy = engine.add_strategy(YourStrategy(), resolution=resolution)
# ignored in vectorized backtesting — only for consistency with event-driven backtesting
strategy.add_account(pf.SimulatedAccount(trading_venue))
strategy.add_data(trading_venue, product)
engine.run()

# after engine.run(), market data, features, and model signals are prepared and aligned in strategy.X
backtested_df = strategy.backtest(strategy.X)
# save backtest results to DuckLake (local data lake) for further analysis
strategy.update_df(backtested_df)
strategy.save_df()
```

```{tip}
Coming from [vectorbt](https://github.com/polakowo/vectorbt)? `pfund`'s vectorized backtesting is tested for parity against `vectorbt` (see our [parity test suite](https://github.com/PFund-Software-Ltd/pfund/blob/main/tests/parity/test_strategy_backtest_vs_vectorbt.py)) — check out [Migrating from vectorbt](migration_guides/migrating_from_vectorbt.md).
```

### Backtest Analysis

> **Backtest once. Analyze it with templates from other traders.** Each template can analyze your backtest in a different way, and the official one is just the default analysis.

Templates are [marimo](https://marimo.io/) notebooks. Start with the official one, or [share your own](CONTRIBUTING.md):

```python
# the official template takes your strategy directly
pf.analyze(pf.Template("pfund_official/backtest_analysis", strategy))

# templates from other traders take parameters
params = pf.hub.get_backtest_params(strategy)
pf.analyze(pf.Template("path/to/their_template.py", params))
```

**[👉 Click here or on the image to open the official template with sample data](https://pfund.pfund.ai/backtest-analysis.html)**

[![pfund's default backtest template, showing sample data](https://pfund.pfund.ai/backtest-analysis.png)](https://pfund.pfund.ai/backtest-analysis.html)

---

## 2. Live Trading (Work In Progress)

Just switch from `BacktestEngine` to `TradeEngine` and attach a live account:

```python
import pfund as pf

# or env="SANDBOX" for sandbox trading, env="PAPER" for paper trading
engine = pf.TradeEngine(env="LIVE")
# pass num_cpus=... (e.g. num_cpus=1) to run the strategy as a Ray actor in parallel
strategy = engine.add_strategy(YourStrategy(), resolution=resolution)
# reads API key/secret from .env.live (or pass key=..., secret=...)
strategy.add_account(pf.Bybit.Account())
strategy.add_data(trading_venue, product)
engine.run()
```

---

## 3. Model Backtesting

```python
import torch.nn as nn
import pfund as pf


class YourModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LazyLinear(64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


engine = pf.BacktestEngine(
    mode="vectorized",
    data_range=("2025-01-01", "2025-01-07"),
    dataset_splits=721,  # 70% train, 20% val, 10% test
)
# accepts raw pytorch / sklearn models directly, or a custom pf.Model subclass
model = engine.add_model(YourModel(), resolution="1m")
model.add_data(trading_venue, product)
engine.run()

with engine.use_split("train"):
    # pfund prepares the training split as model.X (polars DataFrame) — pass it into your own training loop
    ...
    model.save()  # saves trained weights

with engine.use_split("test"):
    pred = model.predict(model.X)
    model.update_df(pred)
    model.save_df()
```

---

## 4. Building LEGO-Style Components

```python
import talib
import pfund as pf

# mix and match components across different data and resolutions:
# strategy (1m)
# ├── indicator (1m)          <- TA-Lib indicator as a feature
# └── model (5m)              <- runs as a parallel ray actor (num_cpus=1)
#     ├── feature (5m)
#     └── sub_model (1h)      <- models can nest other models freely
trading_venue = "BYBIT"
btc, eth = "BTC_USDT_PERP", "ETH_USDT_PERP"

# NOTE: live trading is NOT supported yet.
engine = pf.TradeEngine(env="LIVE")
strategy = engine.add_strategy(YourStrategy(), resolution="1m")
strategy.add_account(pf.Bybit.Account())
strategy.add_data(trading_venue, btc)

indicator = strategy.add_feature(
    pf.Indicator(talib.SMA, timeperiod=20), resolution="1m"
)
indicator.add_data(trading_venue, btc)

model = strategy.add_model(YourModel(), resolution="5m", num_cpus=1)
model.add_data(trading_venue, eth)  # can use different data than strategy's

feature = model.add_feature(YourFeature(), resolution="5m")
feature.add_data(trading_venue, eth)

sub_model = model.add_model(AnotherModel(), resolution="1h")
sub_model.add_data(trading_venue, eth)

engine.run()
```

---

```{tip} Learn More
- To learn `pfund` step by step, see the [Tutorials](https://pfund.pfund.ai/tutorial).
- For more examples, see the [Examples](https://pfund.pfund.ai/example).
- For how to write a `product` and `resolution`, see [Product](concepts/product.md) and [Resolution](concepts/resolution.md).
```
