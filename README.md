# `pfund`: The Algo-Trading Framework for Polars

[![Discord](https://img.shields.io/badge/Discord-%235865F2.svg?logo=discord&logoColor=white)](https://discord.gg/vqpS94tpdp)
[![X](https://img.shields.io/twitter/follow/pfund_ai?style=social)](https://x.com/intent/follow?screen_name=pfund_ai)
[![Downloads](https://static.pepy.tech/badge/pfund/month)](https://pepy.tech/project/pfund)
[![PyPI](https://img.shields.io/pypi/v/pfund.svg)](https://pypi.org/project/pfund)
![PyPI - Support Python Versions](https://img.shields.io/pypi/pyversions/pfund)
[![afterpython](https://afterpython.org/shield.svg)](https://afterpython.org)
[![View Code Wiki](https://assets.codewiki.google/readme-badge/static.svg)](https://codewiki.google/github.com/pfund-software-ltd/pfund?utm_source=badge&utm_medium=github&utm_campaign=github.com/pfund-software-ltd/pfund)

**[Website](https://pfund.pfund.ai/)** · **[Documentation](https://pfund.pfund.ai/doc/)**
<!--[![Discussions](https://img.shields.io/badge/Discussions-Let's%20Chat-green)](https://github.com/PFund-Software-Ltd/pfund/discussions)-->
<!--[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/PFund-Software-Ltd/pfund)-->
<!-- ![GitHub stars](https://img.shields.io/github/stars/PFund-Software-Ltd/pfund?style=social&cacheSeconds=300) -->
<!-- ![PyPI downloads](https://img.shields.io/pypi/dm/pfund?label=downloads&cacheSeconds=86400) -->
<!-- [![marimo](https://marimo.io/shield.svg)](https://marimo.io) -->

<!-- TODO: add back once the alphafund repo is public -->
<!-- [alphafund]: https://github.com/PFund-Software-Ltd/alphafund -->
[pfeed]: https://github.com/PFund-Software-Ltd/pfeed
[pytrade]: https://pytrade.org
[Hyperliquid]: https://hyperliquid.xyz/
[Interactive Brokers]: https://www.interactivebrokers.com/
[polars]: https://pola.rs/
[pytorch]: https://pytorch.org/
[sklearn]: https://scikit-learn.org/
[duckdb]: https://duckdb.org/
[marimo]: https://marimo.io/
[numba]: https://numba.pydata.org/
[ray]: https://www.ray.io/
[vectorbt]: https://github.com/polakowo/vectorbt
[uv]: https://docs.astral.sh/uv/

> **⚠️ Important Notice:** `pfund` is **NOT** a cryptocurrency project, has never issued any coin or token, and has no plans to do so. It is not affiliated with PFund (`pfund.tech`), Pump.Fund (`PFUND`), or any similarly named token, meme coin, launchpad, or blockchain project.

---
## Problem
Machine learning (**AI**) and data engineering (**Big Data**) fields are advancing every year, but everyday traders are **not able to enjoy the benefits** of these improvements, leading to a **widening gap** between retail traders and professional traders.

## Solution
`pfund` bridges the gap between algo-trading, machine learning, and data engineering ― bringing modern tools like [polars], [pytorch], and [duckdb] directly into your trading workflow so you can focus on strategy research while the framework handles the rest.

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/PFund-Software-Ltd/pfund/main/afterpython/static/pfund-architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/PFund-Software-Ltd/pfund/main/afterpython/static/pfund-architecture-light.svg" />
  <img alt="pfund — The Algo-Trading Framework for Polars" src="https://raw.githubusercontent.com/PFund-Software-Ltd/pfund/main/afterpython/static/pfund-architecture-dark.svg" width="100%" />
</picture>

`pfund` (/piː fʌnd/) is a **dataframe-centric** algo-trading framework built around [polars] with **a DAG-based component architecture ― features, models, and strategies**. It covers the full trading lifecycle, from strategy prototyping and backtesting, through sandbox, paper, and live trading, to monitoring, tracking, and tracing.

> [!NOTE]
> **Current Status & Roadmap**
> - `pfund` currently supports **vectorized backtesting** (event-driven backtesting and live trading are in progress).
> - In the near term, **live trading** will focus on **[Hyperliquid]** and **[Interactive Brokers]**.
> - For **research, backtesting, and sandbox trading**, you can use any [data source supported by `pfeed`](https://pfeed.pfund.ai/doc/supported/)

## Core Features
- [x] ⚡ **_FAST_ Vectorized Backtesting at [vectorbt] Speed** ― [numba]-accelerated
- [x] **Dataframe-Centric Workflow** ― Work directly with [polars] DataFrames to build components
- [x] **Deep Learning Native** ― First-class support for [pytorch] and [sklearn]
- [x] **Escape the GIL** ― Turn any component into a parallel [ray] actor by adding a single `num_cpus` parameter
- [x] **LEGO-Style Components** ― Mix and match features, models, and strategies freely
- [x] **End-to-End Trading Lifecycle** ― Go from prototyping and backtesting to sandbox, paper, and live trading with the same components

---

<details open>
<summary>Table of Contents</summary>

- [Installation](#installation)
- [Secure Installation with `uv` \[Recommended\]](#secure-installation-with-uv-recommended)
- [Quick Start](#quick-start)
  - [Vectorized Backtesting (Strategy Prototyping)](#vectorized-backtesting-strategy-prototyping)
  - [Backtest Analysis](#backtest-analysis)
  - [🚧 Live Trading (Work In Progress)](#-live-trading-work-in-progress)
  - [Model Backtesting](#model-backtesting)
  - [Building LEGO-Style Components](#building-lego-style-components)
- [Related Projects](#related-projects)
- [Disclaimer](#disclaimer)

</details>


## Installation

> For more installation options, please refer to the [documentation](https://pfund.pfund.ai/doc/installation/).

```bash
# install pfund with ray (recommended) and optional extras (sklearn, torch)
pip install "pfund[bybit,ray,sklearn,torch,ta-lib]"
```

## Secure Installation with `uv` [Recommended]
> [!IMPORTANT]
> **Supply-Chain Security:** Incidents like the **Trivy–LiteLLM supply-chain attack** show how a compromised PyPI release can harvest API keys and secrets. As a trading framework, `pfund` (and its dependencies) could easily become a high-value target. We recommend installing with [uv] (`>= 0.9.17`) using a dependency cooldown (`--exclude-newer`) to buy time for the community to spot and yank malicious releases (use `--exclude-newer-package` if you need to opt specific packages out):
> ```bash
> uv add pfund --exclude-newer "14 days"
> ```


## Quick Start
### Vectorized Backtesting (Strategy Prototyping)
```python
import polars as pl
import pfund as pf


class YourStrategy(pf.Strategy):
    # NOTE: `X` is a convention in machine learning for input features (market data, features, and model signals)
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

> [!TIP]
> Coming from [vectorbt]? `pfund`'s vectorized backtesting is tested for parity against `vectorbt` (see our [parity test suite](https://github.com/PFund-Software-Ltd/pfund/blob/main/tests/parity/test_strategy_backtest_vs_vectorbt.py)).<!-- TODO: add back once the guide is written: Check out the [migration guide](https://pfund.pfund.ai/doc/migrating-from-vectorbt/). -->

### Backtest Analysis
> **Backtest once. Analyze it with templates from other traders.** Each template can analyze your backtest in a different way, and the official one is just the default analysis.

Templates are [marimo] notebooks. Start with the official one, or [share your own](https://pfund.pfund.ai/doc/contributing/):

```python
# the official template takes your strategy directly
pf.analyze(pf.Template("pfund_official/backtest_analysis", strategy))

# templates from other traders take parameters
params = pf.hub.get_backtest_params(strategy)
pf.analyze(pf.Template("path/to/their_template.py", params))
```

**[👉 Click here or on the image to open the official template with sample data](https://pfund.pfund.ai/backtest-analysis.html)**

[![pfund's default backtest template, showing sample data](https://pfund.pfund.ai/backtest-analysis.png)](https://pfund.pfund.ai/backtest-analysis.html)


### 🚧 Live Trading (Work In Progress)
> Just change a few lines of code, from '**BacktestEngine**' to '**TradeEngine**'. BOOM! you can now start live trading.
```python
import pfund as pf

# or env=SANDBOX for sandbox trading, env=PAPER for paper trading
engine = pf.TradeEngine(env="LIVE")
# pass num_cpus=... (e.g. num_cpus=1) to run the strategy as a Ray actor in PARALLEL!
strategy = engine.add_strategy(YourStrategy(), resolution=resolution)
# reads API key/secret from .env.live (or pass key=..., secret=...)
strategy.add_account(pf.Bybit.Account())
strategy.add_data(trading_venue, product)
engine.run()
```


### Model Backtesting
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
    # pfund prepares the training split for you as model.X (polars DataFrame) — pass it into your own training loop
    ...
    model.save()  # saves trained weights

with engine.use_split("test"):
    pred = model.predict(model.X)
    model.update_df(pred)
    model.save_df()
```


### Building LEGO-Style Components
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
<!--
## Supported Trading Venues
| Trading Venue             | Vectorized Backtesting | Event-Driven Backtesting | Paper Trading | Live Trading |
| ------------------------- | ---------------------- | ------------------------ | ------------- | ------------ |
| Bybit                     | 🟢                     | 🟡                       | 🟡            | 🟡           |
| *Interactive Brokers (IB) | 🟡                     | 🟡                       | 🟡            | 🟡           |
| Binance                   | 🔴                     | 🔴                       | 🔴            | 🔴           |
| OKX                       | 🔴                     | 🔴                       | 🔴            | 🔴           |
| *Alpaca                   | 🔴                     | 🔴                       | 🔴            | 🔴           |
| *[Futu]                   | 🔴                     | 🔴                       | 🔴            | 🔴           |
| dYdX                      | 🔴                     | 🔴                       | 🔴            | 🔴           |

🟢 = finished \
🟡 = in progress \
🔴 = todo \
\* = use a **_separate data source_** (e.g. [FirstRate Data]) for backtesting
-->

## Related Projects
- alphafund - AI-Powered Personal Hedge Fund. Be Your Own Fund Manager
- [pfeed] — Data engine for algo-trading, helping traders in getting real-time and historical data, and storing them in a local data lake for quantitative research.
- [pytrade] - An Educational Hub for Trading with Python. Where Python Trading Begins


## Disclaimer
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

This algo-trading framework is intended for educational and research purposes only. It should not be used for real trading without understanding the risks involved. Trading in financial markets involves significant risk, and there is always the potential for loss. Your trading results may vary. No representation is being made that any account will or is likely to achieve profits or losses similar to those discussed on this platform.

The developers of this framework are not responsible for any financial losses incurred from using this software. Users should conduct their due diligence and consult with a professional financial advisor before engaging in real trading activities.
