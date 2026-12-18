# `pfund`: The Algo-Trading Framework for Polars


[![Discord](https://img.shields.io/badge/Discord-%235865F2.svg?logo=discord&logoColor=white)](https://discord.gg/vqpS94tpdp)
[![X](https://img.shields.io/twitter/follow/pfund_ai?style=social)](https://x.com/intent/follow?screen_name=pfund_ai)
[![Downloads](https://static.pepy.tech/badge/pfund/month)](https://pepy.tech/project/pfund)
[![PyPI](https://img.shields.io/pypi/v/pfund.svg?cacheSeconds=300)](https://pypi.org/project/pfund)
![PyPI - Support Python Versions](https://img.shields.io/pypi/pyversions/pfund?cacheSeconds=300)
[![afterpython](https://afterpython.org/shield.svg)](https://afterpython.org)
[![View Code Wiki](https://assets.codewiki.google/readme-badge/static.svg)](https://codewiki.google/github.com/pfund-software-ltd/pfund?utm_source=badge&utm_medium=github&utm_campaign=github.com/pfund-software-ltd/pfund)
<!--[![Discussions](https://img.shields.io/badge/Discussions-Let's%20Chat-green)](https://github.com/PFund-Software-Ltd/pfund/discussions)-->
<!--[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/PFund-Software-Ltd/pfund)-->
<!-- ![GitHub stars](https://img.shields.io/github/stars/PFund-Software-Ltd/pfund?style=social&cacheSeconds=300) -->
<!-- ![PyPI downloads](https://img.shields.io/pypi/dm/pfund?label=downloads&cacheSeconds=86400) -->
<!-- [![marimo](https://marimo.io/shield.svg)](https://marimo.io) -->

[alphafund]: https://github.com/PFund-Software-Ltd/alphafund
[pfeed]: https://github.com/PFund-Software-Ltd/pfeed
[pytrade.org]: https://pytrade.org
[Hyperliquid]: https://hyperliquid.xyz/
[polars]: https://pola.rs/
[PyTorch]: https://pytorch.org/
[DuckDB]: https://duckdb.org/
[uv]: https://docs.astral.sh/uv/

> **⚠️ Important Notice:** `pfund` is **NOT** a cryptocurrency project, has never issued any coin or token, and has no plans to do so. It is not affiliated with PFund (`pfund.tech`), Pump.Fund (`PFUND`), or any similarly named token, meme coin, launchpad, or blockchain project.

---
## Problem
Machine learning (**AI**) and data engineering (**Big Data**) fields are advancing every year, but everyday traders are **not able to enjoy the benefits** of these improvements, leading to a **widening gap** between retail traders and professional traders.

## Solution
`pfund` bridges the gap between algo-trading, machine learning, and data engineering ― bringing modern tools like [Polars], [PyTorch], and [DuckDB] directly into your trading workflow so you can focus on strategy research while the framework handles the rest.

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pfund-architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/pfund-architecture-light.svg" />
  <img alt="pfund — The Algo-Trading Framework for Polars" src=".github/assets/pfund-architecture-dark.svg" width="100%" />
</picture>

`pfund` (/piː fʌnd/) is a **dataframe-centric** algo-trading framework built around [Polars] with **a DAG-based component architecture ― features, models, and strategies**. It covers the full trading lifecycle, from strategy prototyping and backtesting, through simulated, paper, and live trading, to monitoring, tracking, and tracing.

> [!NOTE]
> **Current Status & Roadmap**
> - `pfund` currently supports **vectorized backtesting** (event-driven backtesting and live trading are in progress).
> - In the near term, **live trading** will focus exclusively on **[Hyperliquid]**.
> - For **research, backtesting, and simulated trading**, you can use any [data source supported by `pfeed`](https://pfeed.pfund.ai/doc/supported/)

## Core Features
- [x] Supports vectorized and event-driven backtesting with different resolutions of data, e.g. tick data, second data and minute data etc.
- [x] Dataframe-centric trading workflow
- [x] Supports machine learning models, features, technical analysis indicators
- [x] Trains machine learning models using your favorite frameworks, i.e. PFund is **ML-framework agnostic**
- [x] Offers **LEGO-style** strategy and model building, allowing strategies to add other strategies, models to add other models
- [x] Streamlines the algo-trading flow, from vectorized backtesting for strategy prototyping and event-driven backtesting for strategy development, to live trading for strategy deployment
- [x] Enables parallel data processing, e.g. Interactive Brokers and Binance each have their own process for receiving data feeds
- [x] Switches from backtesting to live trading by just changing **ONE line of code!!**

> As PFund is for trading only, for all the data workloads, there is a separate library to handle that:\
[pfeed] - Data pipeline for algo-trading, helping traders in getting real-time and historical data, and storing them in a local data lake for quantitative research.

---

<details open>
<summary>Table of Contents</summary>

- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Backtesting](#backtesting)
  - [Live Trading](#live-trading)
  - [Parameter Training / Hyperparameter Tuning](#parameter-training--hyperparameter-tuning)
  - [Building LEGO-Style Strategy and Model](#building-lego-style-strategy-and-model)
- [PFund Hub](#pfund-hub)
- [Supported Trading Venues](#supported-trading-venues)
- [Related Projects](#related-projects)
- [Disclaimer](#disclaimer)

</details>


## Installation

### Using [uv] (Recommended)
```bash
uv add pfund

# pick your data sources, e.g. yfinance for Yahoo Finance
uv add pfeed[yfinance]

# [optional] install pfund-plot for plotting, pick your notebook, e.g. marimo notebook and/or jupyter notebook
uv add pfund-plot[marimo,jupyter]

# [optional] install mtflow for handling trading ops, e.g. adding monitors, running dashboards, etc.
uv add mtflow

# update to the latest version:
uv update pfund
```

### Using Pip
```bash
# same as above, you can choose to install "pfund[all]", "pfund[data,ml,fe]", "pfund[data,ml]", "pfund[data]" or "pfund"
pip install "pfund[all]"

# install the latest version:
pip install -U pfund
```

### Checking your installation
```bash
$ pfund --version
```


## Quick Start
### Backtesting
```python
import pfund as pf


# NOTE: for more exciting strategies, please visit pfund.ai
class YourStrategy(pf.Strategy):
    # triggered by bar/kline data (e.g. 1-minute data)
    def on_bar(self):
        # write your trading logic here
        pass


engine = pf.BacktestEngine(mode="fast")
strategy = engine.add_strategy(YourStrategy(), name="your_strategy")
strategy.add_data(
    "IB",
    "AAPL",
    "USD",
    "STK",
    resolutions=["1d"],
    backtest={
        # NOTE: since IB does not provide any historical data for backtesting purpose, use data from 'YAHOO_FINANCE'
        "data_source": "YAHOO_FINANCE",
        "start_date": "2024-01-01",
        "end_date": "2024-02-01",
    },
)
engine.run()
```


### Live Trading
> Just change one line of code, from '**BacktestEngine**' to '**TradeEngine**'. BOOM! you can now start live trading.
```python
import pfund as pf

engine = pf.TradeEngine(env="LIVE")
strategy = engine.add_strategy(YourStrategy(), name="your_strategy")
strategy.add_data(
    "IB",
    "AAPL",
    "USD",
    "STK",
    resolutions=["1d"],
    # for convenience, you can keep the kwarg `backtest`, `TradeEngine` will ignore it
    backtest={
        # NOTE: since IB does not provide any historical data for backtesting purpose, use data from 'YAHOO_FINANCE'
        "data_source": "YAHOO_FINANCE",
        "start_date": "2024-01-01",
        "end_date": "2024-02-01",
    },
)
engine.run()
```

### Parameter Training / Hyperparameter Tuning
> The correct term should be "Hyperparameter Tuning", but since not all traders are familiar with machine learning, the framework uses a more well-known term "training".

```python
import pfund as pf

engine = pf.TrainEngine()
strategy = engine.add_strategy(...)
strategy.add_data(...)
strategy.add_indicator(...)
engine.run()
```

### Building LEGO-Style Strategy and Model
```python
import pfund as pf

engine = pf.TradeEngine(env="LIVE")
strategy = engine.add_strategy(...)
strategy.add_data(...)
model = strategy.add_model(...)

model.add_data(...)  # using different data than strategy's
sub_model = model.add_model(...)  # YES, model can add another model to its use
# You can keep going:
# sub_sub_model = sub_model.add_model(...)

engine.run()
```


## PFund Hub
Imagine a space where algo-traders can share their trading strategies and machine learning models with one another.
Strategy and model development could be so much faster since you can build on top of an existing working model.


---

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


## Related Projects
- [PFeed] — Data engine for algo-trading, helping traders in getting real-time and historical data, and storing them in a local data lake for quantitative research.
- [PyTrade.org] - A curated list of Python libraries and resources for algorithmic trading.


## Disclaimer
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

This algo-trading framework is intended for educational and research purposes only. It should not be used for real trading without understanding the risks involved. Trading in financial markets involves significant risk, and there is always the potential for loss. Your trading results may vary. No representation is being made that any account will or is likely to achieve profits or losses similar to those discussed on this platform.

The developers of this framework are not responsible for any financial losses incurred from using this software. Users should conduct their due diligence and consult with a professional financial advisor before engaging in real trading activities.
