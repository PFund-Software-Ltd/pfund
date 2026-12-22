[polars]: https://pola.rs/
[numba]: https://numba.pydata.org/

# Vectorized vs Event-Driven Backtesting

Backtesting means running a trading strategy on historical data to see how it would have performed before risking real money.

`pfund` is designed around two backtesting modes — **vectorized** and **event-driven** — because they serve two different stages of building a strategy: **fast prototyping first, realistic validation second**.

---

## Vectorized Backtesting (Strategy Prototyping)

In vectorized backtesting, your strategy receives the **entire historical dataset at once as a single [polars] DataFrame** (e.g. every row of OHLCV bars — open, high, low, close, volume — along with any features and model signals) and computes trading signals across all rows in one shot using column operations (e.g. moving averages, rolling windows, boolean conditions).

Think of it like **analyzing a spreadsheet from top to bottom** all at once:

- **Fast**: Operations run in bulk over arrays (in `pfund`, powered by [polars] and JIT-compiled with [numba]), so you can test an idea or sweep parameters in milliseconds.
- **Simplified execution**: It assumes clean, simplified order fills (such as filling at a bar's `close` price) rather than simulating a full order lifecycle and account state at every step.


In `pfund`, set `mode="vectorized"` (default) on `pf.BacktestEngine` and put your logic in `strategy.backtest(X)`:

```python
import polars as pl
import pfund as pf


class YourStrategy(pf.Strategy):
    def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
        # `X` is the full historical DataFrame (market data, features, and model signals)
        ...


engine = pf.BacktestEngine(
    mode="vectorized",
    data_range=("2025-01-01", "2025-01-07"),
)
strategy = engine.add_strategy(YourStrategy(), resolution="1m")
strategy.add_data("BYBIT", "BTC_USDT_PERP")
engine.run()  # prepares strategy.X

backtested_df = strategy.backtest(strategy.X)
```

```{warning} Watch out for look-ahead bias
:class: dropdown
Because the whole dataset is in front of you, it is possible to accidentally peek into the future — for example, calling `.shift(-1)` or normalizing using a column's full-dataset mean instead of a rolling window.
```

```{seealso}
For the exact bar-by-bar execution, fill rules, and stop-order priority used by `pfund`'s [numba] kernel, see [Strategy Prototyping](prototyping.md).
```

---

## Event-Driven Backtesting

In event-driven backtesting, historical data is **replayed one event at a time** — in `pfund`, **bar by bar** — in chronological order. At each moment, your strategy only sees what has happened so far, decides whether to place or cancel orders, and reacts to simulated fills and updated positions via [lifecycle hooks](../lifecycle_hooks.md).

Think of it like rewatching a recorded game second by second without knowing what happens next:

- **Realistic**: Models order placement, fills, balances, positions, and multi-component interactions much more closely to real trading.
- **No look-ahead bias by design**: Future data hasn't arrived yet, so your strategy can't accidentally use it.
- **Same strategy logic as live trading**: You write your trading logic once in `strategy.trade(X)` and reuse it across backtesting, sandbox, paper, and live trading.
- **Slower**: Processing events one by one is inherently slower (especially in Python) than bulk array operations, so it isn't meant for brute-forcing thousands of parameter combinations.

In `pfund`, you switch to `mode="event_driven"` on `pf.BacktestEngine` and implement `strategy.trade(X)`:

```python
import polars as pl
import pfund as pf


class YourStrategy(pf.Strategy):
    def trade(self, X: pl.DataFrame):
        # called on each bar; `X` contains only the data seen so far
        ...


engine = pf.BacktestEngine(
    mode="event_driven",
    data_range=("2025-01-01", "2025-01-07"),
)
strategy = engine.add_strategy(YourStrategy(), resolution="1m")
strategy.add_account(pf.SimulatedAccount("BYBIT"))
strategy.add_data("BYBIT", "BTC_USDT_PERP")
engine.run()  # replays bars one by one and calls strategy.trade(X)
```

(why-bar-only)=
### Why Bar-Only in `pfund`?

`pfund`'s event-driven backtesting **only replays bar data** — not ticks or quotes. While the architecture can be extended to support both, this is an intentional design decision for two reasons:

1. **Performance**: Looping over tick and quote data in Python is too slow.
2. **Realism**: Backtesting on ticks or quotes often creates a false sense of accuracy. Imagine reacting to ticks arriving every millisecond — in real retail trading, you have to compute a signal, make a trading decision, create and send an order over the public internet, pass through the broker or exchange (including risk checks and, for brokers, smart order routing to the exchange), enter the order book, compete for queue position (or take whatever liquidity is left), and get filled. Doing all of that in under a millisecond isn't realistic for retail setups.

This does **NOT** mean you can't receive tick or quote data in live trading (e.g. for faster entries and exits) — see [Primary Resolution & Extra Resolutions](components.md#primary-resolution-extra-resolutions).

---

## Vectorized vs. Event-Driven

| | Vectorized | Event-Driven |
| --- | --- | --- |
| **How data is processed** | Entire historical table at once (e.g. all OHLCV rows) | One event at a time, in chronological order |
| **Speed** | Very fast ([polars] + [numba]) | Much Slower |
| **Realism** | Simplified fill & execution assumptions | Realistic orders, fills, and account state |
| **State awareness** | Stateless (signals computed up front, independent of previous orders/fills and positions/balances) | Stateful (decisions can react to positions, open orders, fills, and balances) |
| **Look-ahead bias** | Possible if you aren't careful | Prevented by design |
| **Strategy method** | `strategy.backtest(X)` | `strategy.trade(X)` (same as live trading) |
| **Best for** | Prototyping ideas & parameter sweeps | Validating a strategy before paper/live trading |

```{tip} Recommended workflow
1. **Prototype in vectorized mode** (`backtest()`) to iterate quickly and throw away bad ideas fast.
2. **Validate in event-driven mode** (`trade()`) to confirm the results hold up with more realistic execution and zero risk of look-ahead bias.
3. **Go live** by switching from `BacktestEngine` to `TradeEngine` using the same `trade()` code.
```
