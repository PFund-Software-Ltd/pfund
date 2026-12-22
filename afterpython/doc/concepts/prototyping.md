# Strategy Prototyping

In `pfund`, **vectorized backtesting** is also referred to as **strategy prototyping** to set the right expectation for its role in your workflow. Because vectorized backtesting trades execution realism for speed (simplified fill rules, stateless signals, and no simulated venue or account), it isn't meant to be the final validation before live trading — it's built for **iterating on ideas fast, sweeping parameters, and discarding weak strategies quickly** before you move on to event-driven backtesting (see [Vectorized vs Event-Driven Backtesting](backtesting.md)).

```{important} Prerequisite: Signal
Vectorized backtesting revolves around **signals** — every entry, flip, and exit is driven by a signal column. Before diving into the execution rules below, make sure you're familiar with what a signal is in [Signal](components.md#signal).
```

```{tip} No slippage or commission fees by design
:class: dropdown
Vectorized backtesting intentionally omits slippage and commission fees — trading costs are separated into the analysis stage so you can evaluate the same trades under different fee and slippage assumptions without re-running the backtest. See [Analysis & Performance Metrics](../building_components/strategy.md#analysis-performance-metrics).
```

---

## How it Works

### Quick Demo
```{iframe} /vectorized-backtest-flow.html
:width: 100%
```
> A simplified demo to grasp the core flow — full execution rules are covered below.

### Stages

In `pfund`, vectorized backtesting splits the work into three stages:

1. **Signal generation (vectorized)**: Signals are computed across the entire DataFrame at once — either from boolean conditions in `create_signal()` or by passing your own signal series via `create_signal(signal=...)`.
2. **Execution rules**: You configure how orders and exits behave via `open_position()` (order price, quantity, fill price) and `close_position()` (stop loss, take profit, trailing stop, time window).
3. **Trade simulation (Numba-compiled bar loop)**: Calling `.backtest()` runs a JIT-compiled bar-by-bar loop over the OHLCV and signal arrays using those rules, simulating fills, positions, and stop orders.

```python
(
    # 1. Signal generation (vectorized)
    df.create_signal(
        buy_condition=X["close"] > X["sma_fast"],
        sell_condition=X["close"] < X["sma_fast"],
    )
    # 2. Execution rules
    .open_position(order_quantity=1, fill_price="close")
    .close_position(stop_loss=0.02, take_profit=0.05)
    # 3. Trade simulation (Numba-compiled bar loop)
    .backtest()
)
```

---

## Core Execution Flow

Think of the execution flow like reading a spreadsheet: it steps through your DataFrame **left to right across each row, and top to bottom row by row**, one bar at a time — this is what we mean by **chronological order**.

Everything below stays purely inside the DataFrame — there is no simulated venue or real order objects. **Terms like "placing an order" or "filling a trade" are conceptual**: they simply mean writing values into columns (such as `order_price`, `trade_price`, and `position`) as each row is processed. Within each row, the bar splits into two phases — **Bar `i` Opens** and **Bar `i` Closes** — looping into the next row:

```{mermaid}
flowchart TD
    classDef left text-align:left;

    subgraph open["Bar i Opens"]
        S1["<b>1. Fill Pending Orders from Bar i - 1</b><br/><i>(in fill priority order)</i><br/>• Check stop orders and time-window close<br/>• Check market and limit orders<br/>• Fill at most 1 trade at full size<br/>• Cancel all remaining pending orders"]
    end
    subgraph close["Bar i Closes"]
        S2["<b>2. Update Position</b><br/>• Record position and avg_price after any fill<br/>• Update holding period and trailing high/low"]
        S3["<b>3. Place Orders</b><br/>• Skip if signal[i] is NaN<br/>• ±1.0: open or flip<br/>• 0.0: close any open position<br/>• +0.1 / -0.1: close short / close long only"]
        S4["<b>4. Place Exit Orders</b><br/>• Recalculate SL and TP from avg_price<br/>• Trailing stop replaces SL using best high/low<br/>• Flag time-window close when holding period is met"]
        S2 --> S3 --> S4
    end
    S1 --> S2
    S4 -. "evaluated on bar i + 1" .-> S1

    class S1,S2,S3,S4 left;
```

Because signals generated at bar `i`'s close are only evaluated on bar `i + 1`, trades can never peek ahead at future bars.

---

### When Bar `i` Opens

#### 1. Fill pending orders from bar `i - 1`

Orders placed at the close of bar `i - 1` are checked against bar `i`'s OHLC prices and bar `i - 1`'s `close`:

| Order Type | When It Triggers | Fill Price |
| --- | --- | --- |
| **Market** | No `order_price`, or already crosses prev `close` | Prev `close` *(default)* or `open` |
| **Limit** | `order_price` inside `[low, high]`, or `open` gaps past it | `order_price`, or `open` on gap-through |
| **Stop** (SL / TP / trailing) | Breached at prev `close`, `open`, or intra-bar `[low, high]` | Prev `close`, `open`, or `stop_price` |
| **Time window** | Position held for `time_window` bars | Prev `close` *(default)* or `open` |

At most **one trade** executes per bar, always at full requested size (bar volume is ignored). Once this step finishes, **all remaining pending orders are cancelled** — nothing carries over to future bars.

```{note} Stop order fill cases
:class: dropdown
Stop orders behave as stop-market orders with three cases:

| Case | Condition | Fill Price |
| --- | --- | --- |
| **Immediate** | Prev `close` already breaches stop | Prev `close` or `open` via `close_position(fill_price=...)` |
| **Gap-through** | Prev `close` safe, but `open` gaps past stop | Always `open` (ignores `fill_price`) |
| **Intra-bar** | `stop_price` lies inside `[low, high]` | `stop_price` (no intra-bar tick path in OHLC) |

- **SL beats TP** within the same tier — a conservative (worst-case) assumption, since bar data doesn't show which level was touched first. An immediate or gap-through TP still beats an intra-bar SL because it triggers earlier, at or before the open.
- When a stop triggers on bar `i`, `stop_price` is written to bar `i - 1` (where the stop was active), while `trade_price` and `trade_size` are written to bar `i`.
```

````{note} Fill priority when multiple orders could trigger
:class: dropdown
When more than one pending order could fill on bar `i`, `pfund` picks the highest-priority one:

```text
Immediate/gap stop ──▶ Time window ──▶ Market ──▶ Limit before stop ──▶ Intra-bar stop ──▶ Limit
```

| Priority | Order | Notes |
| --- | --- | --- |
| **1** | **Immediate or gap-through stop** | Prev `close` or gap-through `open` breaches SL/TP; SL beats TP |
| **2** | **Time-window close** | Fills at prev `close` or `open` |
| **3** | **Market order** | Fills at prev `close` or `open` |
| **4** | **Limit before intra-bar stop** | Both on the same side of `open`; closer to `open` fills first |
| **5** | **Intra-bar stop** | Bar `high` or `low` hits SL/TP during the bar; SL beats TP |
| **6** | **Limit order** | No stop contention |

For priority **#4**, suppose you hold a **long position** with a **stop loss** (`stop_price`) below `open`, and also placed a **buy limit order** (`limit_price`) to add to your position above that stop. As price moves down from `open`:

```text
open ──── limit_price ──── stop_price ──── low
```

Price reaches `limit_price` before `stop_price`, so the buy limit order fills first — and because at most one trade can execute per bar, the stop is skipped on this bar (see [Limitations](#prototyping-limitations)).
````

````{note} Dynamic universes (when a product drops out)
:class: dropdown
In a multi-product strategy, you may periodically re-screen which products to trade (for example, selecting the top 10 stocks each month). This changing set of active products is called a **dynamic universe**. You configure it by calling `create_signal(..., data_range=(period_start, period_end))` only for the products selected in each period:

```python
for period_start, period_end in periods:
    for product in selected_products:
        (
            df.filter(pl.col("product") == product)
            .create_signal(..., data_range=(period_start, period_end))
            .open_position(...)
            .close_position(...)
        )

df.backtest()
```

Suppose a product is selected in **Month 1** and **Month 3**, but dropped in **Month 2**. On the first bar of Month 2, when the product leaves your universe:

```text
Product leaves universe  ──▶  cancel pending orders & stops  ──▶  close open position at bar i's close
```

- **Consecutive periods carry positions**: If a product stays selected in both Month 1 and Month 2, its open position carries straight across — it only closes when the product drops out.
- **Holding without trading**: To keep an open position through Month 2 without placing new orders, still include the product for Month 2 with `NaN` signals.
- **No more rows in `df`**: Closing on drop-out only happens when the product still has later bars in `df` for the loop to visit. If its rows simply stop (e.g. a delisting or the end of your dataset), the loop finishes and any open position stays open on its last bar — it is not force-closed.
````

---

### When Bar `i` Closes

Once bar `i` closes, its `close` price and `signal[i]` are known.

#### 2. Update position

- Writes bar `i`'s `position` and `avg_price`, reflecting any fill from Step 1.
- If a position is open, increments its holding period by 1 bar (for `close_position(time_window=...)`) and updates the best price since entry (`high` for long, `low` for short) for `close_position(trailing_stop=...)`.

#### 3. Place orders from `signal[i]`

Using `signal[i]` from `create_signal()` and the order parameters from `open_position()` (`order_price`, `order_quantity`, `first_only`), `pfund` decides what order to place for **bar `i + 1`**. No order is placed if `signal[i]` or `order_price` is `NaN`.

- **`1.0` / `-1.0`**: Places an order sized `signal[i] * order_quantity`, unless `order_quantity` is `NaN` or gated by `first_only`. If you hold an opposite position, `pfund` adds the offset to flatten first and flip — for example, holding `+2` with signal `-1.0` and `order_quantity=1` places `-3`.
- **`0.0` / `0.1` / `-0.1`**: Places a closing order sized `-position` when a matching position is open, ignoring `order_quantity` and `first_only`.

See [Signal](components.md#signal) for all signal values.

````{note} How signal streaks and first_only work
:class: dropdown
Consecutive non-`NaN` signals with the same sign form a **streak** (`+1` for `1.0`/`0.1`, `-1` for `-1.0`/`-0.1`, `0` for `0.0`). With `open_position(first_only=True)`, only the first entry or flip trade in each streak executes:

```text
signal:   1.0   1.0   NaN   1.0  │  -1.0  -1.0  │  0.0
streak:  ───────── +1 ─────────  │  ─── -1 ───  │   0
trades:    ✓     ✗     ·     ✗   │    ✓     ✗   │   ✓   (first_only=True)
```

- **Close-only signals and automatic exits** (SL, TP, trailing stop, time window) never mark a streak as traded, and close-only signals are never blocked by `first_only`.
- **Streak resets happen right before Step 3**: a fill on bar `i` from an *older* streak's pending order will not block a new streak starting at bar `i`'s close.
- **Streak state persists across segments**: if a streak already traded under `first_only=False`, turning `first_only=True` on in a later segment still blocks entries until the sign changes.
````

#### 4. Place stop and time-window exits

If a position is open, `pfund` calculates active exits from `close_position()` for **bar `i + 1`**:

| Exit (`close_position()` param) | Trigger / Anchor | Notes |
| --- | --- | --- |
| **`stop_loss` & `take_profit`** | Anchored to `avg_price` | Recalculated fresh every bar |
| **`trailing_stop`** | Anchored to best `high` (long) or `low` (short) since entry | **Replaces** `stop_loss` when set |
| **`time_window`** | Holding period reaches `time_window` bars | Closes entire position on bar `i + 1` |

Because Step 1 clears all pending orders every bar, exit levels automatically stay in sync whenever `avg_price`, trailing extremes, or segment parameters change.

---

(prototyping-limitations)=
## Limitations

- **One trade per bar**: You cannot both enter and exit — or fill multiple orders — on the same bar.
- **Volume is ignored**: Orders always fill at their full requested size regardless of the bar's traded volume.
- **No resting orders**: Unfilled pending orders are cancelled at the end of each bar rather than carrying over as GTC orders.
- **Bar-level stops only**: Intra-bar stops fill at `stop_price` with no intra-bar tick path; when both stop loss and take profit could trigger on the same bar, stop loss wins conservatively.
- **Stateless signals & no venue simulation**: Signals are computed up front without access to current positions, balances, margin, or venue-specific execution rules.

### When Prototyping Isn't for You

Strategy prototyping is meant to answer one question fast: **is the signal quality (usually generated by an ML model) good enough to be worth validating further?**

You should **only consider skipping prototyping** and going straight to [event-driven backtesting](../building_components/strategy.md#strategy-event-driven-backtesting) — which is slower, but simulates real state and venue execution — **if your strategy's core edge depends on exact mechanics that prototyping simplifies away**:

- **State-dependent logic**: Signals that depend on your current position, unrealized PnL, cash balance, or margin.
- **Complex order management**: Multiple orders on the same bar, partial fills, resting GTC orders, or custom order types.
- **Exact execution constraints**: Volume-limited fills, venue-specific order rules, or real-time commission and margin checks.
