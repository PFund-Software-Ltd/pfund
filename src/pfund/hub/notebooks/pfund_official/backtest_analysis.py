# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo==0.26.1",
#     "pfund==0.0.27",
#     "pfeed==0.0.27",
#     "pfund-kit==0.1.27",
#     "pfund-blocks==0.0.8",
#     "jquantstats==0.13.2",
#     "polars==2.2.0",
#     "duckdb==2.0.1",
# ]
#
# # all required, build them from the strategy with pf.hub.get_backtest_params(strategy)
# [tool.pfund.parameters]
# strategy = { type = "str", required = true }
# engine = { type = "str", required = true }
# project = { type = "str", required = true }
# run = { type = "str", required = true }
# split = { type = "str", required = true }
# mode = { type = "str", required = true }
# datalake_path = { type = "str", required = true }
#
# # the charts are always light, so a dark page wouldn't match them
# [tool.marimo.display]
# theme = "light"
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="columns")

with app.setup:
    from dataclasses import dataclass, replace
    from pathlib import Path
    from functools import cached_property
    from typing import ClassVar, NamedTuple, cast

    import marimo as mo
    import jquantstats as jq
    import polars as pl
    import pfund as pf

    # parameters passed by pf.analyze(), declared in [tool.pfund.parameters] in the header above;
    # empty when the notebook is imported instead of run by marimo
    #
    # Opened with no parameters at all, e.g. on molab, the notebook shows a made-up sample backtest.
    # Anything passed means a real backtest: load_params() raises if a parameter is missing,
    # and a real backtest that fails to load must never fall back to the sample.
    #
    # The one exception is --sample, for internal use: it picks another sample, see load_sample(). It must be passed alone.
    cli_args = {name: value for name, value in mo.cli_args().items() if name} if mo.running_in_notebook() else {}
    is_sample = mo.running_in_notebook() and not cli_args.keys() - {"sample"}
    if "sample" in cli_args and not is_sample:
        raise ValueError("--sample can't be combined with the parameters of a real backtest.")
    params = {} if is_sample else pf.hub.load_params(__file__)


@app.cell(hide_code=True)
def _():
    # marimo fixes each column at 740px in the app and the exported page: share the window's width instead.
    # 240px = the page's side padding, the gap between the columns and the scrollbar
    _column_width = """
    <style>
        :root:root { --content-width: clamp(740px, calc((100vw - 240px) / 2), 1110px); }
    </style>
    """
    if is_sample:
        # the badge stays on screen while scrolling, the info box explains it;
        # the css keeps the other cells from covering the badge in marimo's editor
        # and puts the last cell (the charts) in a second column in molab's preview, which ignores column=1
        _output = mo.Html("""
        <style>
            :is(.marimo-cell, .group\\/column):has(.pfund-sample-badge) { z-index: 20 !important; }
            @media (min-width: 1200px) {
                :has(> .notebook-preview .pfund-sample-badge) { max-width: 1900px !important; }
                .notebook-preview:has(.pfund-sample-badge) { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 16px !important; align-items: start; }
                .notebook-preview:has(.pfund-sample-badge) > * { grid-column: 1; margin-bottom: 12px; }
                .notebook-preview:has(.pfund-sample-badge) > :last-child { grid-column: 2; grid-row: 1 / span 100; }
            }
        </style>
        <div class="pfund-sample-badge" style="position:fixed; top:10px; left:50%; transform:translateX(-50%); z-index:1000; pointer-events:none;
                    padding:4px 16px; border-radius:999px; background:#b45309; color:white;
                    font:700 13px sans-serif; letter-spacing:.08em; box-shadow:0 2px 8px rgba(0,0,0,.3);">
            ⚠ SAMPLE DATA
        </div>
        <div style="border:1px solid #bfdbfe; border-left:5px solid #3b82f6; border-radius:8px; padding:16px 20px;
                    background:#eff6ff; color:#1f2937; font-family:sans-serif;">
            <div style="font-size:22px; font-weight:800; color:#1e3a8a;">pfund’s Default Backtest Template</div>
            <div style="margin-top:8px; font-weight:700; color:#b45309;">⚠ All results in this notebook are based on sample data.</div>
            <ul style="margin:8px 0; padding-left:20px; list-style:disc; line-height:1.6;">
                <li><b>What is this?</b> pfund uses notebook templates to analyze backtest results. This is the official default backtest template that shows you what your backtest analysis will look like if you run your own backtest.</li>
                <li><b>How does it work?</b> Run your backtest with pfund, then add one line of code to open this notebook with your results. Backtesting and analysis are separate by design.</li>
                <li><b>Want to analyze your own strategy?</b> Get started with
                    <a href="https://github.com/PFund-Software-Ltd/pfund" target="_blank" style="color:#1d4ed8; text-decoration:underline;">pfund on GitHub</a>.</li>
                <li><b>Want to share your own backtest analysis?</b> Turn it into a template and open a pull request to share it with the community. See the
                    <a href="https://pfund.pfund.ai/doc/contributing" target="_blank" style="color:#1d4ed8; text-decoration:underline;">contributing guide</a>.</li>
            </ul>
            <a href="https://molab.marimo.io/github/PFund-Software-Ltd/pfund/blob/main/src/pfund/hub/notebooks/pfund_official/backtest_analysis.py" target="_blank">
                <img src="https://marimo.io/molab-shield.svg" alt="Open in molab" style="display:inline-block; vertical-align:middle;"></a>
            <span style="margin-left:8px; font-size:14px; vertical-align:middle;">To edit the notebook, click the “Open in molab” badge on the left.</span>
        </div>
        """)
    else:
        _output = mo.md(
            f"**Your backtest:** `{params['strategy']}`, project `{params['project']}`, run `{params['run']}`, "
            f"split `{params['split']}`, `{params['mode']}`"
        )
    mo.Html(_column_width + _output.text)


@app.function
def compute_metrics(params) -> dict:
    """Compute this template's metrics: the template's entry point for programmatic use.

    pf.analyze(..., show=False) imports this notebook without opening it, calls
    compute_metrics(**template.params) and returns its result. The cells below call it too,
    with `params`, so the notebook and programmatic use share the same computation.

    Guidelines:
        - Take each parameter declared in [tool.pfund.parameters] as a keyword argument,
          with the same default, e.g. `def compute_metrics(run_name: str, slippage: float = 0.0)`.
        - Use only names from the setup cell and other @app.function's (marimo's rule for
          functions reusable outside the notebook): put every import in the setup cell.
        - Do not read UI elements: if a UI control should change the result,
          make it a parameter and pass the control's value in from a cell.
        - Return the results as a dict, e.g. {"sharpe_ratio": 1.2, "max_drawdown": -0.18}.
    """
    return {}


@app.function(hide_code=True)
def strategy_path(params) -> Path:
    return (
        Path(params["datalake_path"]) / params["engine"] / "runs" / "BACKTEST"
        / params["project"] / params["run"] / "strategies" / params["strategy"]
    )


@app.function(hide_code=True)
def load_df(params) -> pl.DataFrame:
    """Read the strategy's backtest df saved by strategy.save_df(), see pf.hub.get_backtest_params() for params."""
    import duckdb

    from pfund._pfeed_source.component.data_handler import PFundComponentDataHandler

    strategy, project, run = params["strategy"], params["project"], params["run"]
    path = strategy_path(params) / "trading_df"
    # e.g. "721_1d/val/fold=3" -> "split_721_1d__val__fold_3", the DuckLake-safe names save_df() writes
    split_parts = [
        PFundComponentDataHandler.sanitize_table_name(part)
        for part in f"split={params['split']}".split("/")
    ]
    schema = "__".join(["BACKTEST", project, run])
    table = "__".join(["strategies", strategy, *split_parts, params["mode"]])
    with duckdb.connect() as conn:
        conn.execute("SET TimeZone = 'UTC'")
        conn.execute(
            "ATTACH ? AS lake (DATA_PATH ?, READ_ONLY)",
            [f"ducklake:sqlite:{path}/pfeed.db", f"{path}/data/"],
        )
        return conn.sql(
            f'SELECT * FROM lake."{schema}"."{table}" ORDER BY chunk_num, date, product'
        ).pl()


@app.class_definition(hide_code=True)
class PnlTerms(NamedTuple):
    multiplier: float
    settlement_currency: str
    inverse_future: bool


@app.function(hide_code=True)
def load_pnl_terms(params) -> dict[str, PnlTerms]:
    """Read the contract terms saved with the run, including older runs without multipliers."""
    import json
    import math

    from pfund_blocks.entities.products.product_basis import ProductBasis

    metadata = json.loads((strategy_path(params) / "metadata.json").read_text())
    terms = {}
    for data in metadata["datas"]:
        product = data["product"]
        name = product["name"]
        basis = ProductBasis.model_validate(product["basis"])
        kind = basis.product_type
        multiplier = float(product.get("multiplier", 1))
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(f"Invalid contract multiplier for {name}.")
        currency = basis.base_asset if kind.is_inverse() else basis.quote_asset
        settlement = (product.get("market") or {}).get("settlement_currency") or currency
        if settlement != currency:
            raise ValueError(f"{name} requires conversion from {currency} to {settlement}.")
        contract = PnlTerms(multiplier, settlement, kind.is_future() and kind.is_inverse())
        if name in terms and terms[name] != contract:
            raise ValueError(f"Conflicting contract terms for {name}.")
        terms[name] = contract
    return terms


@app.function(hide_code=True)
def load_sample(name: str | None = None) -> tuple[pl.DataFrame, dict[str, PnlTerms]]:
    """Read the made-up backtest df shown when no parameters are passed, with its contract terms.

    Args:
        name: a file in the samples folder, e.g. "sample_backtest_multi_product", or any part of its name that
            matches only that file, e.g. "multi_product". An exact name wins. Defaults to "sample_backtest".
    """
    filename = "sample_backtest.parquet"
    folder = Path(__file__).parent / "../../samples"
    if name is not None:
        stems = sorted(path.stem for path in folder.glob("*.parquet"))
        wanted = str(name).removesuffix(".parquet")
        matches = [wanted] if wanted in stems else [stem for stem in stems if wanted in stem]
        if not wanted or len(matches) != 1:
            raise ValueError(f"--sample {name!r} should match exactly one sample, got {matches}. Samples: {stems}")
        filename = f"{matches[0]}.parquet"
    path = folder / filename
    # the samples folder isn't there when the notebook is copied or opened from GitHub
    source = path if path.is_file() else (
        "https://raw.githubusercontent.com/PFund-Software-Ltd/pfund/main/"
        f"src/pfund/hub/samples/{filename}"
    )
    return pl.read_parquet(source), {
        "SAMPLE_BTC_USDT_PERPETUAL": PnlTerms(1.0, "USDT", False),
        "SAMPLE_ETH_USD_INVERSE_PERPETUAL": PnlTerms(10.0, "ETH", True),
        "SAMPLE_MES_USD_FUTURE": PnlTerms(5.0, "USD", False),
    }


@app.function(hide_code=True)
def merge_bars(
    df: pl.DataFrame, terms: dict[str, PnlTerms], slippage: float, fee_rate: float,
) -> pl.DataFrame:
    """Merge an event-driven backtest df into one row per bar, the shape jq and the rest of this notebook expect.

    An event-driven backtest can place several orders and fill several trades on the same bar. A row holds at most
    one of each, so the bar repeats. jq takes one price and one position per bar, so the rows are merged first.
    A vectorized backtest has at most one order and one trade per bar, so it never needs this and skips it.
    The merge only feeds the PnL calculation: the saved backtest df keeps every order and trade.

    Example: buy 1 at 100 and sell 0.4 at 102 on the same bar.

        date  | close | trade_price | trade_size | position
        11:01 | 101   | 100         | 1          | 0.6
        11:01 | 101   | 102         | -0.4       | 0.6

    becomes

        date  | close | trade_price | trade_size | position | round_trip_pnl
        11:01 | 101   | 100         | 0.6        | 0.6      | 0.8

    0.4 was both bought and sold within the bar (a round trip), which earned 0.4 * (102 - 100) = 0.8.
    The other 0.6 was bought at 100 and is still held, like a single trade.
    The bar's PnL is 0.6 * (101 - 100) + 0.8 = 1.4, the same as adding up both trades.

    How each column is merged:
        - close, position: already the same on all rows of a bar (position is the one at the end of the bar)
        - trade_size: the sum of the bar's trades
        - trade_price: the average price of the buys if the bar bought more than it sold, of the sells if it sold more.
          Averaging both together could give a price nobody traded at. Null if they cancel out, e.g. buy 1 and sell 1:
          nothing is left to price, and round_trip_pnl holds all of the bar's trading profit
        - round_trip_pnl: the profit of the round trip, before costs
        - round_trip_cost: the slippage and fees of the round trip. Those of the remaining trade are applied later,
          the same way as for a vectorized backtest
        - orders: dropped, PnL doesn't use them

    Args:
        df: the event-driven backtest df, its rows in any order.
        terms: the contract terms of each product. Inverse futures are averaged in 1 / price.
        slippage: as a fraction, e.g. 0.0005 for 5 bps.
        fee_rate: as a fraction, e.g. 0.0005 for 5 bps.

    Returns:
        One row per (date, product, resolution).

    Raises:
        ValueError: If a trade has no price, a trade_id repeats, or a bar's rows disagree on close or position.
    """
    size = pl.col("trade_size").fill_nan(0).fill_null(0)
    price = pl.col("trade_price")
    key = ["date", "product", "resolution"]
    if df.select(((size != 0) & ~price.is_finite().fill_null(False)).any()).item():
        raise ValueError("Every trade needs an execution price.")
    if "trade_id" in df.columns and df.select("product", "trade_id").drop_nulls().is_duplicated().any():
        raise ValueError("Each trade_id should appear only once per product.")
    if df.group_by(key).agg(pl.col("close", "position").n_unique()).select(
        pl.any_horizontal(pl.col("close", "position") > 1).any()
    ).item():
        raise ValueError("All rows of a bar should have the same close and position.")

    merged = []
    for (product, _), group in df.partition_by("product", "resolution", as_dict=True).items():
        inverse = product in terms and terms[product].inverse_future
        if inverse and group.select(((size != 0) & (price <= 0)).any()).item():
            raise ValueError(f"Inverse contract {product} requires positive fill prices.")

        def value(p, inverse=inverse):
            return 1 / p if inverse else p

        sides = {"buy": size > 0, "sell": size < 0}
        bars = group.group_by(key).agg(
            pl.col("close", "position").first(),
            *(size.abs().filter(on).sum().alias(f"{side}_size") for side, on in sides.items()),
            # inverse contracts are averaged in 1 / price; a single trade keeps its exact price
            *(
                pl.when(on.sum() == 1).then(price.filter(on).first())
                .otherwise(value((size.abs() * value(price)).filter(on).sum() / size.abs().filter(on).sum()))
                .alias(f"{side}_price")
                for side, on in sides.items()
            ),
        )
        buy, sell = pl.col("buy_price"), pl.col("sell_price")
        paid_buy, paid_sell = buy * (1 + slippage), sell * (1 - slippage)
        total = pl.col("buy_size") + pl.col("sell_size")
        net = pl.col("buy_size") - pl.col("sell_size")
        # e.g. 0.1 + 0.2 - 0.3 isn't exactly 0
        net = pl.when(net.abs() <= 1e-9 * total).then(0.0).otherwise(net)
        round_trip = pl.min_horizontal("buy_size", "sell_size")

        def profit(buy, sell, value=value, inverse=inverse):
            return value(buy) - value(sell) if inverse else sell - buy

        gross = round_trip * profit(buy, sell)
        fees = round_trip * (value(paid_buy) + value(paid_sell)) * fee_rate
        cost = gross - round_trip * profit(paid_buy, paid_sell) + fees
        merged.append(bars.select(
            *key, "close", "position",
            pl.when(net > 0).then(buy).when(net < 0).then(sell).alias("trade_price"),
            # null without trades, so backtest_groups() still skips products never backtested
            pl.when(total > 0).then(net).alias("trade_size"),
            pl.when(round_trip > 0).then(gross).otherwise(0.0).alias("round_trip_pnl"),
            pl.when(round_trip > 0).then(cost).otherwise(0.0).alias("round_trip_cost"),
        ))
    return pl.concat(merged)


@app.function(hide_code=True)
def backtest_groups(df: pl.DataFrame, terms: dict[str, PnlTerms]) -> dict[str, pl.DataFrame]:
    """Select configured products and validate each product's fills on its own bars."""
    groups = {}
    for product, resolution in (
        df.select("product", "resolution").unique().sort("product").rows()
    ):
        sub_df = df.filter(
            pl.col("product") == product, pl.col("resolution") == resolution
        ).sort("date")

        # pfund leaves these columns empty when the pair was never backtested.
        if all(
            sub_df[c].fill_nan(None).null_count() == sub_df.height
            for c in ("position", "trade_size", "trade_price")
        ):
            continue

        if product not in terms:
            raise ValueError(f"Missing contract terms for {product}.")
        contract = terms[product]
        position = pl.col("position")
        previous_position = position.shift(1, fill_value=0)
        size = pl.col("trade_size").fill_nan(0).fill_null(0)
        price = pl.col("trade_price")
        close = pl.col("close")
        valid_values, positions_match = sub_df.select(
            (
                close.is_finite()
                & position.is_finite()
                & ((size == 0) | price.is_finite())
            ).fill_null(False).all(),
            # relative to the position, whose own rounding remains when the bar's trades cancel out
            (
                (position - previous_position - size).abs()
                <= 1e-9 * pl.max_horizontal(position.abs(), previous_position.abs(), size.abs())
            ).all(),
        ).row(0)
        if not valid_values:
            raise ValueError(
                f"Missing or invalid data for {product} at {resolution}. "
                "Every bar needs a closing price and a position. Every trade needs an execution price."
            )
        if not positions_match:
            raise ValueError(
                f"Unexpected position for {product} at {resolution}. "
                "Each bar’s position should equal the previous position plus trade_size. "
                "The position before the first bar is assumed to be zero."
            )

        if product in groups or sub_df["date"].n_unique() != sub_df.height:
            raise ValueError(f"Expected one bar per timestamp for {product} in the selected chunk.")
        if contract.inverse_future and sub_df.select(((close <= 0) | ((size != 0) & (price <= 0))).any()).item():
            raise ValueError(f"Inverse contract {product} requires positive closes and fill prices.")
        groups[product] = sub_df.select(
            "date", "product", "resolution", "close", "position", "trade_price", "trade_size",
            # only after merge_bars()
            *(c for c in ("round_trip_pnl", "round_trip_cost") if c in sub_df.columns),
        )
    if not groups:
        raise ValueError("No backtested products found.")
    return groups


@app.function(hide_code=True)
def compute_daily_returns(
    bars: pl.DataFrame, aum: float, reporting_currency: str,
) -> pl.DataFrame:
    """Sum in settlement currency before day-end FX conversion."""
    from pfund_kit.utils.fx import get_fx_rates

    daily = bars.group_by(pl.col("date").dt.date(), "pnl_currency").agg(pl.col("pnl").sum())
    converted = []
    for (currency,), group in daily.partition_by("pnl_currency", as_dict=True).items():
        rates = get_fx_rates(currency, reporting_currency, group["date"].min(), group["date"].max())
        converted.append(group.select(
            "date", (pl.col("pnl") * pl.col("date").replace_strict(rates)).alias("pnl")
        ))
    daily = pl.concat(converted).group_by("date").agg(pl.col("pnl").sum()).sort("date")
    opening = aum + daily["pnl"].cum_sum().shift(1, fill_value=0)
    # Keep daily returns contiguous so splitting the first row off doesn't change sums.
    return daily.select("date", (pl.col("pnl") / opening).alias("returns")).rechunk()


@app.function(hide_code=True)
def compute_returns_by_product(pnls: pl.DataFrame, aum: float, reporting_currency: str) -> pl.DataFrame:
    """Daily returns of the total and of each product, one column each. Null on days without a bar.

    Each product is measured against the whole initial AUM, as if it were the only one traded,
    so the products' cumulative returns add up to the total's.
    """
    returns = compute_daily_returns(pnls, aum, reporting_currency).rename({"returns": "Total"})
    for (product,), group in sorted(pnls.partition_by("product", as_dict=True).items()):
        daily = compute_daily_returns(group, aum, reporting_currency)
        # the total can survive a loss that wipes out one product's own equity
        if ((1 + daily["returns"]).cum_prod() <= 0).any():
            raise ValueError(f"{product} alone lost more than the initial AUM, so its returns can't be calculated.")
        returns = returns.join(daily.rename({"returns": product}), on="date", how="left")
    # days without a bar stay null, e.g. weekends, or before a product's first bar
    return returns


@app.class_definition(hide_code=True)
@dataclass(frozen=True)
class BacktestContext:
    bars: dict[str, pl.DataFrame]
    terms: dict[str, PnlTerms]
    fx: pl.DataFrame
    slippage: float
    fee_rate: float


@app.cell(hide_code=True)
def _():
    mo.accordion({"Deep dive: how does this report calculate PnL from actual fills?": mo.md(r"""
    This report uses [jquantstats](https://github.com/jebel-quant/jquantstats), an open-source Python library for
    portfolio analytics. Its `Portfolio` class derives everything from the profit and loss (PnL) of each bar:
    PnL → net asset value (NAV) → returns → metrics and charts. We replace only its PnL calculation (`profits`),
    so the rest of jquantstats works on the PnL of the actual backtest.

    **The problem:** jquantstats computes PnL as `previous_position * (close - previous_close)`. It takes one price
    per bar, so it assumes every trade is executed at the closing price. In a pfund backtest, each trade (fill)
    has its own execution price, `trade_price`.

    **The trick: merge `trade_price` and `close` into one price series.**

    ```
    jq_price = trade_price if the bar has a trade, else close
    raw      = previous_position * (jq_price - previous_jq_price)
    ```

    **The correction:** `raw` alone is wrong on a bar with a trade. The bar's PnL should value the position
    at the close, but `raw` stops at the fill price, so it misses the move from the fill to the close.
    `adjustment` adds that missing move.

    On the next bar, `raw` starts from the previous fill price, so it includes that same move again.
    Subtracting `previous_adjustment` removes the duplicate.

    ```
    adjustment = position * (close - jq_price)
    pnl        = raw + adjustment - previous_adjustment
    ```

    **Example:** start flat and buy 1 at 100.

    | Bar | trade_price | close | jq_price | raw | adjustment | previous_adjustment | pnl |
    |---|---|---|---|---|---|---|---|
    | 1 | 100 | 103 | 100 | 0 | 3 | 0 | **3** |
    | 2 | – | 105 | 105 | 5 | 0 | 3 | **2** |

    The total is 5 = 105 - 100, and each bar is valued at its close.

    **Same as the standard PnL formula:** PnL is usually calculated by splitting each bar into two parts:

    ```
    holding PnL = previous_position * (close - previous_close)   # what you already held
    fill PnL    = trade_size * (close - trade_price)             # what you traded on this bar
    ```

    Our formula looks different but gives the same number. Write out its three terms:

    ```
    pnl = previous_position * (jq_price - previous_jq_price)     # raw
        + position * (close - jq_price)                          # adjustment
        - previous_position * (previous_close - previous_jq_price)  # previous_adjustment
    ```

    `previous_jq_price` cancels out, and the rest rearranges to:

    ```
    pnl = previous_position * (close - previous_close)           # holding PnL
        + (position - previous_position) * (close - jq_price)    # fill PnL
    ```

    The second line is the fill PnL because the change in position is what you traded (`trade_size`),
    and `jq_price` is `trade_price` on a bar with a trade. Without a trade, the change is 0, so the line is 0.

    If the position ever changed by something other than `trade_size`, the two formulas would disagree.
    The report checks every bar for this and raises an error (see `backtest_groups()`).

    **Other details:**

    - **Slippage** is applied to `trade_price` before merging.
    - **Fees** are subtracted from `pnl`.
    - **Inverse futures** use `-1 / price` in place of each price.
    - **The contract multiplier** scales the result.
    - **Several trades in one bar** (event-driven backtests only) are merged first: `trade_size` is their sum and
      `trade_price` their average. The profit on what was both bought and sold within the bar is added separately,
      and counts as timing below (see `merge_bars()`).

    **Tilt and timing:** jquantstats also splits the PnL into *tilt* (holding the average exposure the whole time)
    and *timing* (deviating from that average). It does this by creating two extra portfolios, passing them only
    prices and positions, so they would lose the execution prices and exchange rates. `from_backtest()` therefore
    creates a subclass for each run, `PortfolioWithContext`, that carries this information. The extra portfolios are
    created from the same subclass, so they can compute their PnL the same way, but without slippage and fees.
    """)})


@app.class_definition(hide_code=True)
@dataclass(frozen=True, kw_only=True)
class Portfolio(jq.Portfolio):
    """Preserve bar-level marks and use pfund fills to calculate per-product PnL."""

    context: ClassVar[BacktestContext]
    # True: the real backtest, using its recorded positions and including slippage and fees.
    # False: a portfolio created by jq (tilt, timing), using hypothetical positions without costs.
    # Defaults to False because jq doesn't know this field and never sets it.
    actual: bool = False
    # True: the timing portfolio, which takes the profit of round trips within a bar, see merge_bars().
    round_trips: bool = False

    def __post_init__(self):
        if not hasattr(type(self), "context"):
            raise NotImplementedError("Use Portfolio.from_backtest() to supply pfund fills and FX rates.")
        super().__post_init__()

    @classmethod
    def from_backtest(
        cls, df: pl.DataFrame, terms: dict[str, PnlTerms], *,
        mode: str, aum: float, reporting_currency: str = "USD",
        slippage_bps: float = 0, trading_fee_bps: float = 0,
    ):
        from pfund_kit.utils.fx import get_fx_rates

        if not 0 <= slippage_bps < 10_000 or not 0 <= trading_fee_bps < 10_000:
            raise ValueError("Slippage and fees must each be in [0, 10,000) bps.")
        # a vectorized backtest already has one row per bar
        if mode != "vectorized":
            df = merge_bars(df, terms, slippage_bps / 10_000, trading_fee_bps / 10_000)
        bars = backtest_groups(df, terms)
        dates = pl.concat([group.select("date") for group in bars.values()]).unique().sort("date")
        days = dates["date"].dt.date()
        prices = cash = fx = dates
        for product, group in bars.items():
            contract = terms[product]
            rates = get_fx_rates(contract.settlement_currency, reporting_currency, days.min(), days.max())
            rate = days.replace_strict(rates)
            aligned = dates.join(group, on="date", how="left", maintain_order="left")
            close = aligned["close"].forward_fill()
            position = aligned["position"].forward_fill().fill_null(0)
            # jq values exposure at the close. Execution prices only affect PnL.
            unit = (1 / close if contract.inverse_future else close) * contract.multiplier * rate
            prices = prices.with_columns(unit.alias(product))
            cash = cash.with_columns((position * unit).fill_null(0).alias(product))
            fx = fx.with_columns(rate.alias(product))

        # jq rebuilds tilt and timing via type(self).from_cash_position().
        # Scope the shared context to this run, including after the UI changes.
        class PortfolioWithContext(cls):
            context = BacktestContext(bars, terms, fx, slippage_bps / 10_000, trading_fee_bps / 10_000)

        portfolio = PortfolioWithContext(
            prices=prices, cashposition=cash, aum=aum, compounding=True, actual=True,
        )
        nav = portfolio.nav_accumulated
        depleted = nav[:-1].filter(pl.col("NAV_accumulated") <= 0)
        if not depleted.is_empty():
            timestamp, equity = depleted.select("date", "NAV_accumulated").row(0)
            balance = f"{equity:,.8f}".rstrip("0").rstrip(".")
            raise ValueError(
                f"Portfolio equity closed at {balance} {reporting_currency} on {timestamp}. "
                "Losses exhausted the initial AUM. Subsequent returns require positive equity. "
                "Increase the initial AUM or rerun the backtest with smaller positions."
            )
        return portfolio

    @cached_property
    def settlement_pnls(self) -> pl.DataFrame:
        """Compute on each product's own bars. Tilt and timing share gross execution prices."""
        ctx = self.context
        units = None if self.actual else self.units
        pnls = []
        for product, bars in ctx.bars.items():
            contract = ctx.terms[product]
            close = bars["close"]
            size = bars["trade_size"].fill_nan(0).fill_null(0)
            jq_price = close.zip_with(size == 0, bars["trade_price"])
            if units is None:
                position = bars["position"]
                jq_price = jq_price + size.sign() * jq_price.abs() * ctx.slippage
            else:
                # Recompute quantities from jq's transformed cash exposures.
                position = bars.select("date").join(
                    units.select("date", product), on="date", how="left", maintain_order="left",
                )[product].fill_null(0)

            if contract.inverse_future:
                close, jq_price = -1 / close, -1 / jq_price

            # Reverse the previous bar's valuation adjustment to avoid double-counting.
            previous = position.shift(1, fill_value=0)
            raw = previous * jq_price.diff().fill_null(0)
            adjustment = position * (close - jq_price)
            pnl = raw + adjustment - adjustment.shift(1, fill_value=0)
            if self.actual:
                pnl = pnl - (size * jq_price).abs() * ctx.fee_rate
            if "round_trip_pnl" in bars.columns:
                if self.actual:
                    pnl = pnl + bars["round_trip_pnl"] - bars["round_trip_cost"]
                elif self.round_trips:
                    pnl = pnl + bars["round_trip_pnl"]
            pnls.append(bars.select(
                "date", "product", pl.lit(contract.settlement_currency).alias("pnl_currency"),
                (contract.multiplier * pnl).alias("pnl"),
            ))
        return pl.concat(pnls)

    @cached_property
    def profits(self) -> pl.DataFrame:
        """Translate each bar at its day's FX rate. Other products' missing bars earn zero."""
        pnls = self.settlement_pnls.pivot(on="product", index="date", values="pnl").sort("date")
        return pnls.select("date", *(
            (pl.col(product).fill_null(0) * self.context.fx[product]).alias(product)
            for product in self.assets
        ))

    @property
    def timing(self):
        return replace(super().timing, round_trips=True)

    def lag(self, n):
        raise NotImplementedError("Simulate execution delays in the pfund backtest.")

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("This jq calculation has not been verified for pfund backtests.")

    smoothed_holding = truncate = correlation = _unsupported
    turnover_summary = cost_adjusted_returns = trading_cost_impact = deduct_management_fee = _unsupported
    turnover = turnover_weekly = trades_units = trades_currency = property(_unsupported)
    position_delta_costs = net_cost_nav = property(_unsupported)


@app.cell(hide_code=True)
def _():
    if is_sample:
        all_chunks, terms = load_sample(cast("str | None", cli_args.get("sample")))
    else:
        all_chunks, terms = load_df(params), load_pnl_terms(params)
    _chunks = all_chunks["chunk_num"].unique().sort().to_list()
    mo.stop(not _chunks or None in _chunks, mo.md("Expected backtest rows with chunk numbers."))
    chunk_num = mo.ui.dropdown(
        {str(n): n for n in _chunks},
        value=str(_chunks[0]),
        allow_select_none=False,
        label=(
            'Chunk number <span title="The chunk number identifies which independently tested date range to analyze. '
            'Each chunk starts with the initial AUM and no open positions.">ⓘ</span>'
        ),
    )
    default_aum = {
        "USD": 100_000,
        "EUR": 100_000,
        "GBP": 100_000,
        "CAD": 100_000,
        "JPY": 10_000_000,
        "HKD": 1_000_000,
        "TWD": 1_000_000,
        "CNY": 1_000_000,
        "BTC": 10,
        "ETH": 100,
        "USDT": 100_000,
    }
    reporting_currency = mo.ui.dropdown(
        list(default_aum),
        value="USD", allow_select_none=False, label="**Reporting currency**",
    )
    show_chunk = _chunks != [0]
    # nothing to split with one product; products never backtested have no positions
    show_split = all_chunks.filter(pl.col("position").fill_nan(None).is_not_null())["product"].n_unique() > 1
    slippage_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=0, debounce=True, full_width=True,
    )
    trading_fee_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=0, debounce=True, full_width=True,
    )
    split_by_product = mo.ui.switch(label="**Split by product**")
    # REVIEW: Re-enable this control and the report's rf argument once jquantstats
    # fixes reports.metrics(), which accepts rf but ignores it for Sharpe and Sortino.
    # https://github.com/Jebel-Quant/jquantstats/issues/1080
    # risk_free_rate_pct = mo.ui.number(
    #     start=-99.99, step=0.01, value=5, debounce=True, full_width=True,
    # )
    return (
        all_chunks,
        chunk_num,
        default_aum,
        reporting_currency,
        show_chunk,
        show_split,
        slippage_bps,
        split_by_product,
        terms,
        trading_fee_bps,
    )


@app.cell(hide_code=True)
def _(default_aum, reporting_currency):
    # In its own cell: next to the other controls, changing any of them would reset the AUM to its default.
    aum = mo.ui.number(
        start=0, step=0.00000001, value=default_aum[reporting_currency.value],
        debounce=True, full_width=True,
    )
    return (aum,)


@app.cell(hide_code=True)
def _(
    aum,
    chunk_num,
    reporting_currency,
    show_chunk,
    show_split,
    slippage_bps,
    split_by_product,
    trading_fee_bps,
):
    _controls = [reporting_currency, mo.md("**Initial AUM**"), aum.style(width="8rem")]
    if show_chunk:
        _controls.insert(0, chunk_num)
    mo.vstack([
        mo.hstack(_controls, justify="start", align="center", wrap=False),
        mo.hstack([
            mo.md("**Slippage (bps)**"), slippage_bps.style(width="6rem"),
            mo.md("**Trading fee (bps)**"), trading_fee_bps.style(width="6rem"),
        ], justify="start", align="center", wrap=False),
        # mo.hstack([
        #     mo.md("**Risk-free rate (%/year)**"), risk_free_rate_pct.style(width="6rem"),
        # ], justify="start", align="center", wrap=False),
        *([split_by_product] if show_split else []),
    ])


@app.cell(hide_code=True)
def _(aum, reporting_currency, show_split, split_by_product):
    _amount = f"{aum.value:,.8f}".rstrip("0").rstrip(".") if aum.value is not None else "—"
    _split = "" if not show_split else (
        "- The metrics and charts are **split by product**.\n" if split_by_product.value
        else "- The metrics and charts show **all products combined**.\n"
    )
    _is_split = show_split and split_by_product.value
    # the split chart uses daily returns, like the metrics table
    _resolution = "" if _is_split else (
        "- The charts follow your data’s resolution, but the metrics table uses one return per day. "
        "With bars shorter than a day, its max drawdown can therefore be smaller than the one in the chart.\n"
    )
    # the split chart has no tilt and timing lines
    _tilt_timing = "" if _is_split else (
        "- **Tilt** and **Timing** show where your profit came from: holding or trading.\n"
        "    - **Tilt** is what you’d have made by just holding your average position, without trading in and out.\n"
        "    - **Timing** is what your trading added: holding more, less or nothing at the right moments.\n"
        "    - If Timing ends below your initial AUM, your trading lost money, and just holding would have done better. "
        "[Learn more](https://jebel-quant.github.io/jquantstats/#tilt--timing-attribution)\n"
    )
    mo.md(
        f"- Initial AUM is **{_amount} {reporting_currency.value}**.\n"
        "- Daily PnL is converted at day-end.\n"
        "- Slippage raises the buy price and lowers the sell price.\n"
        "- The trading fee is calculated on each fill’s trade value after slippage.\n"
        "- **1 bp = 0.01%.**\n"
        f"{_split}"
        f"{_resolution}"
        f"{_tilt_timing}"
        # "- Enter 5 for a 5% annual risk-free rate. Sharpe and Sortino use this rate. PnL stays unchanged."
    )


@app.cell(hide_code=True)
def _(all_chunks, aum, chunk_num, slippage_bps, trading_fee_bps):
    mo.stop(aum.value is None or aum.value <= 0, mo.md("Enter a positive initial AUM."))
    mo.stop(slippage_bps.value is None or trading_fee_bps.value is None, mo.md("Enter both costs, or use zero."))
    # mo.stop(risk_free_rate_pct.value is None, mo.md("Enter an annual risk-free rate or use zero."))

    df = all_chunks.filter(pl.col("chunk_num") == chunk_num.value)
    return (df,)


@app.cell(hide_code=True)
def _(aum, df, reporting_currency, slippage_bps, terms, trading_fee_bps):
    portfolio = Portfolio.from_backtest(
        df, terms,
        mode="vectorized" if is_sample else params["mode"],
        aum=aum.value,
        reporting_currency=reporting_currency.value,
        slippage_bps=slippage_bps.value,
        trading_fee_bps=trading_fee_bps.value,
    )
    return (portfolio,)


@app.cell(hide_code=True)
def _(portfolio, reporting_currency, split_by_product):
    is_split = len(portfolio.assets) > 1 and split_by_product.value
    # Keep portfolio.data at bar frequency. Only the metrics table and the chart by product use daily returns.
    try:
        daily_returns = (compute_returns_by_product if is_split else compute_daily_returns)(
            portfolio.settlement_pnls, portfolio.aum, reporting_currency.value,
        )
    except ValueError as _error:
        mo.stop(is_split, mo.callout(str(_error), kind="danger"))
        raise
    return daily_returns, is_split


@app.cell(hide_code=True)
def _(daily_returns, is_split):
    # REVIEW: jquantstats 0.13.2 excludes initial equity from the running peak,
    # which can understate maximum drawdown after a first-day loss. Recheck after
    # upgrading: daily returns of -50% then +10% should give an MDD of -50%.
    # https://github.com/Jebel-Quant/jquantstats/issues/1079
    # one column at a time, because each product has its own trading days
    _tables = []
    for _column in daily_returns.columns[1:]:
        _returns = daily_returns.select("date", _column).drop_nulls()
        # days with a bar per calendar year, e.g. 365 for crypto, about 261 for weekdays only
        _calendar_days = (_returns["date"].max() - _returns["date"].min()).days + 1
        _tables.append(jq.Data.from_returns(_returns).reports.metrics(
            mode="full",
            periods_per_year=365 * len(_returns) / _calendar_days,
            # rf=risk_free_rate_pct.value / 100,
        ))
    metrics = _tables[0]
    for _other in _tables[1:]:
        metrics = metrics.join(_other, on="Metric", how="left", maintain_order="left")
    if is_sample:
        # the label stays with the table when it is copied or downloaded
        _first = metrics.columns[1]
        metrics = metrics.rename({_first: f"{_first} (SAMPLE DATA)"})
    # no pages: an exported page can only show the rows of the first one
    _table = mo.ui.table(
        metrics, pagination=False, selection=None,
        # rounds only what is displayed
        format_mapping={column: "{:.2f}" for column in metrics.columns if column != "Metric"},
    )
    mo.vstack([
        _table,
        *([mo.md("Each product is measured against the whole initial AUM, over its own trading days.")]
          if is_split else []),
    ])


@app.cell(column=1, hide_code=True, expand_output=True)
def _(daily_returns, is_split, portfolio):
    # REVIEW: works around three jquantstats 0.13.2 bugs in these charts. Recheck after upgrading:
    # - drawdowns miss a loss on the first day, so the split chart starts with a day of zero returns
    #   https://github.com/Jebel-Quant/jquantstats/issues/1079
    # - the return of the 1st of a month counts towards the previous month if its time is midnight, so use noon
    # - each monthly bar is dated the 1st of the next month, so move it back a month
    _noon = pl.col("date").cast(pl.Datetime).dt.offset_by("12h")
    if is_split:
        _start = daily_returns.head(1).select(pl.col("date").dt.offset_by("-1d"), pl.exclude("date") * 0)
        # days without a bar earn zero, so every line covers the same dates
        _returns = pl.concat([_start, daily_returns]).fill_null(0).with_columns(_noon)
        _chart = jq.Data.from_returns(_returns).plots.snapshot()
        # jq puts every product name in the title and next to the buttons, too long for real products
        _chart.update_layout(
            title_text="Performance by Product",
            legend={"orientation": "h", "x": 0, "xanchor": "left", "y": -0.05, "yanchor": "top"},
        )
        _note = (
            "Each line is one product measured against the whole initial AUM. 1.00 means break-even, "
            "and the products' gains and losses add up to the total. Includes slippage and trading fees. Uses daily returns."
        )
    else:
        _chart = portfolio.plots.snapshot()
        # jq's portfolio chart has no monthly returns, so add them as a third panel, laid out as in the split chart
        _monthly = jq.Data.from_returns(daily_returns.with_columns(_noon)).plots.monthly_returns()
        _chart.add_traces([_bars.update(xaxis="x3", yaxis="y3", showlegend=False) for _bars in _monthly.data])
        _chart.update_layout(
            yaxis_domain=[0.55, 1], yaxis2_domain=[0.275, 0.5],
            yaxis3={**_monthly.layout.yaxis.to_plotly_json(), "domain": [0, 0.225], "anchor": "x3", "tickformat": ".0%"},
            xaxis3={**_chart.layout.xaxis2.to_plotly_json(), "anchor": "y3"},
            # one date range for all panels, with the dates below the last one
            xaxis_matches="x3", xaxis2={"matches": "x3", "showticklabels": False},
        )
        for _name, _costs in {"NAV": "after costs", "Tilt": "before costs", "Timing": "before costs"}.items():
            _chart.update_traces(name=f"{_name} ({_costs})", showlegend=True, selector={"name": _name})
        # the legend goes below the NAV panel, clear of the date buttons; -1 shows the full names on hover
        _chart.update_layout(
            legend={"x": 0.5, "xanchor": "center", "y": 0.545, "yanchor": "top"}, hoverlabel_namelength=-1,
        )
        _drawdowns = next(_chart.select_traces(selector={"name": "Drawdown"})).y
        _months = _monthly.data[0].y
        _lines = [("y2", "Max", max(_drawdowns), "#b91c1c", "top", "start")]
        if len(_months) > 1:
            # a line can sit at the edge of its panel, so its number goes on the side facing the middle to not be cut off
            _middle = (max(*_months, 0) + min(*_months, 0)) / 2
            _lines += [
                ("y3", _label, _value, _color, "top" if _value > _middle else "bottom", _position)
                for _label, _value, _color, _position in (
                    ("Max", max(_months), "#15803d", "start"), ("Min", min(_months), "#b91c1c", "end"),
                )
            ]
        else:
            # max and min are the same with a single month, so write the number on the bar
            _chart.update_traces(texttemplate="%{y:.2%}", textangle=0, selector={"type": "bar"})
        for _axis, _label, _value, _color, _side, _position in _lines:
            _chart.add_shape(
                type="line", xref="paper", x0=0, x1=1, yref=_axis, y0=_value, y1=_value,
                line={"dash": "dash", "color": _color, "width": 1.5},
                label={"text": f"{_label}: {_value:.2%}", "textposition": _position, "yanchor": _side, "font": {"color": _color}},
            )
        _nav_title, _drawdown_title = _chart.layout.annotations
        _nav_title.text += " (per bar)"
        _drawdown_title.update(text=f"{_drawdown_title.text} (per bar)", y=0.5)
        # last, because it replaces the annotations above with copies
        _chart.add_annotation({**_drawdown_title.to_plotly_json(), "text": "Monthly Returns", "y": 0.225})
        _note = None
    # each month's bar covers only the days with data, because plotly draws a single bar too thin to see
    _all_bars = list(_chart.select_traces(selector={"type": "bar"}))
    _days = daily_returns["date"].cast(pl.Datetime)
    for _i, _bars in enumerate(_all_bars):
        _month_end = pl.Series(_bars.x)
        _month = _month_end.dt.offset_by("-1mo")
        _bar_start = _month.clip(lower_bound=_days.min())
        _bar_end = _month_end.clip(upper_bound=_days.dt.offset_by("1d").max())
        # in milliseconds; products share the width of the month, with a small gap between months
        _width = (_bar_end - _bar_start).dt.total_milliseconds() * 0.9 / len(_all_bars)
        _offset = (_bar_start - _month).dt.total_milliseconds() + _i * _width
        _bars.update(x=_month.to_numpy(), width=_width.to_numpy(), offset=_offset.to_numpy())
    # plotly leaves room for whole months around the bars, which squeezes a short backtest
    _chart.update_xaxes(autorangeoptions={
        "clipmin": _returns["date"].min() if is_split else _days.min(),
        "clipmax": _days.dt.offset_by("1d").max(),
    })
    mo.vstack([_chart, *([mo.md(_note)] if _note else [])])


if __name__ == "__main__":
    app.run()
