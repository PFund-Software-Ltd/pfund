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
# dataset_splits = { type = "str", required = true }
# mode = { type = "str", required = true }
# datalake_path = { type = "str", required = true }
#
# # the initial values of the notebook's controls, all optional
# [tool.pfund.settings]
# split = { type = "str", description = "train, val, trainval or test. compute_metrics() needs it if several are saved, the notebook opens with the first" }
# fold = { type = "int", description = "same, if the split has several folds" }
# chunk_num = { type = "int", description = "same, if the backtest has several chunks" }
# reporting_currency = { type = "str", default = "USD", description = "currency of the results, e.g. USD, HKD or BTC" }
# aum = { type = "float", description = "initial AUM in the reporting currency, 100,000 for USD by default" }
# slippage_bps = { type = "float", default = 0.0, description = "slippage of each trade in bps" }
# trading_fee_bps = { type = "float", default = 0.0, description = "trading fee of each trade in bps" }
# split_by_product = { type = "bool", default = false, description = "show each product separately, only in the notebook" }
# top_n_periods = { type = "int", default = 5, description = "number of drawdown periods to show, only in the notebook" }
# rolling_window = { type = "int", default = 60, description = "days of the rolling charts, only in the notebook" }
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

    # by reporting currency
    DEFAULT_AUM = {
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
    # the initial values of the controls, declared in [tool.pfund.settings] in the header above
    settings = pf.hub.load_settings(__file__)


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
        # and puts the charts, from the cell with .pfund-charts on, in a second column in molab's preview, which ignores column=1
        _output = mo.Html("""
        <style>
            :is(.marimo-cell, .group\\/column):has(.pfund-sample-badge) { z-index: 20 !important; }
            @media (min-width: 1200px) {
                :has(> .notebook-preview .pfund-sample-badge) { max-width: 1900px !important; }
                .notebook-preview:has(.pfund-sample-badge) { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 16px !important; align-items: start; }
                .notebook-preview:has(.pfund-sample-badge) > * { grid-column: 1; margin-bottom: 12px; }
                .notebook-preview:has(.pfund-sample-badge) > :has(.pfund-charts) { grid-column: 2; grid-row: 1 / span 100; }
                .notebook-preview:has(.pfund-sample-badge) > :has(.pfund-charts) ~ * { grid-column: 2; }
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
            f"dataset splits `{params['dataset_splits']}`, `{params['mode']}`"
        )
    mo.Html(_column_width + _output.text)


@app.function
def compute_metrics(params: dict, settings: dict) -> dict[str, float | None]:
    """Compute the notebook's metrics table without opening the notebook, for all products combined.

    Called by template.compute_metrics().

    Args:
        params: which backtest, i.e. template.params, see [tool.pfund.parameters] in the header.
        settings: how to analyze it, i.e. template.settings, see [tool.pfund.settings] in the header.

    Returns:
        Each metric by its name in the table, in the table's units, e.g. {"Sharpe": 0.62, "Max Drawdown": -24.96}
        where the drawdown is in percent. None or nan if a metric can't be calculated, e.g. the average loss without losses.

    Raises:
        ValueError: If there is no saved backtest, the split, fold or chunk_num setting is needed or doesn't exist,
            the data covers less than two days, or the backtest lost the whole initial AUM.
    """
    splits = find_splits(params)
    if not splits:
        raise ValueError("No saved backtest found. Call strategy.save_df() first.")
    folds = splits[choose("split", list(splits), settings["split"])]
    fold = None if settings["fold"] is None else str(settings["fold"])
    all_chunks = load_df(params, folds[choose("fold", list(folds), fold)])
    chunk_num = choose("chunk_num", all_chunks["chunk_num"].unique().sort().to_list(), settings["chunk_num"])
    currency = choose("reporting_currency", list(DEFAULT_AUM), settings["reporting_currency"])
    portfolio = Portfolio.from_backtest(
        all_chunks.filter(pl.col("chunk_num") == chunk_num),
        load_pnl_terms(params),
        mode=params["mode"],
        aum=DEFAULT_AUM[currency] if settings["aum"] is None else settings["aum"],
        reporting_currency=currency,
        slippage_bps=settings["slippage_bps"],
        trading_fee_bps=settings["trading_fee_bps"],
    )
    daily_returns = compute_daily_returns(portfolio.profit.rename({"profit": "Total"}), portfolio.aum)
    if daily_returns.height < 2:
        raise ValueError("The selected data covers only one day, at least two are needed.")
    return dict(compute_metrics_table(daily_returns).iter_rows())


@app.function(hide_code=True)
def choose(name: str, options: list, value):
    """Return `value`, or the only option if it is None. Never picks one of several, e.g. train instead of val."""
    if value is None and len(options) == 1:
        return options[0]
    if value not in options:
        raise ValueError(f"Choose a {name} from {options}, got {value!r}.")
    return value


@app.function(hide_code=True)
def strategy_path(params) -> Path:
    return (
        Path(params["datalake_path"]) / params["engine"] / "runs" / "BACKTEST"
        / params["project"] / params["run"] / "strategies" / params["strategy"]
    )


@app.function(hide_code=True)
def connect_datalake(params):
    """Open the DuckLake holding the strategy's backtest dfs, one table per dataset split. Close it after use."""
    import duckdb

    path = strategy_path(params) / "trading_df"
    conn = duckdb.connect()
    conn.execute("SET TimeZone = 'UTC'")
    conn.execute(
        "ATTACH ? AS lake (DATA_PATH ?, READ_ONLY)",
        [f"ducklake:sqlite:{path}/pfeed.db", f"{path}/data/"],
    )
    conn.execute(f'USE lake."BACKTEST__{params["project"]}__{params["run"]}"')
    return conn


@app.function(hide_code=True)
def find_splits(params) -> dict[str, dict[str, str]]:
    """The tables saved by strategy.save_df(), as {split: {fold: table}}, e.g. {"val": {"0": "strategies__..."}}.

    The fold is "" for a split without folds, e.g. {"test": {"": "strategies__..."}}.

    Saving a split replaces only its own table, so the others can be left from before the strategy was changed.
    Only the splits made the same way as the last saved one are returned: same code, setup, data range and
    dataset splits, as recorded in the metadata table next to each of them.
    """
    import datetime
    import json

    from pfund._pfeed_source.component.data_handler import PFundComponentDataHandler

    if not (strategy_path(params) / "trading_df" / "pfeed.db").exists():
        return {}
    # e.g. "strategies__my_strategy__split_721_1d__val__vectorized__metadata"
    split_dir = PFundComponentDataHandler.sanitize_table_name(f"split={params['dataset_splits']}")
    prefix, suffix = f"strategies__{params['strategy']}__{split_dir}__", f"__{params['mode']}__metadata"
    splits = []
    with connect_datalake(params) as conn:
        for (table,) in conn.sql("SELECT table_name FROM duckdb_tables() WHERE database_name = 'lake'").fetchall():
            if not (table.startswith(prefix) and table.endswith(suffix)):
                continue
            ((metadata,),) = conn.sql(f'SELECT pfeed_metadata FROM "{table}"').fetchall()
            metadata = json.loads(metadata)
            selection = metadata["data_selection"]
            part, fold = selection.pop("part"), selection.pop("fold")
            splits.append({
                "part": part,
                # only cross-validation has folds in its table names
                "fold": str(fold) if "__fold_" in table.removeprefix(prefix) else "",
                "table": table.removesuffix("__metadata"),
                "order": (["train", "val", "trainval", "test"].index(part), fold or 0),
                "saved_at": datetime.datetime.fromisoformat(metadata["created_at"]),
                "made_by": (metadata["source_sha256"], metadata["component_sha256"], selection),
            })
    if not splits:
        return {}
    last_saved = max(splits, key=lambda split: split["saved_at"])
    tables = {}
    for split in sorted(splits, key=lambda split: split["order"]):
        if split["made_by"] == last_saved["made_by"]:
            tables.setdefault(split["part"], {})[split["fold"]] = split["table"]
    return tables


@app.function(hide_code=True)
def load_df(params, table: str) -> pl.DataFrame:
    """Read the backtest df of a dataset split, see find_splits() for its table."""
    with connect_datalake(params) as conn:
        return conn.sql(f'SELECT * FROM "{table}" ORDER BY chunk_num, date, product').pl()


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
def to_pnl_price(price, inverse_future: bool):
    """The price whose changes are the PnL of one contract, before the multiplier: -1 / price for an inverse future."""
    return -1 / price if inverse_future else price


@app.function(hide_code=True)
def apply_slippage(price, side, slippage: float):
    """Raise the price of a buy (side = 1) and lower the price of a sell (side = -1), also when the price is negative."""
    return price + side * price.abs() * slippage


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
        df: the event-driven backtest df, its rows in any order. A row without a trade has a trade_size of 0.
        terms: the contract terms of each product. Inverse futures are averaged in 1 / price.
        slippage: as a fraction, e.g. 0.0005 for 5 bps.
        fee_rate: as a fraction, e.g. 0.0005 for 5 bps.

    Returns:
        One row per (date, product, resolution).

    Raises:
        ValueError: If a trade has no price, a trade_id repeats, or a bar's rows disagree on close or position.
    """
    size, price = pl.col("trade_size"), pl.col("trade_price")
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

        sides = {"buy": size > 0, "sell": size < 0}
        bars = group.group_by(key).agg(
            pl.col("close", "position").first(),
            *(size.abs().filter(on).sum().alias(f"{side}_size") for side, on in sides.items()),
            # inverse contracts are averaged in 1 / price; a single trade keeps its exact price
            *(
                pl.when(on.sum() == 1).then(price.filter(on).first())
                .otherwise(to_pnl_price(
                    (size.abs() * to_pnl_price(price, inverse)).filter(on).sum() / size.abs().filter(on).sum(), inverse,
                ))
                .alias(f"{side}_price")
                for side, on in sides.items()
            ),
        )
        buy, sell = pl.col("buy_price"), pl.col("sell_price")
        total = pl.col("buy_size") + pl.col("sell_size")
        net = pl.col("buy_size") - pl.col("sell_size")
        # e.g. 0.1 + 0.2 - 0.3 isn't exactly 0
        net = pl.when(net.abs() <= 1e-9 * total).then(0.0).otherwise(net)
        round_trip = pl.min_horizontal("buy_size", "sell_size")

        gross = round_trip * (to_pnl_price(sell, inverse) - to_pnl_price(buy, inverse))
        paid_buy = to_pnl_price(apply_slippage(buy, 1, slippage), inverse)
        paid_sell = to_pnl_price(apply_slippage(sell, -1, slippage), inverse)
        fees = round_trip * (paid_buy.abs() + paid_sell.abs()) * fee_rate
        cost = gross - round_trip * (paid_sell - paid_buy) + fees
        merged.append(bars.select(
            *key, "close", "position",
            pl.when(net > 0).then(buy).when(net < 0).then(sell).alias("trade_price"),
            net.alias("trade_size"),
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

        # pfund leaves the position empty when the pair was never backtested.
        if sub_df["position"].fill_nan(None).is_null().all() and (sub_df["trade_size"] == 0).all():
            continue

        if product not in terms:
            raise ValueError(f"Missing contract terms for {product}.")
        contract = terms[product]
        position = pl.col("position")
        previous_position = position.shift(1, fill_value=0)
        size, price = pl.col("trade_size"), pl.col("trade_price")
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
            "date", "close", "position", "trade_price", "trade_size", "round_trip_pnl", "round_trip_cost",
        )
    if not groups:
        raise ValueError("No backtested products found.")
    return groups


@app.function(hide_code=True)
def compute_daily_returns(profits: pl.DataFrame, aum: float) -> pl.DataFrame:
    """Turn the PnL of each bar into daily returns, one column per column of `profits`. Null on days without a bar.

    Args:
        profits: "date", "Total" and, when split by product, one column per product.
        aum: the initial AUM. Each product is measured against all of it, as if it were the only one traded,
            so the products' cumulative returns add up to the total's.
    """
    pnl = pl.exclude("date")
    # days without a bar stay null, e.g. weekends, or before a product's first bar
    daily = (
        profits.group_by(pl.col("date").dt.date())
        .agg(pl.when(pnl.count() > 0).then(pnl.sum()))
        .sort("date")
    )
    equity = pnl.fill_null(0).cum_sum() + aum
    is_depleted = daily.select((equity <= 0).any())
    for product in is_depleted.columns:
        # the total can survive a loss that wipes out one product's own equity; from_backtest() checks the total
        if product != "Total" and is_depleted[product].item():
            raise AccountDepletedError(
                f"{product} alone lost more than the initial AUM, so its returns can't be calculated."
            )
    # Keep daily returns contiguous so splitting the first row off doesn't change sums.
    return daily.select("date", pnl / equity.shift(1, fill_value=aum)).rechunk()


@app.function(hide_code=True)
def count_days_per_year(dates: pl.Series) -> float:
    """Days with a bar per calendar year, e.g. 365 for crypto, about 261 for weekdays only."""
    return 365 * len(dates) / ((dates.max() - dates.min()).days + 1)


@app.function(hide_code=True)
def compute_metrics_table(returns: pl.DataFrame) -> pl.DataFrame:
    """All metrics of one column of daily returns, as a table with the columns "Metric" and the returns' name."""
    # REVIEW: jquantstats 0.13.2 excludes initial equity from the running peak,
    # which can understate maximum drawdown after a first-day loss. Recheck after
    # upgrading: daily returns of -50% then +10% should give an MDD of -50%.
    # https://github.com/Jebel-Quant/jquantstats/issues/1079
    return jq.Data.from_returns(returns).reports.metrics(
        mode="full",
        periods_per_year=count_days_per_year(returns["date"]),
        # rf=risk_free_rate_pct.value / 100,
    )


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
class AccountDepletedError(ValueError):
    """The backtest lost the whole initial AUM. A valid result, but returns can't be calculated from there."""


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
        # a row without a trade has a null or nan size
        df = df.with_columns(pl.col("trade_size").fill_nan(0).fill_null(0))
        if mode == "vectorized":
            # already one row per bar, with at most one trade
            df = df.with_columns(round_trip_pnl=pl.lit(0.0), round_trip_cost=pl.lit(0.0))
        else:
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
            raise AccountDepletedError(
                f"Portfolio equity closed at {balance} {reporting_currency} on {timestamp}. "
                "Losses exhausted the initial AUM. Subsequent returns require positive equity. "
                "Increase the initial AUM, lower the slippage or trading fee, "
                "or rerun the backtest with smaller positions."
            )
        return portfolio

    @cached_property
    def profits(self) -> pl.DataFrame:
        """PnL of each product on its own bars, converted at the day's FX rate. Null where it has no bar, zero for jq.

        Tilt and timing use the same execution prices, without slippage and fees.
        """
        ctx = self.context
        slippage, fee_rate = (ctx.slippage, ctx.fee_rate) if self.actual else (0.0, 0.0)
        profits = self.prices.select("date")
        for product, bars in ctx.bars.items():
            contract = ctx.terms[product]
            if self.actual:
                position = bars["position"]
            else:
                # Recompute quantities from jq's transformed cash exposures.
                position = bars.select("date").join(
                    self.units.select("date", product), on="date", how="left", maintain_order="left",
                )[product].fill_null(0)

            size = bars["trade_size"]
            fill_price = apply_slippage(bars["trade_price"], size.sign(), slippage)
            close = to_pnl_price(bars["close"], contract.inverse_future)
            jq_price = close.zip_with(size == 0, to_pnl_price(fill_price, contract.inverse_future))

            # Reverse the previous bar's valuation adjustment to avoid double-counting.
            raw = position.shift(1, fill_value=0) * jq_price.diff().fill_null(0)
            adjustment = position * (close - jq_price)
            pnl = raw + adjustment - adjustment.shift(1, fill_value=0) - (size * jq_price).abs() * fee_rate
            if self.actual:
                pnl = pnl + bars["round_trip_pnl"] - bars["round_trip_cost"]
            elif self.round_trips:
                pnl = pnl + bars["round_trip_pnl"]
            profits = profits.join(
                bars.select("date", (contract.multiplier * pnl).alias(product)),
                on="date", how="left", maintain_order="left",
            ).with_columns(pl.col(product) * ctx.fx[product])
        return profits

    @property
    def timing(self):
        return replace(super().timing, round_trips=True)

    def lag(self, n):
        raise NotImplementedError("Simulate execution delays in the pfund backtest.")

    @cached_property
    def shared_closes(self) -> pl.DataFrame:
        """Closing prices on the bars every product has."""
        closes = pl.concat([
            bars.select("date", pl.lit(product).alias("product"), "close")
            for product, bars in self.context.bars.items()
        ])
        return closes.pivot(on="product", index="date", values="close").sort("date").drop_nulls()

    def correlation(self, frame=None, name="portfolio"):
        """Correlate the products' price changes, for jq's heatmap.

        Ignores the `prices` jq passes in: they are 1/price for an inverse contract, which flips the sign, and
        repeat the last price when a bar is missing, which pulls the correlation towards zero.
        """
        return self.shared_closes.select(pl.col(self.assets).pct_change()).drop_nulls().corr()

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("This jq calculation has not been verified for pfund backtests.")

    smoothed_holding = truncate = _unsupported
    turnover_summary = cost_adjusted_returns = trading_cost_impact = deduct_management_fee = _unsupported
    turnover = turnover_weekly = trades_units = trades_currency = property(_unsupported)
    position_delta_costs = net_cost_nav = property(_unsupported)


@app.function(hide_code=True)
def tighten_margins(chart, height: int | None = None):
    """Shrink the wide margins of a jq chart, which leave big gaps between charts. The plot itself keeps its size.

    Args:
        height: of the whole chart, to also resize the plot.
    """
    # the date buttons sit between the title and the plot
    top, bottom = 80 if chart.layout.xaxis.rangeselector.buttons else 60, 40
    # plotly's default margins are 100 at the top and 80 at the bottom
    height = height or chart.layout.height - (100 - top) - (80 - bottom)
    return chart.update_layout(
        height=height, margin={"t": top, "b": bottom},
        # below the plot: jq puts it at the top, where it would now cover the title
        legend={"x": 0, "xanchor": "left", "yref": "container", "y": 0, "yanchor": "bottom"},
    )


@app.function(hide_code=True)
def add_panel(chart, figure, number: int, title: str) -> None:
    """Add a jq chart to the dashboard as another panel, with the same dates. See finish_dashboard() for its position."""
    # legendgroup: clicking a product in the legend hides it in every panel
    chart.add_traces([
        bars.update(xaxis=f"x{number}", yaxis=f"y{number}", showlegend=False, legendgroup=bars.name)
        for bars in figure.data
    ])
    chart.update_layout({
        f"xaxis{number}": {**chart.layout.xaxis2.to_plotly_json(), "anchor": f"y{number}"},
        f"yaxis{number}": {**figure.layout.yaxis.to_plotly_json(), "anchor": f"x{number}"},
    })
    chart.add_annotation({**chart.layout.annotations[0].to_plotly_json(), "text": title})


@app.function(hide_code=True)
def fix_monthly_bars(chart, data) -> None:
    """Move jq's monthly return bars to their own month and make them visible in a short backtest."""
    # REVIEW: jquantstats 0.13.2 dates each monthly bar the 1st of the next month, so move it back a month.
    # Each month's bar covers only the days with data, because plotly draws a single bar too thin to see.
    all_bars = list(chart.select_traces(selector={"type": "bar", "xaxis": "x3"}))
    days = data.index["date"].dt.truncate("1d")
    for i, bars in enumerate(all_bars):
        month_end = pl.Series(bars.x)
        month = month_end.dt.offset_by("-1mo")
        bar_start = month.clip(lower_bound=days.min())
        bar_end = month_end.clip(upper_bound=days.dt.offset_by("1d").max())
        # in milliseconds; products share the width of the month, with a small gap between months
        width = (bar_end - bar_start).dt.total_milliseconds() * 0.9 / len(all_bars)
        offset = (bar_start - month).dt.total_milliseconds() + i * width
        bars.update(x=month.to_numpy(), width=width.to_numpy(), offset=offset.to_numpy())
    # plotly leaves room for whole months around the bars, which squeezes a short backtest
    chart.update_xaxes(autorangeoptions={
        "clipmin": days.min(),
        "clipmax": days.dt.offset_by("1d").max(),
    })


@app.function(hide_code=True)
def finish_dashboard(chart, data) -> None:
    """Add the daily returns to a dashboard with panels 1 to 3, and place the panels with the dates below the last one."""
    add_panel(chart, data.plots.daily_returns(), 4, "Daily Returns")
    fix_monthly_bars(chart, data)
    chart.update_layout(height=1440, margin_b=40)
    # from top to bottom, by panel number: 1 = NAV or cumulative returns, 2 = drawdown, 4 = daily returns, 3 = monthly returns
    for number, domain in {1: [0.648, 1], 2: [0.432, 0.608], 4: [0.216, 0.392], 3: [0, 0.176]}.items():
        chart.layout[f"yaxis{number}"].domain = domain
        chart.layout.annotations[number - 1].y = domain[1]
        chart.layout[f"xaxis{number}"].update(
            matches=None if number == 3 else "x3", showticklabels=number == 3,
        )


@app.function(hide_code=True)
def stack_charts(charts):
    """Combine jq line charts with the same dates into one, as panels from top to bottom.

    They share one date axis, so they zoom together and hovering shows the values of all panels.
    Only the first chart's shapes are kept, e.g. the zero line of the rolling Sharpe.
    """
    gap = 0.1
    size = (1 - gap * (len(charts) - 1)) / len(charts)
    stacked = charts[0]
    titles = [chart.layout.title.text for chart in charts]
    has_legend = len(stacked.data) > 1
    for number, chart in enumerate(charts, start=1):
        # the products are the same in every panel, so one legend is enough, and it hides a product in all panels
        chart.for_each_trace(lambda line: line.update(legendgroup=line.name))
        if number > 1:
            stacked.add_traces([line.update(yaxis=f"y{number}", showlegend=False) for line in chart.data])
        top = 1 - (number - 1) * (size + gap)
        stacked.update_layout({
            f"yaxis{number}": {**chart.layout.yaxis.to_plotly_json(), "domain": [max(top - size, 0), top], "anchor": "x"},
        })
        stacked.add_annotation(
            text=titles[number - 1], font_size=16, showarrow=False,
            xref="paper", x=0.5, xanchor="center", yref="paper", y=top, yanchor="bottom",
        )
    stacked.update_layout(
        title_text="", height=100 + 270 * len(charts), margin={"t": 60, "b": 40},
        xaxis_anchor=f"y{len(charts)}", hoversubplots="axis", showlegend=has_legend,
        legend={"x": 0, "xanchor": "left", "y": -0.08, "yanchor": "top"},
    )
    return stacked


@app.function(hide_code=True)
def plot_dashboard(portfolio, data):
    """All products combined: NAV and drawdowns per bar, daily and monthly returns."""
    chart = portfolio.plots.snapshot()
    monthly = data.plots.monthly_returns()
    # jq's portfolio chart has no monthly returns, unlike its chart by product
    add_panel(chart, monthly, 3, "Monthly Returns")
    # whole percents, as in the chart by product
    chart.update_layout(yaxis3_tickformat=".0%")
    finish_dashboard(chart, data)
    for name, costs in {"NAV": "after costs", "Tilt": "before costs", "Timing": "before costs"}.items():
        chart.update_traces(name=f"{name} ({costs})", showlegend=True, selector={"name": name})
    # the legend goes below the NAV panel, clear of the date buttons; -1 shows the full names on hover
    # traceorder: the legendgroup set in add_panel() would stack the names over the drawdown title
    # yaxis_domain: a slightly shorter NAV panel, to make room for the legend above the drawdown title
    chart.update_layout(
        yaxis_domain=[0.664, 1],
        legend={"x": 0.5, "xanchor": "center", "y": 0.661, "yanchor": "top", "traceorder": "normal"},
        hoverlabel_namelength=-1,
    )
    drawdowns = next(chart.select_traces(selector={"name": "Drawdown"})).y
    months = monthly.data[0].y
    lines = [("y2", "Max", max(drawdowns), "#b91c1c", "top", "start")]
    if len(months) > 1:
        # a line can sit at the edge of its panel, so its number goes on the side facing the middle to not be cut off
        middle = (max(*months, 0) + min(*months, 0)) / 2
        lines += [
            ("y3", label, value, color, "top" if value > middle else "bottom", position)
            for label, value, color, position in (
                ("Max", max(months), "#15803d", "start"), ("Min", min(months), "#b91c1c", "end"),
            )
        ]
    else:
        # max and min are the same with a single month, so write the number on the bar
        chart.update_traces(texttemplate="%{y:.2%}", textangle=0, selector={"type": "bar", "xaxis": "x3"})
    for axis, label, value, color, side, position in lines:
        chart.add_shape(
            type="line", xref="paper", x0=0, x1=1, yref=axis, y0=value, y1=value,
            line={"dash": "dash", "color": color, "width": 1.5},
            label={"text": f"{label}: {value:.2%}", "textposition": position, "yanchor": side, "font": {"color": color}},
        )
    # NAV and drawdown; the other panels are daily or monthly
    for title in chart.layout.annotations[:2]:
        title.text += " (per bar)"
    return chart


@app.function(hide_code=True)
def plot_dashboard_by_product(data):
    """One line per product: cumulative returns, drawdowns, daily and monthly returns, all from daily returns."""
    chart = data.plots.snapshot()
    finish_dashboard(chart, data)
    # jq puts every product name in the title and next to the buttons, too long for real products
    chart.update_layout(
        title_text="Performance by Product",
        legend={"orientation": "h", "x": 0, "xanchor": "left", "y": -0.04, "yanchor": "top"},
    )
    return chart


@app.function(hide_code=True)
def place_in_row(*items):
    """Show controls and their labels next to each other, from the left."""
    return mo.hstack(items, justify="start", align="center")


@app.cell(hide_code=True)
def _():
    # the sample is a backtest without dataset splits, i.e. all of it is the training set
    _splits = {"train": {"": ""}} if is_sample else find_splits(params)
    mo.stop(not _splits, mo.callout("No saved backtest found. Call strategy.save_df() first.", kind="danger"))
    _split = choose("split", list(_splits), settings["split"] or next(iter(_splits)))
    _folds = _splits[_split]
    _fold = next(iter(_folds)) if settings["fold"] is None else str(settings["fold"])
    # the fold and chunk settings only apply to the table the notebook opens with, not to the ones selected later
    opening_table = _folds[choose("fold", list(_folds), _fold)]
    # shown even if there is only one, to tell which one is on the page
    dataset_split = mo.ui.dropdown(
        _splits, value=_split, allow_select_none=False, label="**Dataset split**",
    )
    return dataset_split, opening_table


@app.cell(hide_code=True)
def _(dataset_split, opening_table):
    _folds = dataset_split.value
    _fold = next((name for name, table in _folds.items() if table == opening_table), next(iter(_folds)))
    fold = mo.ui.dropdown(_folds, value=_fold, allow_select_none=False, label="**Fold**")
    show_fold = "" not in _folds
    return fold, show_fold


@app.cell(hide_code=True)
def _(fold, opening_table):
    # In its own cell: next to the other controls, changing the split or fold would reset them to their defaults.
    if is_sample:
        all_chunks, terms = load_sample(cast("str | None", cli_args.get("sample")))
    else:
        all_chunks, terms = load_df(params, fold.value), load_pnl_terms(params)
    _chunks = all_chunks["chunk_num"].unique().sort().to_list()
    mo.stop(not _chunks or None in _chunks, mo.md("Expected backtest rows with chunk numbers."))
    _chunk = _chunks[0]
    if settings["chunk_num"] is not None and fold.value == opening_table:
        _chunk = choose("chunk_num", _chunks, settings["chunk_num"])
    chunk_num = mo.ui.dropdown(
        {str(n): n for n in _chunks},
        value=str(_chunk),
        allow_select_none=False,
        label=(
            'Chunk number <span title="The chunk number identifies which independently tested date range to analyze. '
            'Each chunk starts with the initial AUM and no open positions.">ⓘ</span>'
        ),
    )
    show_chunk = _chunks != [0]
    return all_chunks, chunk_num, show_chunk, terms


@app.cell(hide_code=True)
def _(all_chunks, chunk_num):
    df = all_chunks.filter(pl.col("chunk_num") == chunk_num.value)
    # nothing to split with one product; products never backtested have no positions
    show_split = df.filter(pl.col("position").fill_nan(None).is_not_null())["product"].n_unique() > 1
    return df, show_split


@app.cell(hide_code=True)
def _(show_split, split_by_product):
    # in its own cell, so the switch doesn't recompute the portfolio
    is_split = show_split and split_by_product.value
    return (is_split,)


@app.cell(hide_code=True)
def _():
    reporting_currency = mo.ui.dropdown(
        list(DEFAULT_AUM),
        value=choose("reporting_currency", list(DEFAULT_AUM), settings["reporting_currency"]),
        allow_select_none=False, label="**Reporting currency**",
    )
    slippage_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=settings["slippage_bps"], debounce=True, full_width=True,
    )
    trading_fee_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=settings["trading_fee_bps"], debounce=True, full_width=True,
    )
    split_by_product = mo.ui.switch(value=settings["split_by_product"], label="**Split by product**")
    # shown above the drawdown periods chart
    top_n_periods = mo.ui.number(start=1, step=1, value=settings["top_n_periods"], debounce=True, full_width=True)
    # shown above the rolling charts
    rolling_window = mo.ui.number(start=2, step=1, value=settings["rolling_window"], debounce=True, full_width=True)
    # REVIEW: Re-enable this control and the report's rf argument once jquantstats
    # fixes reports.metrics(), which accepts rf but ignores it for Sharpe and Sortino.
    # https://github.com/Jebel-Quant/jquantstats/issues/1080
    # risk_free_rate_pct = mo.ui.number(
    #     start=-99.99, step=0.01, value=5, debounce=True, full_width=True,
    # )
    return (
        reporting_currency,
        rolling_window,
        slippage_bps,
        split_by_product,
        top_n_periods,
        trading_fee_bps,
    )


@app.cell(hide_code=True)
def _(reporting_currency):
    # In its own cell: next to the other controls, changing any of them would reset the AUM to its default.
    _aum = DEFAULT_AUM[reporting_currency.value]
    if settings["aum"] is not None and reporting_currency.value == settings["reporting_currency"]:
        _aum = settings["aum"]
    aum = mo.ui.number(
        start=0, step=0.00000001, value=_aum,
        debounce=True, full_width=True,
    )
    return (aum,)


@app.cell(hide_code=True)
def _(
    aum,
    chunk_num,
    dataset_split,
    fold,
    reporting_currency,
    show_chunk,
    show_fold,
    show_split,
    slippage_bps,
    split_by_product,
    trading_fee_bps,
):
    mo.vstack([
        place_in_row(dataset_split, *([fold] if show_fold else []), *([chunk_num] if show_chunk else [])),
        place_in_row(reporting_currency, mo.md("**Initial AUM**"), aum.style(width="8rem")),
        place_in_row(
            mo.md("**Slippage (bps)**"), slippage_bps.style(width="6rem"),
            mo.md("**Trading fee (bps)**"), trading_fee_bps.style(width="6rem"),
        ),
        # place_in_row(mo.md("**Risk-free rate (%/year)**"), risk_free_rate_pct.style(width="6rem")),
        *([split_by_product] if show_split else []),
    ])


@app.cell(hide_code=True)
def _(aum, is_split, reporting_currency, show_split):
    _amount = f"{aum.value:,.8f}".rstrip("0").rstrip(".") if aum.value is not None else "—"
    _split = "" if not show_split else (
        "- The metrics and charts are **split by product**.\n" if is_split
        else "- The metrics and charts show **all products combined**.\n"
    )
    # the split drawdown chart uses daily returns, like the metrics table
    _drawdown = "" if is_split else (
        " With bars shorter than a day, their max drawdown can therefore be smaller than the one in the drawdown chart."
    )
    # the split chart has no tilt and timing lines
    _tilt_timing = "" if is_split else (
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
        "- Charts marked **(per bar)** follow your data’s resolution. The metrics table and the other charts use one "
        f"return per day.{_drawdown}\n"
        f"{_tilt_timing}"
        # "- Enter 5 for a 5% annual risk-free rate. Sharpe and Sortino use this rate. PnL stays unchanged."
    )


@app.cell(hide_code=True)
def _(aum, df, reporting_currency, slippage_bps, terms, trading_fee_bps):
    mo.stop(aum.value is None or aum.value <= 0, mo.md("Enter a positive initial AUM."))
    mo.stop(slippage_bps.value is None or trading_fee_bps.value is None, mo.md("Enter both costs, or use zero."))
    # mo.stop(risk_free_rate_pct.value is None, mo.md("Enter an annual risk-free rate or use zero."))
    try:
        portfolio = Portfolio.from_backtest(
            df, terms,
            mode="vectorized" if is_sample else params["mode"],
            aum=aum.value,
            reporting_currency=reporting_currency.value,
            slippage_bps=slippage_bps.value,
            trading_fee_bps=trading_fee_bps.value,
        )
    except AccountDepletedError as _error:
        mo.stop(True, mo.callout(str(_error), kind="danger"))
    return (portfolio,)


@app.cell(hide_code=True)
def _(is_split, portfolio):
    # Keep portfolio.data at bar frequency. The metrics table and every chart not marked (per bar) use daily returns.
    _profits = portfolio.profit.rename({"profit": "Total"})
    if is_split:
        _profits = _profits.join(portfolio.profits, on="date", maintain_order="left")
    try:
        daily_returns = compute_daily_returns(_profits, portfolio.aum)
    except AccountDepletedError as _error:
        mo.stop(True, mo.callout(str(_error), kind="danger"))
    mo.stop(
        daily_returns.height < 2,
        mo.callout("The selected data covers only one day, at least two are needed.", kind="danger"),
    )
    # Shared by all charts of daily returns. Every fix these charts need is made here, once:
    # - days without a bar, e.g. weekends, earn zero, because some jq charts fail or draw nothing on nulls
    # - dates are at noon, because jq counts midnight on the 1st towards the previous month
    # REVIEW: recheck both after upgrading jquantstats 0.13.2
    data = jq.Data.from_returns(
        daily_returns.fill_null(0).with_columns(pl.col("date").cast(pl.Datetime).dt.offset_by("12h"))
    )
    return daily_returns, data


@app.cell(hide_code=True)
def _(daily_returns, is_split):
    # one column at a time, because each product has its own trading days
    _tables, _too_short = [], []
    for _column in daily_returns.columns[1:]:
        _returns = daily_returns.select("date", _column).drop_nulls()
        if len(_returns) < 2:
            _too_short.append(_column)
            continue
        _tables.append(compute_metrics_table(_returns))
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
        *([mo.md(f"No metrics for {', '.join(_too_short)}: only one trading day, at least two are needed.")]
          if _too_short else []),
    ])


@app.cell(column=1, hide_code=True, expand_output=True)
def _(data, is_split, portfolio):
    if is_split:
        _outputs = [plot_dashboard_by_product(data), mo.md(
            "Each line is one product measured against the whole initial AUM. 1.00 means break-even, "
            "and the products' gains and losses add up to the total. Includes slippage and trading fees. Uses daily returns."
        )]
    else:
        _outputs = [plot_dashboard(portfolio, data)]
    # jq draws one column per chart
    _outputs += [tighten_margins(data.plots.monthly_heatmap(asset=_column)) for _column in data.returns.columns]
    # marks the first cell of charts for the css of the sample page
    mo.Html(f'<div class="pfund-charts">{mo.vstack(_outputs).text}</div>')


@app.cell(hide_code=True)
def _(data, top_n_periods):
    _n = top_n_periods.value
    _input = place_in_row(mo.md("**Drawdown periods**"), top_n_periods.style(width="6rem"))
    if _n is None:
        _outputs = [_input, mo.md("Enter how many drawdown periods to show.")]
    else:
        # jq draws one column per chart
        _charts = [
            data.plots.drawdowns_periods(n=_n, title=f"Top {_n} Drawdown Periods", asset=_column)
            for _column in data.returns.columns
        ]
        # each shaded area is a drawdown period, so without any there is nothing to show
        _charts = [tighten_margins(_chart) for _chart in _charts if _chart.layout.shapes]
        _outputs = [_input, *_charts] if _charts else []
    mo.vstack([*_outputs, tighten_margins(data.plots.histogram(title="Daily Returns Distribution"))])


@app.cell(hide_code=True)
def _(data, is_split, portfolio):
    # a single year has nothing to compare with
    mo.stop(data.index["date"].dt.year().n_unique() < 2)
    _charts = [data.plots.yearly_returns(title="Annual Returns")]
    # jq can't split it by product
    if not is_split:
        _charts.append(portfolio.plots.annual_sharpe_plot().update_layout(
            title_text="Annual Sharpe Ratio (per bar)", yaxis_hoverformat=".2f",
        ))
    # one bar per year, so they are small and side by side; dtick=1: whole years only on the axis
    mo.hstack([
        tighten_margins(_chart, height=350).update_layout(xaxis={"dtick": 1, "title": None}) for _chart in _charts
    ], widths="equal")


@app.cell(hide_code=True)
def _(daily_returns, data, rolling_window):
    # in its own cell, so changing the window redraws only the rolling charts
    _window, _dates = rolling_window.value, daily_returns["date"]
    # too short for the window the notebook opens with: hide the input too. Doesn't compare with _window,
    # or typing too large a window would hide the input as well
    mo.stop(len(_dates) <= settings["rolling_window"])
    if _window is None or _window > len(_dates):
        _output = mo.md(f"Enter a window of up to {len(_dates)} days, the length of this backtest.")
    else:
        _options = {"rolling_period": _window, "periods_per_year": count_days_per_year(_dates)}
        _output = stack_charts([
            data.plots.rolling_sharpe(**_options, title=f"Rolling Sharpe Ratio ({_window} days)"),
            data.plots.rolling_volatility(**_options, title=f"Rolling Volatility ({_window} days)"),
        ])
    mo.vstack([
        place_in_row(mo.md("**Rolling window (days)**"), rolling_window.style(width="6rem")),
        _output,
    ])


@app.cell(hide_code=True)
def _(portfolio):
    # a correlation from only a few bars is mostly noise
    mo.stop(len(portfolio.assets) < 2 or len(portfolio.shared_closes) < 30)
    tighten_margins(portfolio.plots.correlation_heatmap(title="Price Correlation (per bar)"))


if __name__ == "__main__":
    app.run()
