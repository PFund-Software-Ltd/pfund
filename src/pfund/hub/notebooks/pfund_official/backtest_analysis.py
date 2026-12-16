# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo==0.26.1",
#     "pfund",
#     "pfeed",
#     "pfund-kit",
#     "pfund-plot",
#     "pfund-blocks",
#     "jquantstats==0.13.2",
#     "polars==2.2.0",
#     "duckdb==2.0.1",
#     # TEMP for comparison only
#     "backtesting==0.6.6",
#     "vectorbt==1.2.2",
# ]
#
# [tool.uv.sources]
# pfund = { path = "/Users/stephenyau/pfund.ai/pfund", editable = true }
# pfeed = { path = "/Users/stephenyau/pfund.ai/pfeed", editable = true }
# pfund-kit = { path = "/Users/stephenyau/pfund.ai/pfund-kit", editable = true }
# pfund-plot = { path = "/Users/stephenyau/pfund.ai/pfund-plot", editable = true }
# pfund-blocks = { path = "/Users/stephenyau/pfund.ai/pfund-blocks", editable = true }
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
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="columns")

with app.setup:
    from pathlib import Path
    from typing import NamedTuple

    import marimo as mo
    import jquantstats as jq
    import polars as pl
    import pfund as pf

    # parameters passed by pf.analyze(), declared in [tool.pfund.parameters] in the header above;
    # empty when the notebook is imported instead of run by marimo
    params = pf.hub.load_params(__file__)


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
def compute_product_pnl(
    df: pl.DataFrame, terms: dict[str, PnlTerms], *,
    slippage_bps: float = 0, trading_fee_bps: float = 0,
) -> pl.DataFrame:
    """Return per-bar settlement PnL after additional slippage and fees on each fill."""
    if not 0 <= slippage_bps < 10_000 or not 0 <= trading_fee_bps < 10_000:
        raise ValueError("Slippage and trading fee must each be between 0 and 10,000 bps (exclusive upper bound).")
    slippage = slippage_bps / 10_000
    fee_rate = trading_fee_bps / 10_000
    product_pnls = []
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
            (position - previous_position).is_close(size).all(),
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

        # Keep the recorded fills and quantities, paying more on buys and receiving less on sells.
        price = price + size.sign() * price.abs() * slippage

        # Inverse futures earn multiplier * (1/entry - 1/exit) per long contract.
        # Inverse options already quote their premiums in the settlement currency.
        if contract.inverse_future:
            if sub_df.select(((close <= 0) | ((size != 0) & (price <= 0))).any()).item():
                raise ValueError(f"Inverse contract {product} requires positive closes and fill prices.")
            close = -1.0 / close
            price = -1.0 / price

        holding_pnl = previous_position * close.diff().fill_null(0)
        fill_pnl = pl.when(size != 0).then(size * (close - price)).otherwise(0)
        # After the inverse transform, abs(price) is settlement units per unit of face value.
        fee = pl.when(size != 0).then((size * price).abs() * fee_rate).otherwise(0)
        pnl = contract.multiplier * (holding_pnl + fill_pnl - fee)
        product_pnls.append(
            sub_df.select(
                "date", "product", "resolution",
                pl.lit(contract.settlement_currency).alias("pnl_currency"),
                pnl.alias("pnl"),
            )
        )

    if not product_pnls:
        raise ValueError("No backtested products found.")

    return pl.concat(product_pnls)


@app.function(hide_code=True)
def compute_daily_returns(
    df_pnl_per_product: pl.DataFrame, aum: float, reporting_currency: str = "USD"
) -> pl.DataFrame:
    """Convert each day's net PnL at daily rates, retaining proceeds in the reporting currency."""
    from pfund_kit.utils.fx import get_fx_rates

    daily = (
        df_pnl_per_product.group_by(pl.col("date").dt.date(), "pnl_currency")
        .agg(pl.col("pnl").sum())
    )
    converted = []
    for (currency,), group in daily.partition_by("pnl_currency", as_dict=True).items():
        rates = get_fx_rates(currency, reporting_currency, group["date"].min(), group["date"].max())
        converted.append(group.select(
            "date", (pl.col("pnl") * pl.col("date").replace_strict(rates)).alias("pnl")
        ))
    daily = pl.concat(converted).group_by("date").agg(pl.col("pnl").sum()).sort("date")
    opening_equity = aum + daily["pnl"].cum_sum().shift(1, fill_value=0)
    if opening_equity.min() <= 0:
        raise ValueError("Daily returns require positive opening equity.")
    return daily.select("date", (pl.col("pnl") / opening_equity).alias("returns"))


@app.cell(hide_code=True)
def _():
    all_chunks = load_df(params)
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
        value="USD", allow_select_none=False, label="Reporting currency",
    )
    show_chunk = _chunks != [0]
    slippage_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=0, debounce=True, full_width=True,
    )
    trading_fee_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=0, debounce=True, full_width=True,
    )
    return (
        all_chunks,
        chunk_num,
        default_aum,
        reporting_currency,
        show_chunk,
        slippage_bps,
        trading_fee_bps,
    )


@app.cell(hide_code=True)
def _(
    chunk_num,
    default_aum,
    reporting_currency,
    show_chunk,
    slippage_bps,
    trading_fee_bps,
):
    aum = mo.ui.number(
        start=0, step=0.00000001, value=default_aum[reporting_currency.value],
        debounce=True, full_width=True,
    )
    _controls = [reporting_currency, mo.md("Initial AUM"), aum.style(width="8rem")]
    if show_chunk:
        _controls.insert(0, chunk_num)
    mo.vstack([
        mo.hstack(_controls, justify="start", align="center", wrap=False),
        mo.hstack([
            mo.md("Slippage (bps)"), slippage_bps.style(width="6rem"),
            mo.md("Trading fee (bps)"), trading_fee_bps.style(width="6rem"),
        ], justify="start", align="center", wrap=False),
        mo.md(f"Initial AUM is in **{reporting_currency.value}**. Daily PnL is converted at day-end."),
        mo.md(
            "Slippage raises the buy price and lowers the sell price. "
            "The trading fee applies to each fill’s adjusted value. **1 bp = 0.01%.**"
        ),
    ])
    return (aum,)


@app.cell(hide_code=True)
def _(all_chunks, aum, chunk_num, slippage_bps, trading_fee_bps):
    mo.stop(aum.value is None or aum.value <= 0, mo.md("Enter a positive initial AUM."))
    mo.stop(slippage_bps.value is None or trading_fee_bps.value is None, mo.md("Enter both costs, or use zero."))

    df = all_chunks.filter(pl.col("chunk_num") == chunk_num.value)
    df_pnl_per_product = compute_product_pnl(
        df, load_pnl_terms(params),
        slippage_bps=slippage_bps.value, trading_fee_bps=trading_fee_bps.value,
    )
    return (df_pnl_per_product,)


@app.cell
def _(aum, df_pnl_per_product, reporting_currency):
    returns = compute_daily_returns(df_pnl_per_product, aum.value, reporting_currency.value)
    data = jq.Data.from_returns(returns)
    return (data,)


@app.cell
def _(data):
    data.stats.sharpe()


@app.cell
def _():
    return


@app.cell(column=1)
def _():
    return


@app.cell(column=2)
def _(data):
    data.plots.snapshot()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
