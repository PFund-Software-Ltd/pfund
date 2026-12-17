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
    from dataclasses import dataclass
    from pathlib import Path
    from functools import cached_property
    from typing import ClassVar, NamedTuple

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

        if product in groups or sub_df["date"].n_unique() != sub_df.height:
            raise ValueError(f"Expected one bar per timestamp for {product} in the selected chunk.")
        if contract.inverse_future and sub_df.select(((close <= 0) | ((size != 0) & (price <= 0))).any()).item():
            raise ValueError(f"Inverse contract {product} requires positive closes and fill prices.")
        groups[product] = sub_df.select("date", "product", "resolution", "close", "position", "trade_price", "trade_size")
    if not groups:
        raise ValueError("No backtested products found.")
    return groups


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
    for product, sub_df in backtest_groups(df, terms).items():
        contract = terms[product]
        previous_position = pl.col("position").shift(1, fill_value=0)
        size = pl.col("trade_size").fill_nan(0).fill_null(0)
        price, close = pl.col("trade_price"), pl.col("close")

        # Keep the recorded fills and quantities, paying more on buys and receiving less on sells.
        price = price + size.sign() * price.abs() * slippage

        # Inverse futures earn multiplier * (1/entry - 1/exit) per long contract.
        # Inverse options already quote their premiums in the settlement currency.
        if contract.inverse_future:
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

    return pl.concat(product_pnls)


@app.function(hide_code=True)
def compute_daily_returns(
    bars: pl.DataFrame, aum: float, reporting_currency: str,
) -> pl.DataFrame:
    """Sum in settlement currency before day-end FX conversion, as in the original report."""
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


@app.class_definition
@dataclass(frozen=True)
class BacktestContext:
    bars: dict[str, pl.DataFrame]
    terms: dict[str, PnlTerms]
    fx: pl.DataFrame
    slippage: float
    fee_rate: float


@app.class_definition
@dataclass(frozen=True, kw_only=True)
class Portfolio(jq.Portfolio):
    """Preserve bar-level marks and use PFund fills to calculate per-product PnL."""

    context: ClassVar[BacktestContext]
    actual: bool = False  # jq constructs attribution portfolios without the original fills.

    def __post_init__(self):
        if not hasattr(type(self), "context"):
            raise NotImplementedError("Use Portfolio.from_backtest() to supply PFund fills and FX rates.")
        super().__post_init__()

    @classmethod
    def from_backtest(
        cls, df: pl.DataFrame, terms: dict[str, PnlTerms], *,
        aum: float, reporting_currency: str = "USD",
        slippage_bps: float = 0, trading_fee_bps: float = 0,
    ):
        from pfund_kit.utils.fx import get_fx_rates

        if not 0 <= slippage_bps < 10_000 or not 0 <= trading_fee_bps < 10_000:
            raise ValueError("Slippage and fees must each be in [0, 10,000) bps.")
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
        class RunPortfolio(cls):
            context = BacktestContext(bars, terms, fx, slippage_bps / 10_000, trading_fee_bps / 10_000)

        portfolio = RunPortfolio(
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

    def lag(self, n):
        raise NotImplementedError("Simulate execution delays in the PFund backtest.")

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("This jq calculation has not been verified for PFund backtests.")

    smoothed_holding = truncate = correlation = _unsupported
    turnover_summary = cost_adjusted_returns = trading_cost_impact = deduct_management_fee = _unsupported
    turnover = turnover_weekly = trades_units = trades_currency = property(_unsupported)
    position_delta_costs = net_cost_nav = property(_unsupported)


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
        value="USD", allow_select_none=False, label="**Reporting currency**",
    )
    show_chunk = _chunks != [0]
    slippage_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=0, debounce=True, full_width=True,
    )
    trading_fee_bps = mo.ui.number(
        start=0, stop=1000, step=0.01, value=0, debounce=True, full_width=True,
    )
    # REVIEW: Re-enable this control and the report's rf argument once jquantstats
    # fixes reports.metrics(), which accepts rf but ignores it for Sharpe and Sortino.
    # risk_free_rate_pct = mo.ui.number(
    #     start=-99.99, step=0.01, value=5, debounce=True, full_width=True,
    # )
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
    ])
    return (aum,)


@app.cell(hide_code=True)
def _(aum, reporting_currency):
    _amount = f"{aum.value:,.8f}".rstrip("0").rstrip(".") if aum.value is not None else "—"
    mo.md(
        f"- Initial AUM is **{_amount} {reporting_currency.value}**.\n"
        "- Daily PnL is converted at day-end.\n"
        "- Slippage raises the buy price and lowers the sell price.\n"
        "- The trading fee is calculated on each fill’s trade value after slippage.\n"
        "- **1 bp = 0.01%.**\n"
        # "- Enter 5 for a 5% annual risk-free rate. Sharpe and Sortino use this rate. PnL stays unchanged."
    )


@app.cell(hide_code=True)
def _(all_chunks, aum, chunk_num, slippage_bps, trading_fee_bps):
    mo.stop(aum.value is None or aum.value <= 0, mo.md("Enter a positive initial AUM."))
    mo.stop(slippage_bps.value is None or trading_fee_bps.value is None, mo.md("Enter both costs, or use zero."))
    # mo.stop(risk_free_rate_pct.value is None, mo.md("Enter an annual risk-free rate or use zero."))

    df = all_chunks.filter(pl.col("chunk_num") == chunk_num.value)
    return (df,)


@app.cell
def _(aum, df, reporting_currency, slippage_bps, trading_fee_bps):
    terms = load_pnl_terms(params)
    portfolio = Portfolio.from_backtest(
        df, terms,
        aum=aum.value,
        reporting_currency=reporting_currency.value,
        slippage_bps=slippage_bps.value,
        trading_fee_bps=trading_fee_bps.value,
    )
    return portfolio, terms


@app.cell
def _(portfolio, reporting_currency):
    # Keep portfolio.data at bar frequency. Only this report uses daily returns.
    daily_returns = compute_daily_returns(
        portfolio.settlement_pnls, portfolio.aum, reporting_currency.value,
    )
    # REVIEW: jquantstats 0.13.2 excludes initial equity from the running peak,
    # which can understate maximum drawdown after a first-day loss. Recheck after
    # upgrading: daily returns of -50% then +10% should give an MDD of -50%.
    metrics = portfolio.as_data(daily_returns).reports.metrics(
        mode="full",
        periods_per_year=365,
        # rf=risk_free_rate_pct.value / 100,
    )
    metrics
    return daily_returns, metrics


@app.cell
def _(aum, df, reporting_currency, slippage_bps, terms, trading_fee_bps):
    # Original Data route for comparison: holding PnL + fill PnL - fees.
    original_bars = compute_product_pnl(
        df, terms, slippage_bps=slippage_bps.value, trading_fee_bps=trading_fee_bps.value,
    )
    original_returns = compute_daily_returns(original_bars, aum.value, reporting_currency.value)
    original_data = jq.Data.from_returns(original_returns)
    original_metrics = original_data.reports.metrics(mode="full", periods_per_year=365)
    return original_bars, original_metrics, original_returns


@app.cell
def _(original_bars, portfolio, reporting_currency):
    # Independently check the inherited profits -> returns -> data path at bar frequency.
    from pfund_kit.utils.fx import get_fx_rates as _get_fx_rates

    _converted = []
    for (_ccy,), _group in original_bars.partition_by("pnl_currency", as_dict=True).items():
        _days = _group["date"].dt.date()
        _rates = _get_fx_rates(_ccy, reporting_currency.value, _days.min(), _days.max())
        _converted.append(_group.select(
            "date", (pl.col("pnl") * _days.replace_strict(_rates)).alias("pnl"),
        ))
    _total = pl.concat(_converted).group_by("date").agg(pl.col("pnl").sum()).sort("date")
    _nav = portfolio.aum + _total["pnl"].cum_sum()
    _returns = (_total["pnl"] / _nav.shift(1, fill_value=portfolio.aum)).alias("returns")
    # Use jq's native index/returns constructor to preserve the portfolio's summation order.
    _reference = jq.Data(index=_total.select("date"), returns=_returns.to_frame())
    bar_returns_match = _reference.all.equals(portfolio.data.all)
    _periods = portfolio.stats.periods_per_year
    _expected = _reference.reports.metrics(mode="full", periods_per_year=_periods)
    _actual = portfolio.data.reports.metrics(mode="full", periods_per_year=_periods)
    bar_metrics_match = _expected.equals(_actual)
    return bar_metrics_match, bar_returns_match


@app.cell
def _(bar_metrics_match, bar_returns_match, daily_returns, metrics, original_metrics, original_returns):
    comparison = (
        original_metrics.rename({"returns": "Original Data"})
        .join(metrics.rename({"returns": "Portfolio"}), on="Metric", how="full",
              coalesce=True, validate="1:1", maintain_order="left_right")
        .with_columns(pl.col("Original Data").eq_missing(pl.col("Portfolio")).alias("Exact match"))
    )
    _matches = comparison["Exact match"].sum()
    mo.vstack([
        mo.md(
            f"**Bar returns match exactly** — {bar_returns_match}  \n"
            f"**Bar metrics match exactly** — {bar_metrics_match}  \n"
            f"**Daily returns match exactly** — {daily_returns.equals(original_returns)}  \n"
            f"**Identical daily report rows** — {_matches} of {comparison.height}"
        ),
        mo.ui.table(comparison),
    ])
    return (comparison,)


@app.cell(column=1)
def _(portfolio):
    mo.vstack([
        portfolio.plots.snapshot(),
        mo.md("NAV includes slippage and trading fees. Tilt and timing show gross contributions. "
              "The chart uses individual bars and the metrics table uses daily returns."),
    ])


if __name__ == "__main__":
    app.run()
