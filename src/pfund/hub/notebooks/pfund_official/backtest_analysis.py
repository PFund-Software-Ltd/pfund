# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo==0.26.1",
#     "pfund",
#     "pfund-plot",
#     "jquantstats==0.13.2",
#     "duckdb",
#     # TEMP for comparison only
#     "quantstats==0.0.86",
#     "backtesting==0.6.6",
#     "vectorbt==1.2.2",
#     "pfeed==0.0.25",
#     "pfund-blocks==0.0.7",
#     "polars==2.2.0",
# ]
#
# [tool.uv.sources]
# pfund = { path = "/Users/stephenyau/pfund.ai/pfund", editable = true }
# pfund-plot = { path = "/Users/stephenyau/pfund.ai/pfund-plot", editable = true }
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
def load_df(params) -> pl.DataFrame:
    """Read the strategy's backtest df saved by strategy.save_df(), see pf.hub.get_backtest_params() for params."""
    import os

    import duckdb

    from pfund._pfeed_source.component.data_handler import PFundComponentDataHandler

    strategy, project, run = params["strategy"], params["project"], params["run"]
    path = os.path.join(
        params["datalake_path"],
        params["engine"],
        "runs",
        "BACKTEST",
        project,
        run,
        "strategies",
        strategy,
        "trading_df",
    )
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


@app.cell
def _():
    load_df(params)


@app.cell
def _():
    return


@app.cell(column=1)
def _():
    return


if __name__ == "__main__":
    app.run()
