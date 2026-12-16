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
    import os
    import re

    import duckdb
    import marimo as mo
    import polars as pl
    from pfeed.io.ducklake_io import DuckLakeIO
    from pfund_blocks.enums.env import Environment

    import pfund as pf
    from pfund._pfeed_source.base.data_model import PFundBaseDataModel
    from pfund._pfeed_source.component.data_model import DataArtifact
    from pfund.backtest._mixins import product_backtest_mixin
    from pfund.backtest._mixins.strategy_mixin import BacktestStrategyMixin
    from pfund.components.bar_dataframe import INDEX_COL, PIVOT_COLS
    from pfund.enums import ComponentType

    # parameters passed by pf.analyze(), declared in [tool.pfund.parameters] in the header above;
    # empty when the notebook is imported instead of run by marimo
    params = pf.hub.load_params(__file__)


@app.function
def load_backtest_df(
    strategy: str,
    engine: str,
    project: str,
    run: str,
    split: str,
    mode: str,
    datalake_path: str,
) -> pl.DataFrame:
    """Read a strategy's backtest df saved by strategy.save_df(), see pf.hub.get_backtest_params() for the parameters.

    Reads the strategy's DuckLake read-only: the same dir, schema and table names
    PFundComponentDataHandler._create_dataset_key() and TradingStore.setup_lakehouse() write to,
    sorted like PFundComponentDataHandler._sort_data_artifact().

    Raises:
        FileNotFoundError: If the strategy has no saved backtest df at these parameters.
        NotImplementedError: If it is a portfolio backtest df, only product backtests are supported.
    """
    env = str(Environment.BACKTEST)
    component_type = ComponentType.strategy.to_plural()
    base_path = os.path.join(
        datalake_path,
        engine,
        PFundBaseDataModel.RUNS_DIR_NAME,
        env,
        project,
        run,
        component_type,
        strategy,
        DataArtifact.TRADING_DF_DIR_NAME,
    )
    catalog_path = os.path.join(base_path, DuckLakeIO.CATALOG_FILE_NAME)
    if not os.path.isfile(catalog_path):
        raise FileNotFoundError(
            f"'{strategy}' has no saved backtest df in {base_path}, call strategy.save_df() first"
        )
    sep = DuckLakeIO.NAME_SEPARATOR
    schema = sep.join([env, project, run])
    # e.g. "721_1d/val/fold=3" -> "split_721_1d__val__fold_3", like the DuckLake-safe names of the stored split dirs
    split_parts = [
        re.sub(r"[^A-Za-z0-9_-]", "_", part) for part in f"split={split}".split("/")
    ]
    table = sep.join([component_type, strategy, *split_parts, mode])

    data_path = os.path.join(base_path, DuckLakeIO.DATA_DIR_NAME, "")
    conn = duckdb.connect()
    try:
        conn.execute("SET TimeZone = 'UTC'")
        conn.execute(
            "ATTACH ? AS lake (DATA_PATH ?, READ_ONLY)",
            [f"ducklake:sqlite:{catalog_path}", data_path],
        )
        is_stored = conn.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE database_name = 'lake' AND schema_name = ? AND table_name = ?",
            [schema, table],
        ).fetchone()
        if not is_stored or is_stored[0] == 0:
            raise FileNotFoundError(
                f"'{strategy}' has no saved backtest df for split={split} mode={mode} in {base_path}, "
                + "call strategy.save_df() inside the same engine.use_split() first"
            )
        columns = [
            row[0]
            for row in conn.execute(f'DESCRIBE lake."{schema}"."{table}"').fetchall()
        ]
        sort_cols = [
            col
            for col in (BacktestStrategyMixin.CHUNK_COL, INDEX_COL, PIVOT_COLS[0])
            if col in columns
        ]
        order_by = (
            f" ORDER BY {', '.join(f'"{col}"' for col in sort_cols)}"
            if sort_cols
            else ""
        )
        df = conn.sql(f'SELECT * FROM lake."{schema}"."{table}"{order_by}').pl()
    finally:
        conn.close()
    if not set(product_backtest_mixin.OUTPUT_COLS).issubset(df.columns):
        raise NotImplementedError(
            f"'{strategy}' backtest df is not a product backtest df (missing {list(product_backtest_mixin.OUTPUT_COLS)}), "
            + "only product backtests are supported for now"
        )
    return df


@app.cell(column=0)
def _():
    metrics = compute_metrics(**params)
    metrics
    return


@app.cell
def _():
    return


@app.cell(column=1)
def _():
    return


if __name__ == "__main__":
    app.run()
