# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo==0.26.1",
#     "pfund",
#     "pfund-plot",
#     "jquantstats==0.13.2",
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
# [tool.pfund.parameters]
# test_param = { type = "int", default = 0 }
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="columns")

with app.setup:
    import marimo as mo

    import pfund as pf

    # parameters passed by pf.analyze(), declared in [tool.pfund.parameters] in the header above;
    # empty when the notebook is imported instead of run by marimo
    params = pf.hub.load_params(__file__)


@app.function
def compute_metrics(test_param: int = 0) -> dict:
    """Compute the backtest's metrics: the template's entry point for programmatic use.

    pf.analyze(..., show=False) calls compute_metrics(**template.params);
    the cells below call it with `params`.
    """
    return {"test_param": test_param, "dummy_metric": test_param * 2}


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
