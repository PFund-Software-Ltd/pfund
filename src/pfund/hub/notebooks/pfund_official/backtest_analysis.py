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


@app.cell(column=0)
def _():
    import marimo as mo

    import pfund as pf

    return mo, pf


@app.cell(hide_code=True)
def _(pf):
    # parameters passed by pf.analyze(), declared in [tool.pfund.parameters] in the header above
    params = pf.hub.load_params(__file__)
    return (params,)


@app.cell
def _(params):
    params


@app.cell
def _():
    return


@app.cell(column=1)
def _():
    return


if __name__ == "__main__":
    app.run()
