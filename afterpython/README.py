# ruff: noqa
# /// script
# dependencies = [
#     "marimo==0.26.1",
#     # NOT installed here in the browser: pfund-blocks requires msgspec>=0.23.0, but marimo has already loaded
#     # msgspec 0.20.0, so micropip would reject the whole install; the emscripten cell installs them with deps=False
#     "pfund==0.0.27 ; sys_platform != 'emscripten'",
#     # pin the transitive deps too: micropip resolves `>=` at every page load, so they'd drift
#     "pfeed==0.0.27 ; sys_platform != 'emscripten'",
#     # the download path itself (pfund auto-downloads missing data through pfeed)
#     "pfeed-bybit==0.0.4 ; sys_platform != 'emscripten'",
#     "pfund-bybit==0.0.5 ; sys_platform != 'emscripten'",
#     "pfund-kit==0.1.27 ; sys_platform != 'emscripten'",
#     "pfund-blocks==0.0.8 ; sys_platform != 'emscripten'",
#     # patched in the emscripten cell: internals they rely on can change in any release
#     "httpx2==2.18.1",
#     "rich==15.0.0",
#     "tqdm==4.70.2",
#     # validates the schema on download
#     "pandera==0.36.0 ; sys_platform != 'emscripten'",
# ]
# requires-python = ">=3.13"
#
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell(hide_code=True)
async def _():
    import sys

    if sys.platform == "emscripten":
        import micropip

        # duckdb: pfund's trading store imports pfeed's DuckLakeIO, which imports duckdb (DuckLake itself is only built on save_df)
        await micropip.install(["polars", "pyarrow", "duckdb"])

        ####################################################
        # pfund packages with deps=False, so micropip never checks pfund-blocks' msgspec>=0.23.0
        # (marimo has already loaded msgspec 0.20.0, which pfund-blocks then uses);
        # deps=False skips their other requirements too, so those are installed first, by hand:
        # pfund-blocks, pfund-kit, pfeed and pfund's requirements, minus what the header already has
        # pandera is here, not in the header, so it resolves pydantic together with pfund-blocks' pydantic>=2.14.4
        await micropip.install(
            [
                "pydantic>=2.14.4",
                "pandera==0.36.0",
                "python-dotenv",
                "websockets",
                "httpx2[http2]",
                "apscheduler",
                "click",
                "pyyaml",
                "tomlkit",
                "packaging",
                "prompt-toolkit",
                "pytz",
            ]
        )
        await micropip.install(
            [
                "pfund-blocks==0.0.8",
                "pfund-kit==0.1.27",
                "pfund-bybit==0.0.5",
                "pfeed==0.0.27",
                "pfeed-bybit==0.0.4",
                "pfund==0.0.27",
            ],
            deps=False,
        )

        def _import_skipping_pyodide_preload(module: str):
            """Import `module` without marimo preloading Pyodide's own (older) build of it.

            marimo's WASM worker scans `import x` statements and loads Pyodide's build of x before
            micropip installs the notebook deps, so e.g. `import rich` would conflict with pfund-kit's rich>=15.
            A call with a string isn't an import statement, so the scanner skips it.
            """
            import importlib

            return importlib.import_module(module)

        ####################################################
        # numba has no WASM build (Pyodide doesn't package it), so pfund doesn't install it on emscripten.
        # Stand in a `numba` module whose jit returns the function unchanged:
        # the backtest kernel then runs as plain Python, same results, just slower.
        # Must run before pfund's backtest kernel is imported, see `wasm_ready` below.
        import types

        def _jit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]):
                return args[0]  # used as @jit
            return lambda func: func  # used as @jit(...)

        _numba = types.ModuleType("numba")
        _numba.jit = _jit
        _numba.njit = _jit
        sys.modules["numba"] = _numba

        # pyzmq has no WASM build either; pfund imports pfeed's ZeroMQ channel at import time (via databoy),
        # which only uses zmq inside methods that backtesting never calls, so an empty module is enough
        sys.modules["zmq"] = types.ModuleType("zmq")

        ####################################################
        # marimo's WASM threading.local shim keeps instances in a WeakSet, so they must be hashable;
        # rich's ConsoleThreadLocals is a @dataclass (__hash__ = None), so switch it to identity semantics.
        _rich_console = _import_skipping_pyodide_preload("rich.console")
        _rich_console.ConsoleThreadLocals.__hash__ = object.__hash__
        _rich_console.ConsoleThreadLocals.__eq__ = object.__eq__

        ####################################################
        _tqdm = _import_skipping_pyodide_preload("tqdm")
        # avoid creating a thread in tqdm
        _tqdm.tqdm.monitor_interval = 0
        # tqdm's default lock includes a multiprocessing.RLock, which WASM doesn't support; use a thread lock instead
        import threading

        _tqdm.tqdm.set_lock(threading.RLock())

        ####################################################
        # CORS proxy shim: public.bybit.com sends no CORS headers,
        # so route every httpx2.get through a proxy that does.
        import httpx2

        _orig_get = httpx2.get
        PROXY = "https://pfeed-cors.lucky-water-569b.workers.dev/?url="

        def _proxied_get(url, *args, **kwargs):
            return _orig_get(PROXY + url, *args, **kwargs)

        httpx2.get = _proxied_get

        ####################################################
        # polars' to_arrow() overflows on wasm32 for strings > 12 bytes (e.g. "BTC_USDT_PERP"),
        # so let pyarrow build the string columns from Python lists instead
        import polars as _pl
        import pyarrow as _pa

        _orig_to_arrow = _pl.DataFrame.to_arrow

        def _to_arrow(self, *args, **kwargs):
            str_cols = [col for col, dtype in self.schema.items() if dtype == _pl.String]
            table = _orig_to_arrow(self.drop(str_cols), *args, **kwargs)
            for col in str_cols:
                table = table.append_column(
                    col, _pa.array(self[col].to_list(), _pa.large_string())
                )
            return table.select(self.columns)  # restore the original column order

        _pl.DataFrame.to_arrow = _to_arrow

        ####################################################
        # Pyodide's polars has no native parquet scanner, and marimo's fallback only takes a single file,
        # but pfeed's ParquetIO.read passes a list, so read each file with pyarrow and concat
        import pyarrow.parquet as _pq

        def _scan_parquet(source, *, schema=None, **kwargs):
            sources = source if isinstance(source, list) else [source]
            # pq.ParquetFile, not pq.read_table: read_table infers hive partitions from the path (e.g. resolution=1m/),
            # clashing with the file's own columns
            df = _pl.concat(
                [_pl.from_arrow(_pq.ParquetFile(s).read()) for s in sources],
                how="diagonal_relaxed",
            )
            if (
                schema is not None
            ):  # pfeed passes the dataset schema, missing columns become nulls
                df = df.select(
                    _pl.col(col).cast(dtype)
                    if col in df.columns
                    else _pl.lit(None, dtype).alias(col)
                    for col, dtype in schema.items()
                )
            return df.lazy()

        _pl.scan_parquet = _scan_parquet

    # the cell importing pfund takes this as an input, so marimo always runs this cell first
    wasm_ready = True
    return (wasm_ready,)


@app.cell
def _(wasm_ready):
    import marimo as mo
    import polars as pl
    import pfeed as pe
    import pfund as pf

    return mo, pe, pf, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Vectorized Backtesting (Strategy Prototyping)

    A simple moving-average crossover strategy, backtested on one day of Bybit's 1-minute bars.
    """)
    return


@app.cell
def _(pf, pl):
    class YourStrategy(pf.Strategy):
        # NOTE: `X` is a convention in machine learning for input features (market data, features, and model signals)
        def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
            sma_fast = X["close"].rolling_mean(10)
            sma_slow = X["close"].rolling_mean(30)
            buy_cond = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
            sell_cond = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
            return (
                # wrapping `X` in pf.BacktestDataFrame is optional — purely for type checking and IDE autocomplete
                pf.BacktestDataFrame(X)
                .create_signal(buy_condition=buy_cond, sell_condition=sell_cond)
                .open_position(
                    order_quantity=1,
                    fill_price="close",
                )
                .close_position(
                    take_profit=0.05,  # close at +5% from entry price
                    stop_loss=0.02,  # close at -2% from entry price
                )
                .backtest()
            )

        # (NOT SUPPORTED YET) used for event-driven backtesting and live trading
        def trade(self, X: pl.DataFrame):
            pass

    return (YourStrategy,)


@app.cell
def _(YourStrategy, pe, pf):
    trading_venue, product, resolution = "BYBIT", "BTC_USDT_PERP", "1m"
    engine = pf.BacktestEngine(
        mode="vectorized",
        data_range=("2026-01-01", "2026-01-01"),
    )
    strategy = engine.add_strategy(YourStrategy(), resolution=resolution)
    # ignored in vectorized backtesting — only for consistency with event-driven backtesting
    strategy.add_account(pf.SimulatedAccount(trading_venue))
    # missing data is downloaded from Bybit automatically and stored as parquet files
    strategy.add_data(trading_venue, product, config=pf.DataConfig(io=pe.ParquetIO()))
    engine.run()
    return (strategy,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > In the browser, the backtest kernel runs as plain Python, because numba has no WebAssembly build yet.
    > Installed locally, the same kernel is JIT-compiled by numba and runs ~160–290× faster.
    """)
    return


@app.cell
def _(strategy):
    # after engine.run(), market data, features, and model signals are prepared and aligned in strategy.X
    backtested_df = strategy.backtest(strategy.X)
    backtested_df
    return


if __name__ == "__main__":
    app.run()
