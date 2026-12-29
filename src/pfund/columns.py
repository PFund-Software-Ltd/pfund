"""Names of the columns shared by pfund's dataframes.

Kept free of other pfund imports, so that e.g. the storage layer (_pfeed_source) can use them
without importing pfund.components, whose __init__ imports every component class.
"""

INDEX_COL = "date"
PIVOT_COLS = ["product", "resolution"]
KEY_COLS = [INDEX_COL, *PIVOT_COLS]

# column telling apart the standalone backtests (chunks) in a strategy's backtest df, 0 for an unchunked run
CHUNK_COL = "chunk_num"
