"""The registries of vectorized backtesting, filled by create_signal() and create_weight(), consumed by backtest().

They live here, not in the mixins, so that each mode can check the other's without importing its mixin.
"""

# product backtesting, one entry per create_signal() call
product_registry: dict[tuple, dict] = {}
# ((start_date, end_date), "BTC", "1d"): {  # key = (data_range, *combo); combo in PIVOT_COLS order
#   "signal": np.array([1.0, nan, -1.0, ...]),  # positional over the entry's rows
#   "dates":  np.array([date1, date2, ...]),  # the entry's rows' dates, pin row alignment
#   "open":   {"order_quantity": 2, "order_price": None, "first_only": False, ...},  # open_position kwargs
#   "close":  {"stop_loss": 0.05, "take_profit": None, ...},  # close_position kwargs
# }

# portfolio backtesting, one entry per create_weight() call
portfolio_registry: dict[tuple, dict] = {}
# ((start_date, end_date), "BYBIT_BTC_USDT_PERPETUAL"): {  # key = (data_range, product); range resolved
#   "weight": np.array([nan, ..., 0.5]) — positional over the entry's target rows
#   "dates":  np.array([date1, ...]) — target rows' dates, pin the exact rows so
#             backtest() can verify it scatters weights onto the same rows
# }


def check_modes_not_mixed() -> None:
    """Raises if both modes are configured: a chain of the other mode would be silently ignored."""
    if product_registry and portfolio_registry:
        raise ValueError(
            "cannot mix create_signal() and create_weight() in one backtest, "
            + "use either one per backtest()"
        )
