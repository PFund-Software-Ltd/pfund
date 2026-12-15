from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

if TYPE_CHECKING:
    from pfund_blocks.entities.orders.order_base import BaseOrder

from pfund.components.strategies.strategy_base import BaseStrategy

"""
TODO: portfolio strategy (not officially supported yet, only the signal col is in place)

A portfolio strategy is the other kind of strategy, one per backtest kernel:
    BaseStrategy: per-product decisions, vectorized backtest via create_signal() (product kernel), signal col "signal"
    PortfolioStrategy: target weights across products, vectorized backtest via create_weight() (portfolio kernel), signal col "weight"
Stop at these two kinds, no base class per trading style (pairs, market making etc.), see the core principle.

Ideas, not decided:
    - rebalance(weights) -> list[BaseOrder]: a thin weights -> orders conversion against the current equity and positions,
      for event-driven backtesting and live trading; trade() still returns list[BaseOrder].
      Sizing/threshold policies stay in user code.
    - check that backtest() configures create_weight(), not create_signal().
    - sub-strategies: whether a portfolio sub-strategy's weights merge into its parent like per-product signals do.
"""


class PortfolioStrategy(BaseStrategy):
    @override
    def _get_default_signal_cols(self, num_cols: int) -> list[str]:
        if num_cols != 1:
            raise ValueError(
                f"{self.name} strategy must have exactly one signal column"
            )
        return [self.name] if self.is_substrategy() else ["weight"]

    # TODO: brainstorm stubs, names and signatures not decided
    def rebalance(self, *args: Any, **kwargs: Any) -> list[BaseOrder]:
        """Target weights -> orders against the current equity and positions."""
        raise NotImplementedError

    def diversify(self, *args: Any, **kwargs: Any) -> Any:
        """Spread the weights across products, e.g. caps per product/sector."""
        raise NotImplementedError

    def allocate(self, *args: Any, **kwargs: Any) -> Any:
        """Split capital across products/sub-strategies, e.g. equal weight, risk parity."""
        raise NotImplementedError

    def optimize(self, *args: Any, **kwargs: Any) -> Any:
        """Solve for target weights, e.g. mean-variance, min variance."""
        raise NotImplementedError
