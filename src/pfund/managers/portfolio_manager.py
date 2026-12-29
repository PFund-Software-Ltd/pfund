from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pfund_blocks.entities.balances.balance_base import BaseBalance
    from pfund_blocks.entities.balances.balance_update import BalanceUpdate
    from pfund_blocks.entities.positions.position_base import BasePosition
    from pfund_blocks.entities.positions.position_update import PositionUpdate
    from pfund_blocks.typing import AccountName, Currency, ProductName


import logging


class PortfolioManager:
    def __init__(self):
        self._logger = logging.getLogger("pfund.portfolio_manager")
        self._positions: dict[AccountName, dict[ProductName, BasePosition]] = {}
        self._balances: dict[AccountName, dict[Currency, BaseBalance]] = {}

    @property
    def balances(self) -> dict[AccountName, dict[Currency, BaseBalance]]:
        return self._balances

    @property
    def positions(self) -> dict[AccountName, dict[ProductName, BasePosition]]:
        return self._positions

    def on_balance_update(self, update: BalanceUpdate[Any]):
        # TODO: live trading, a BalanceUpdate has one currency and its balance, no source and snapshots
        if update.source == "get_balances":  # ty: ignore[missing-attribute]
            self.reconcile_balances()
        else:
            self.update_balances(update.account, update.snapshots)  # ty: ignore[missing-attribute]

    def on_position_update(self, update: PositionUpdate[Any]):
        # TODO: live trading, a PositionUpdate has one product and its position, no source and snapshots
        if update.source == "get_positions":  # ty: ignore[missing-attribute]
            self.reconcile_positions()
        else:
            self.update_positions(update.account, update.snapshots)  # ty: ignore[missing-attribute]

    # TODO: check if the update ts is newer than the existing snapshot
    def update_balances(
        self, account: AccountName, snapshots: dict[Currency, BaseBalance.Snapshot]
    ):
        for currency, snapshot in snapshots.items():
            self._balances[account][currency].on_update(snapshot)

    # TODO: check if the update ts is newer than the existing snapshot
    def update_positions(
        self, account: AccountName, snapshots: dict[ProductName, BasePosition.Snapshot]
    ):
        if account not in self._positions:
            self._positions[account] = {}
        positions = self._positions[account]
        for product, snapshot in snapshots.items():
            if product not in positions:
                # TODO: live trading, needs the product itself, only its name is known here
                positions[product] = BasePosition()  # ty: ignore[missing-argument]
            positions[product].on_update(snapshot)

    # TODO
    def reconcile_positions(self):
        pass

    # TODO
    def reconcile_balances(self):
        pass
