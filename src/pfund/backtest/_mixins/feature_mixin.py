from __future__ import annotations

from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from pfund.components.features.feature_base import Transformation

from pfund.backtest._mixins.backtest_mixin import BacktestMixin


class BacktestFeatureMixin(BacktestMixin):
    """Backtest behavior specific to features.

    Adopted onto a feature via ``BacktestFeatureMixin._adopt(feature)``.
    """

    @override
    def update_df(self, data: Transformation) -> None:  # ty: ignore[incompatible-method-override]
        """Sets the trading df to X + the signals converted from transform()'s output, see BaseFeature.to_signals().

        features = feature.transform(feature.X)
        feature.update_df(features)
        """
        super().update_df(data)
