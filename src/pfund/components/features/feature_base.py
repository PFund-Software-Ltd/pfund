from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from collections.abc import Sequence

if TYPE_CHECKING:
    import polars as pl
    from numpy.typing import NDArray
    from torch import Tensor

    from pfund.typing import ColumnName

    type FeatureValue = "NDArray[Any] | Tensor | Sequence[Any] | pl.Series"
    # what transform() returns, converted to signals by to_signals()
    type Transformation = FeatureValue | dict[ColumnName, FeatureValue]

from abc import ABC, abstractmethod

import numpy as np

from pfund.components._mixins.component_mixin import ComponentMixin
from pfund.components.features.feature_meta import MetaFeature
from pfund.enums import ComponentType
from pfund.signals import Signals


class BaseFeature(ComponentMixin, ABC, metaclass=MetaFeature):
    def __init__(self, *args: Any, **kwargs: Any):
        self.__mixin_post_init__(ComponentType.feature, *args, **kwargs)

    @abstractmethod
    def transform(
        self,
        X: pl.DataFrame,
        *args: Any,
        **kwargs: Any,
    ) -> Transformation:
        """Extract features from the input data"""
        pass

    def update_df(self, data: Transformation) -> None:
        """Stores the signals converted from transform()'s output, only available in backtesting.

        BacktestEngine puts BacktestFeatureMixin first in the MRO, which overrides this.
        """
        raise NotImplementedError(
            f"{self.name}.update_df() is only available in backtesting"
        )

    def to_signals(self, features: Transformation) -> Signals:
        """Converts the output of transform() to signals

        Args:
            features: the features returned by transform()

        Returns:
            Signals: The signals.
        """
        if features is None:
            raise ValueError(
                f"{self.name} transform() returned None, did you forget the return statement?"
            )

        if not self._signal_cols:
            if isinstance(features, dict):
                signal_cols = list(features)
            else:
                signal_cols = self._get_default_signal_cols(num_cols=1)
            self.set_signal_cols(signal_cols)

        # normalize features to dict
        if not isinstance(features, dict):
            if len(self._signal_cols) > 1:
                raise ValueError(
                    f"Expected a dict returned from transform(), got {features}"
                )
            features = {self._signal_cols[0]: features}

        if set(features) != set(self._signal_cols):
            raise ValueError(
                f"{self.name} transform() output columns changed: "
                + f"expected {self._signal_cols}, got {list(features)}"
            )

        signals = Signals()
        for col, value in features.items():
            is_from_pytorch = type(value).__module__.startswith("torch")
            if is_from_pytorch:
                value = cast("Tensor", value).detach().cpu().numpy()
            value = np.asarray(value)  # coerces Series/list; no copy if already ndarray
            if value.ndim == 0:
                raise ValueError(
                    f"{self.name} transform() returned a scalar for '{col}'; "
                    + "expected one value per row"
                )
            if value.ndim > 1:
                raise ValueError(
                    f"{self.name} transform() returned a {value.ndim}D value for '{col}'; "
                    + "expected one value per row, return a dict of columns for multiple outputs"
                )
            signals[col] = value
        return signals
