from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

from collections.abc import Callable

if TYPE_CHECKING:
    from pfund.components.features.feature_base import Transformation

import polars as pl
import talib
from talib import abstract as talib_abstract
from talib._ta_lib import Function as TALibFunction  # ty: ignore[missing-module-member]

from pfund.components.features.feature_base import BaseFeature


class Indicator(BaseFeature):
    # TA-Lib runs per (product, resolution) group, so only long form is supported
    DEFAULT_DF_FORM: ClassVar[Literal["wide", "long"]] = "long"

    def __init__(
        self,
        indicator: TALibFunction | Callable[..., Any],
        **kwargs: Any,
    ):
        """
        Args:
            indicator:
                A function from either the TA-Lib function or abstract API, e.g.
                ``talib.SMA`` or ``talib.abstract.SMA``.
            **kwargs: TA-Lib inputs and params, kwargs only (no positional args),
                so one config has one signature (stamp), see get_talib_kwargs().
        """
        indicator: TALibFunction = self._to_talib_function(indicator)
        self.indicator: TALibFunction = indicator
        super().__init__(indicator, **kwargs)

    @staticmethod
    def _to_talib_function(
        indicator: TALibFunction | Callable[..., Any],
    ) -> TALibFunction:
        """Validates that indicator is a TA-Lib function and returns it as an abstract function.

        Args:
            indicator: ``talib.SMA`` (converted) or ``talib.abstract.SMA`` (returned as is).

        Raises:
            ValueError: if indicator is not a TA-Lib function, or fails to convert.
        """
        if isinstance(indicator, TALibFunction):
            return indicator
        indicator_name = getattr(indicator, "__name__", None)
        if not indicator_name or getattr(talib, indicator_name, None) is not indicator:
            raise ValueError(
                "indicator must be a TA-Lib function from talib or talib.abstract; e.g. talib.SMA or talib.abstract.SMA"
            )
        try:
            talib_function = talib_abstract.Function(indicator_name)  # ty: ignore[missing-attribute]
            assert isinstance(talib_function, TALibFunction)
        except Exception as exc:
            raise ValueError(
                f"failed to convert talib.{indicator_name} to an abstract function"
            ) from exc
        return talib_function

    def _hydrate(self, *args: Any, **kwargs: Any) -> None:
        df_form = kwargs.get("df_form")
        if df_form is None and len(args) >= 5:
            df_form = args[4]
        if df_form is not None and df_form != "long":
            raise ValueError(
                f"talib indicator '{self.name}' only supports df_form='long', got df_form={df_form!r}; "
                + "pass df_form='long' to add_feature()"
            )
        super()._hydrate(*args, **kwargs)
        self._sync_timeperiod_with_lookback_period()
        # NOTE: warned here, the logger is only set during hydration
        if default_kwargs := {
            k: v
            for k, v in self.get_talib_kwargs().items()
            if k not in self.__pfund_kwargs__
        }:
            self.logger.warning(
                f"talib indicator {self.name} is using default kwargs {default_kwargs}"
            )

    def _sync_timeperiod_with_lookback_period(self) -> None:
        """Keeps TA-Lib's timeperiod and config's lookback_period the same.

        If only one of them is set, the other is filled in from it;
        if both are set, they must match; if neither is set, TA-Lib's default timeperiod is used.
        """
        if "timeperiod" not in self.get_talib_params():
            return
        timeperiod = self.__pfund_kwargs__.get("timeperiod")
        lookback_period = self.config["lookback_period"]
        if lookback_period is None:
            if timeperiod is None:
                timeperiod = self.get_talib_params()["timeperiod"]
            self.config["lookback_period"] = int(timeperiod)
        elif timeperiod is None:
            self.__pfund_kwargs__["timeperiod"] = lookback_period
        elif int(timeperiod) != lookback_period:
            raise ValueError(
                f"talib indicator {self.name} has timeperiod={timeperiod} "
                + f"but config lookback_period={lookback_period}, they must be the same; "
                + "set only one of them and the other will follow"
            )

    def set_signal_cols(self, signal_cols: list[str]) -> None:
        """Sets the signal columns, which must fit the TA-Lib function's outputs.

        A single output (TA-Lib's generic 'real' or 'integer') can be given any one name;
        multiple outputs (e.g. MACD's) must keep TA-Lib's output names.
        """
        output_names: list[str] = self.get_talib_info()["output_names"]
        talib_name = self.get_talib_name()
        is_single_output = len(output_names) == 1
        if is_single_output and len(signal_cols) != 1:
            raise ValueError(
                f"TA-Lib {talib_name} has a single output, expected 1 signal column, got {signal_cols}"
            )
        if not is_single_output and set(signal_cols) != set(output_names):
            raise ValueError(
                f"TA-Lib {talib_name} output columns can't be customized: "
                + f"expected {output_names}, got {signal_cols}"
            )
        super().set_signal_cols(signal_cols)

    def _get_default_name(self) -> str:
        return self.get_talib_name() or super()._get_default_name()

    def get_talib_info(self):
        return self.indicator.info

    def get_talib_name(self):
        return self.get_talib_info()["name"]

    def get_talib_params(self):
        return self.get_talib_info()["parameters"]

    def get_talib_kwargs(self) -> dict[str, Any]:
        """Returns every kwarg the TA-Lib function accepts, with its default:
        the input columns it reads from X (e.g. price='close') and its parameters."""
        info = self.get_talib_info()
        return {**info["input_names"], **info["parameters"]}

    def _transform_by_bar_group(self, X: pl.DataFrame) -> Transformation | None:
        """Partitions long-form X by (product, resolution) and runs TA-Lib per group.

        Returns None when X has no pivot columns or only a single group, so transform()
        can take the fast single-pass path.
        """
        from pfund.components.bar_dataframe import PIVOT_COLS

        if not all(col in X.columns for col in PIVOT_COLS):
            return None
        row_idx_col = "__pfund_row_idx__"
        groups = X.with_row_index(row_idx_col).partition_by(
            PIVOT_COLS, maintain_order=True
        )
        if len(groups) <= 1:
            return None
        parts: list[pl.DataFrame] = []
        single_output_name: str | None = None
        for group in groups:
            inds = self.indicator(group, **self.__pfund_kwargs__)
            if isinstance(inds, pl.Series):
                single_output_name = inds.name
                part = pl.DataFrame([group[row_idx_col], inds.alias("__pfund_ind__")])
            else:
                part = inds.with_columns(group[row_idx_col])
            parts.append(part)
        combined = pl.concat(parts, how="vertical").sort(row_idx_col).drop(row_idx_col)
        if single_output_name is not None:
            return combined.to_series(0).alias(single_output_name)
        return {col: combined[col] for col in combined.columns}

    def transform(self, X: pl.DataFrame) -> Transformation:
        if (grouped := self._transform_by_bar_group(X)) is not None:
            return grouped
        inds = self.indicator(X, **self.__pfund_kwargs__)
        # polars in, polars out: talib returns a pl.Series or a pl.DataFrame
        if isinstance(inds, pl.Series):
            return inds
        return {col: inds[col] for col in inds.columns}
