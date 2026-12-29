from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    import polars as pl
    from numpy.typing import NDArray
    from sklearn.base import BaseEstimator

    class _Predictor(Protocol):
        def predict(self, X: Any, *args: Any, **kwargs: Any) -> NDArray[Any]: ...


import io

import joblib

from pfund.components.bar_dataframe import KEY_COLS as BAR_KEY_COLS
from pfund.components.models.model_base import BaseModel


class SKLearnModel[UnderlyingModelT: BaseEstimator = BaseEstimator](
    BaseModel[UnderlyingModelT]
):
    _artifact_extension = ".joblib"

    def predict(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> NDArray[Any]:
        # PFund keeps bar keys in feature dataframes for row alignment, but
        # date/product/resolution are not numerical model inputs.
        key_cols = [col for col in BAR_KEY_COLS if col in X.columns]
        # BaseEstimator doesn't declare predict(), every fitted sklearn estimator does
        pred_y = cast("_Predictor", self.model).predict(
            X.drop(key_cols), *args, **kwargs
        )
        return pred_y

    def _encode(self) -> bytes:
        buffer = io.BytesIO()
        joblib.dump(self.model, buffer)
        return buffer.getvalue()

    def _decode(self, data: bytes) -> UnderlyingModelT:
        # joblib files are pickles: loading one can run any code in it, and joblib has no restricted mode
        # like torch's weights_only=True, so the file must come from a trusted source, see BaseModel.load()
        return joblib.load(io.BytesIO(data))

    def _restore_state(self, state: UnderlyingModelT) -> None:
        self.model = state
