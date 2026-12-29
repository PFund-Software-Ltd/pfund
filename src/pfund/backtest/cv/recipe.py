from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, TypedDict, cast

if TYPE_CHECKING:
    from pfund_blocks.resolution import Resolution

    class DatasetSplitsDict(TypedDict, total=False):
        train: float
        val: float
        test: float
        # cross-validation folds over everything before the test tail,
        # only combined with `test`, e.g. {"test": 0.1, "folds": WalkForward()}
        folds: CrossValidator

    # the user-facing way to say how to split the dataset, interpreted by SplitRecipe.from_input():
    # - int: 3 digits read as train/val/test weights, e.g. 721 is 70/20/10.
    # - dict: at least 2 of train/val/test, a missing third
    #   ratio takes the remainder. Or test + folds: a sealed test tail, then
    #   cross-validation folds over the rest (trainval).
    # - Holdout / CrossValidator: a method, passed through as is.
    type DatasetSplitsInput = int | DatasetSplitsDict | Holdout | CrossValidator

import importlib
import inspect
import json
import math

from pydantic import (
    BaseModel as PydanticModel,
    ConfigDict,
    field_serializer,
    field_validator,
    model_validator,
)

from pfund.backtest.cv.cross_validation import CrossValidator
from pfund.backtest.cv.holdout import Holdout


class SplitRecipe(PydanticModel):
    """pfund's interpretation of DatasetSplitsInput: how to split a dataset, in one canonical form, bound to no data.

    DatasetSplits applies it to a data range: DatasetSplits(recipe, data_start=..., data_end=...).
    """

    # CrossValidator is a Protocol, e.g. an sklearn splitter, validated by isinstance()
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    # how trainval is folded: a Holdout (one fold) or a CrossValidator (its own folds),
    # stored as its class path and constructor parameters, see _method_to_dict()
    method: Holdout | CrossValidator
    # ratio of the sealed test tail under cross-validation, carved before folding;
    # None under holdout, a Holdout carries its own test ratio
    cv_test: float | None = None
    # bar size of the grid the splits are cut on, e.g. "1d"
    split_resolution: str

    @field_validator("method", mode="before")
    @classmethod
    def _rebuild_method(cls, method: Any) -> Any:
        """Rebuilds the method from its stored form, e.g. when a stamp is read back."""
        if isinstance(method, dict):
            return _method_from_dict(cast("dict[str, Any]", method))
        return method

    @field_validator("method")
    @classmethod
    def _require_reproducible(
        cls, method: Holdout | CrossValidator
    ) -> Holdout | CrossValidator:
        """Rejects a method whose folds couldn't be rebuilt from the recipe, when the recipe is created.

        - a random splitter without an int seed: e.g. sklearn's KFold(shuffle=True) and ShuffleSplit
          draw their folds with random_state, None (or a RandomState, whose state changes as it's used)
          gives different folds each time.
        - a method that can't be stored and rebuilt with the same parameters, see _method_to_dict().
        """
        # sklearn splitters with a random_state are random unless shuffle=False, e.g. KFold, ShuffleSplit
        is_random = hasattr(method, "random_state") and getattr(method, "shuffle", True)
        has_seed = isinstance(getattr(method, "random_state", None), int)
        if is_random and not has_seed:
            raise ValueError(
                f"{method!r} splits randomly without a seed, so its folds can't be reproduced; "
                + "set random_state to an int, e.g. random_state=42"
            )
        stored = _method_to_dict(method)
        if _method_to_dict(_method_from_dict(stored)) != stored:
            raise ValueError(
                f"{method!r} isn't rebuilt with the same parameters from {stored}, "
                + "so its folds can't be reproduced"
            )
        return method

    @model_validator(mode="after")
    def _require_cv_test(self) -> Self:
        """Requires cv_test under cross-validation and rejects it under holdout, where the Holdout carries its own."""
        if self.is_holdout and self.cv_test is not None:
            raise ValueError(
                f"cv_test={self.cv_test} is only for cross-validation, a Holdout carries its own test ratio"
            )
        if not self.is_holdout and self.cv_test is None:
            raise ValueError("cv_test is required under cross-validation")
        return self

    @field_serializer("method")
    def _serialize_method(self, method: Holdout | CrossValidator) -> dict[str, Any]:
        return _method_to_dict(method)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SplitRecipe):
            return NotImplemented
        # method may be an sklearn splitter (no __eq__), compare its canonical serialized form
        return (
            _method_to_dict(self.method) == _method_to_dict(other.method)
            and self.cv_test == other.cv_test
            and self.split_resolution == other.split_resolution
        )

    def __hash__(self) -> int:
        # consistent with __eq__: hash the method's canonical serialized form, not the object
        method = json.dumps(_method_to_dict(self.method), sort_keys=True)
        return hash((method, self.cv_test, self.split_resolution))

    @classmethod
    def from_input(
        cls, dataset_splits: DatasetSplitsInput, *, split_resolution: str | Resolution
    ) -> SplitRecipe:
        """Interprets the user's int / dict / Holdout / CrossValidator, see DatasetSplitsInput.

        Args:
            dataset_splits: the user's input.
            split_resolution: bar size of the grid the splits are cut on, from the backtest engine settings.

        Examples:
            >>> SplitRecipe.from_input(721, split_resolution="1d").method
            Holdout(train=0.7, val=0.2, test=0.1)

            A missing third ratio takes the remainder:

            >>> SplitRecipe.from_input({"train": 0.5, "val": 0.25}, split_resolution="1d").method
            Holdout(train=0.5, val=0.25, test=0.25)

            Cross-validation, after a sealed test tail:

            >>> from pfund.backtest.cv.cross_validation import WalkForward
            >>> splits = {"test": 0.1, "folds": WalkForward(n_splits=3)}
            >>> recipe = SplitRecipe.from_input(splits, split_resolution="1d")
            >>> recipe.label, recipe.cv_test
            ('WalkForward', 0.1)
        """
        from pfund_blocks.resolution import Resolution

        cv_test, method = _parse(dataset_splits)
        return cls(
            method=method,
            cv_test=cv_test,
            split_resolution=repr(Resolution(split_resolution)),
        )

    @property
    def is_holdout(self) -> bool:
        return isinstance(self.method, Holdout)

    @property
    def label(self) -> str:
        """A short, readable name of the split method, for a component's split dir name, e.g. split=721_1d.

        A holdout reads as its train/val/test ratios: the dataset_splits shorthand when it's exact,
        e.g. "721" (70/20/10), "100" (100% train), otherwise the percentages, e.g. "75-15-10", "72.5-17.5-10".
        Cross-validation reads as the splitter's class name, e.g. "WalkForward".
        """
        if not isinstance(self.method, Holdout):
            return type(self.method).__name__
        # rounded to drop float noise, e.g. 0.7 * 100 = 70.00000000000001
        percents = [
            round(ratio * 100, 6)
            for ratio in (self.method.train, self.method.val, self.method.test)
        ]
        if percents == [100, 0, 0]:
            return "100"
        if all(percent % 10 == 0 for percent in percents):
            return "".join(str(int(percent // 10)) for percent in percents)
        return "-".join(f"{percent:g}" for percent in percents)


def _method_to_dict(method: Holdout | CrossValidator) -> dict[str, Any]:
    """The method as its class path and constructor parameters, e.g.
    {"type": "sklearn.model_selection._split:KFold", "params": {"n_splits": 3, "shuffle": True, "random_state": 42}}.

    The parameters are read back as attributes of the same name, the convention of
    dataclasses (Holdout, WalkForward) and sklearn splitters.

    Raises:
        ValueError: the method's class can't be imported, or its parameters can't be read or stored as JSON.
    """
    method_type = type(method)
    # e.g. a class defined inside a function can't be imported to rebuild it
    is_importable = "<locals>" not in method_type.__qualname__
    if not is_importable:
        raise ValueError(
            f"{method_type.__qualname__} can't be rebuilt, define it at a module's top level"
        )
    params: dict[str, Any] = {}
    for name, param in inspect.signature(method_type).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise ValueError(
                f"{method!r} takes *{name}, its parameters can't be stored to rebuild it"
            )
        if not hasattr(method, name):
            raise ValueError(
                f"{method!r} has no attribute {name!r} for its parameter {name!r}, "
                + "its parameters can't be stored to rebuild it"
            )
        params[name] = getattr(method, name)
    try:
        json.dumps(params)
    except TypeError as err:
        raise ValueError(
            f"{method!r} has parameters that can't be stored as JSON: {params}"
        ) from err
    return {
        "type": f"{method_type.__module__}:{method_type.__qualname__}",
        "params": params,
    }


def _method_from_dict(stored: dict[str, Any]) -> Holdout | CrossValidator:
    """Rebuilds a method stored by _method_to_dict()."""
    module_name, qualname = stored["type"].split(":")
    method_type: Any = importlib.import_module(module_name)
    for name in qualname.split("."):
        method_type = getattr(method_type, name)
    return method_type(**stored["params"])


def _parse(
    dataset_splits: DatasetSplitsInput,
) -> tuple[float | None, Holdout | CrossValidator]:
    """The cross-validation test ratio and the method; None under holdout, a Holdout carries its own test ratio."""
    if isinstance(dataset_splits, Holdout):
        return None, dataset_splits
    if isinstance(dataset_splits, CrossValidator):
        return 0.0, dataset_splits
    if isinstance(dataset_splits, bool):
        raise TypeError("`dataset_splits` must not be a bool")
    if isinstance(dataset_splits, int):
        return None, _parse_int(dataset_splits)
    if isinstance(dataset_splits, dict):
        return _parse_dict(dataset_splits)
    raise TypeError(
        "`dataset_splits` must be an int, a dict, Holdout, or an "
        + f"sklearn-compatible cross-validator, got {type(dataset_splits)}"
    )


def _parse_int(dataset_splits: int) -> Holdout:
    if not 100 <= dataset_splits <= 999:
        raise ValueError(
            "`dataset_splits` int must be 3 digits, e.g. "
            + f'"721" means 70% train, 20% val, 10% test, but got {dataset_splits}'
        )
    digits = [int(digit) for digit in str(dataset_splits)]
    total = sum(digits)
    return Holdout(
        train=digits[0] / total,
        val=digits[1] / total,
        test=digits[2] / total,
    )


def _parse_dict(
    splits: DatasetSplitsDict,
) -> tuple[float | None, Holdout | CrossValidator]:
    """Either test + folds, or holdout ratios (validated by ``Holdout``)."""
    if "folds" in splits:
        unknown_keys = set(splits) - {"test", "folds"}
        if unknown_keys:
            raise ValueError(
                "`dataset_splits` dict with 'folds' only takes 'test', "
                + f"got {sorted(unknown_keys)}"
            )
        test = splits.get("test", 0.0)
        if isinstance(test, bool) or not isinstance(test, (int, float)):
            raise TypeError(f"test ratio must be a number, got {type(test)}")
        if not 0 <= test < 1:
            raise ValueError(f"test ratio must be in [0, 1), got {test}")
        folds = splits["folds"]
        if not isinstance(folds, CrossValidator):
            raise TypeError(
                "'folds' must be an sklearn-compatible cross-validator, "
                + f"got {type(folds)}"
            )
        return float(test), folds

    unknown_keys = set(splits) - {"train", "val", "test"}
    if unknown_keys:
        raise ValueError(
            "`dataset_splits` dict contains unsupported key(s): "
            + f"{sorted(unknown_keys)}"
        )

    all_ratios = {
        "train": splits.get("train"),
        "val": splits.get("val"),
        "test": splits.get("test"),
    }
    provided = {name: ratio for name, ratio in all_ratios.items() if ratio is not None}
    if len(provided) < 2:
        raise ValueError(
            "`dataset_splits` dict must provide at least 2 of "
            + f"'train'/'val'/'test', but got {sorted(provided)}"
        )

    if len(provided) == 2:
        missing = next(name for name in all_ratios if name not in provided)
        try:
            remainder = 1.0 - sum(provided.values())
        except TypeError:
            remainder = 0.0  # a non-number ratio, which Holdout reports below
        if remainder < 0.0 and not math.isclose(remainder, 0.0, abs_tol=1e-12):
            raise ValueError(
                "`dataset_splits` ratios sum to more than 1.0, cannot derive "
                + f"'{missing}' from {provided}"
            )
        provided[missing] = max(0.0, remainder)
    return None, Holdout(**provided)
