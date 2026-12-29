from __future__ import annotations

from typing import Any, Protocol, cast, runtime_checkable

from collections.abc import Iterator
from dataclasses import dataclass


@runtime_checkable
class CrossValidator(Protocol):
    """Minimal sklearn-compatible splitter interface."""

    def get_n_splits(
        self,
        X: object | None = None,
        y: object | None = None,
        groups: object | None = None,
    ) -> int: ...

    # index arrays are typed Any: sklearn yields numpy ndarrays, and this is an
    # external contract we adapt rather than own.
    def split(
        self, X: object, y: object | None = None, groups: object | None = None
    ) -> Iterator[tuple[Any, Any]]: ...


@dataclass(frozen=True)
class WalkForward(CrossValidator):
    """Walk-forward splits for ordered time-series samples.

    Expanding train windows by default, rolling with ``max_train_size``.
    The arguments and split behavior follow sklearn's ``TimeSeriesSplit``,
    except that its per-fold ``test_size`` is named ``val_size`` here: the
    held-out window of each fold is the validation set, and the final test
    tail comes from ``{"test": ..., "folds": WalkForward()}``, not from the folds.
    ``DatasetSplits`` runs it on the split grid of everything before the test tail,
    so every component shares the same fold boundaries.

    Examples:
        >>> for train, val in WalkForward(n_splits=3).split(range(8)):
        ...     print(train.tolist(), val.tolist())
        [0, 1] [2, 3]
        [0, 1, 2, 3] [4, 5]
        [0, 1, 2, 3, 4, 5] [6, 7]

        A rolling train window, with a bar left out before each val set:

        >>> walk_forward = WalkForward(n_splits=3, max_train_size=2, val_size=1, gap=1)
        >>> for train, val in walk_forward.split(range(8)):
        ...     print(train.tolist(), val.tolist())
        [2, 3] [5]
        [3, 4] [6]
        [4, 5] [7]
    """

    n_splits: int = 5
    max_train_size: int | None = None
    val_size: int | None = None
    gap: int = 0

    def __post_init__(self) -> None:
        self._validate_positive_int("n_splits", self.n_splits, minimum=2)
        if self.max_train_size is not None:
            self._validate_positive_int("max_train_size", self.max_train_size)
        if self.val_size is not None:
            self._validate_positive_int("val_size", self.val_size)
        self._validate_positive_int("gap", self.gap, minimum=0)

    @staticmethod
    def _validate_positive_int(name: str, value: int, *, minimum: int = 1) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {type(value)}")
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {value}")

    def _make_splitter(self) -> CrossValidator:
        try:
            from sklearn.model_selection import TimeSeriesSplit
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required to use WalkForward; "
                + "install pfund with the 'sklearn' extra"
            ) from exc

        return cast(
            "CrossValidator",
            TimeSeriesSplit(
                n_splits=self.n_splits,
                max_train_size=self.max_train_size,
                test_size=self.val_size,
                gap=self.gap,
            ),
        )

    def split(
        self,
        X: object,
        y: object | None = None,
        groups: object | None = None,
    ) -> Iterator[tuple[Any, Any]]:
        return self._make_splitter().split(X, y, groups)

    def get_n_splits(
        self,
        X: object | None = None,
        y: object | None = None,
        groups: object | None = None,
    ) -> int:
        _ = X, y, groups
        return self.n_splits
