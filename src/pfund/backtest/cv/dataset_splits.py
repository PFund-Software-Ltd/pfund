from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Self

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame
    from numpy.typing import NDArray

    from pfund.backtest.cv.cross_validation import CrossValidator

import datetime
from dataclasses import dataclass

import narwhals as nw
import numpy as np
from pfund_blocks.resolution import Resolution
from pfund_kit.style import TextStyle, cprint
from pydantic import BaseModel as PydanticModel, ConfigDict, model_validator

from pfund.backtest.cv.holdout import Holdout, _round_half_up
from pfund.backtest.cv.recipe import SplitRecipe

type SplitPart = Literal["train", "val", "trainval", "test"]
type FoldNum = int


@dataclass(frozen=True)
class Fold:
    """One train/val cut, as positions on the split grid."""

    train: NDArray[np.int64]
    val: NDArray[np.int64]


class DatasetSplits:
    """A ``SplitRecipe`` applied once to the engine's data range.

    The data range is laid out as a grid at the recipe's ``split_resolution``, one sample per
    grid bar. A sealed ``test`` tail is carved first, then ``folds`` are cut over
    everything before it (``trainval``): a holdout is a single fold, a
    cross-validator yields its own folds. Every part is a set of grid positions,
    so it holds whatever a fold needs (gaps, non-contiguous train, ...).

    Components never split themselves; each one maps its own rows onto the grid
    with ``row_indices``. All components share the same boundaries, so a bar
    never lands on different sides of a cut in different components.

    Examples:
        >>> import datetime
        >>> dataset_splits = DatasetSplits(
        ...     SplitRecipe.from_input(721, split_resolution="1d"),
        ...     data_start=datetime.date(2025, 1, 1),
        ...     data_end=datetime.date(2025, 1, 10),
        ... )
        >>> for part in ("train", "val", "test"):
        ...     for start, end in dataset_splits.intervals(part):
        ...         print(part, start.date(), "to", end.date())  # end is exclusive
        train 2025-01-01 to 2025-01-08
        val 2025-01-08 to 2025-01-10
        test 2025-01-10 to 2025-01-11
    """

    def __init__(
        self,
        recipe: SplitRecipe,
        *,
        data_start: datetime.date,
        data_end: datetime.date,
    ):
        """
        Args:
            recipe: how to split, see ``SplitRecipe.from_input()`` for the user's input.
            data_start: first date of the engine's data range.
            data_end: last date of the engine's data range, inclusive.
        """
        self.recipe = recipe
        self.data_start = data_start
        self.data_end = data_end
        self.split_resolution = Resolution(recipe.split_resolution)
        self.grid: NDArray[np.datetime64] = _make_grid(
            data_start, data_end, self.split_resolution
        )
        self.grid_end = np.datetime64(data_end + datetime.timedelta(days=1), "us")
        num_times = len(self.grid)
        if isinstance(recipe.method, Holdout):
            self.test, self.folds = _cut_holdout(recipe.method, num_times)
        else:
            # set under cross-validation, see SplitRecipe._require_cv_test()
            assert recipe.cv_test is not None
            self.test, self.folds = _cut_folds(recipe.method, recipe.cv_test, self.grid)

    @property
    def is_holdout(self) -> bool:
        return self.recipe.is_holdout

    @property
    def num_folds(self) -> int:
        return len(self.folds)

    def is_training_set_only(self) -> bool:
        """True if the whole grid is the train set, e.g. ``dataset_splits=100`` (the default),
        or a holdout whose val and test round to empty.

        With one part only, the split in use is known without engine.use_split(): it's ``train``.
        """
        return self.is_holdout and self.test.size == 0 and self.folds[0].val.size == 0

    def normalize_split(
        self, part: SplitPart, fold: FoldNum | None = None
    ) -> tuple[SplitPart, FoldNum | None]:
        """The split in its one form: a holdout's ``train``/``val`` without a fold is fold 0, its only fold.

        So the same split is always the same value, e.g. in the active split, the data hash and TrainedOn.
        """
        if part in ("train", "val") and fold is None and self.is_holdout:
            return part, 0
        return part, fold

    def positions(
        self, part: SplitPart, fold: FoldNum | None = None
    ) -> NDArray[np.int64]:
        """Grid positions of one split part.

        Args:
            part: ``train``/``val`` of a fold, ``trainval`` (everything before
                test) or ``test``.
            fold: required for ``train``/``val`` under cross-validation,
                optional (only 0) under holdout, not allowed otherwise.
        """
        part, fold = self.normalize_split(part, fold)
        if part in ("trainval", "test"):
            if fold is not None:
                raise ValueError(f"'{part}' does not take a fold, got fold={fold}")
            if part == "test":
                return self.test
            trainval_end = len(self.grid) - len(self.test)
            return np.arange(trainval_end, dtype=np.int64)
        if part not in ("train", "val"):
            raise ValueError(
                f"part must be 'train', 'val', 'trainval' or 'test', got {part!r}"
            )
        if fold is None:
            raise ValueError(
                f"'{part}' needs fold= under cross-validation, "
                + f"e.g. fold=0..{self.num_folds - 1}"
            )
        if not 0 <= fold < self.num_folds:
            raise IndexError(
                f"fold must be in 0..{self.num_folds - 1}, got fold={fold}"
            )
        return getattr(self.folds[fold], part)

    def to_dict(self) -> dict[str, Any]:
        """Describe the resolved split grid and intervals for every fold."""
        return {
            "resolution": repr(self.split_resolution),
            "is_holdout": self.is_holdout,
            "test": self.intervals("test"),
            "folds": [
                {
                    "train": self.intervals("train", fold),
                    "val": self.intervals("val", fold),
                }
                for fold in range(self.num_folds)
            ],
        }

    def intervals(
        self, part: SplitPart, fold: FoldNum | None = None
    ) -> list[tuple[datetime.datetime, datetime.datetime]]:
        """Time intervals of one split part, ``[start, end)``, one per contiguous run of its grid bars.

        A cross-validation fold may have gaps (e.g. a purged k-fold's train), hence a list.
        """
        positions = np.sort(self.positions(part, fold))
        if positions.size == 0:
            return []
        breaks = np.flatnonzero(np.diff(positions) != 1)
        run_starts = positions[np.r_[0, breaks + 1]]
        run_ends = positions[np.r_[breaks, positions.size - 1]]
        num_times = len(self.grid)
        return [
            (
                self.grid[start].item(),
                (self.grid[end + 1] if end + 1 < num_times else self.grid_end).item(),
            )
            for start, end in zip(run_starts, run_ends, strict=True)
        ]

    def row_indices(
        self, X: IntoDataFrame, part: SplitPart, fold: FoldNum | None = None
    ) -> NDArray[np.int64]:
        """Positions of the rows of ``X`` that fall in one split part.

        Each row belongs to the grid bar its ``date`` lies in.
        """
        dates = nw.from_native(X).get_column("date").to_numpy()
        # NaT makes min()/max() NaT, which would slip past the range check below
        if np.isnat(dates).any():
            raise ValueError("X has rows with a missing date")
        if len(dates) and (dates.min() < self.grid[0] or dates.max() >= self.grid_end):
            raise ValueError("X has rows outside the engine's data range")
        positions = self.positions(part, fold)
        row_bars = np.searchsorted(self.grid, dates, side="right") - 1
        in_part = np.zeros(len(self.grid), dtype=bool)
        in_part[positions] = True
        return np.flatnonzero(in_part[row_bars]).astype(np.int64)


class DataSelection(PydanticModel):
    """Which slice of data an artifact was produced on: a date range, and in backtesting its split."""

    model_config = ConfigDict(frozen=True)

    # the engine's data range (data_end inclusive); None when open-ended (e.g. live trading without data_range)
    data_start: datetime.date | None = None
    data_end: datetime.date | None = None
    # how the data range was split in backtesting; None outside backtesting
    split_recipe: SplitRecipe | None = None
    # the split part in use (None = nosplit, whole range, or outside backtesting)
    part: SplitPart | None = None
    # the fold of a train/val set (0 under holdout), None for trainval/test/nosplit, see DatasetSplits.normalize_split()
    fold: FoldNum | None = None

    @model_validator(mode="after")
    def _validate_selection(self) -> Self:
        if (
            self.data_start is not None
            and self.data_end is not None
            and self.data_start > self.data_end
        ):
            raise ValueError(
                f"data_start ({self.data_start}) must be <= data_end ({self.data_end})"
            )
        if self.part is None and self.fold is not None:
            raise ValueError(f"fold requires a split part, got fold={self.fold}")
        if self.part in ("trainval", "test") and self.fold is not None:
            raise ValueError(f"{self.part!r} takes no fold, got fold={self.fold}")
        if self.part in ("train", "val") and (self.fold is None or self.fold < 0):
            raise ValueError(
                f"{self.part!r} requires a non-negative fold, got fold={self.fold}"
            )
        return self


class TrainedOn(DataSelection):
    """The rows a model was trained on, stamped on its model and checkpoint artifacts, enough to rebuild them.

    The engine's data range alone doesn't say it: a model trained on the train set of
    T1-T100 only saw e.g. T1-T70, see BacktestModelMixin._resolve_trained_on_for_save().
    The data range and the split recipe rebuild the split, see build_dataset_splits(),
    part and fold pick the rows in it, intervals is a snapshot of those rows.
    """

    # the engine's data range the split was cut over, data_end inclusive
    data_start: datetime.date
    data_end: datetime.date
    # how the data range was split
    split_recipe: SplitRecipe
    # the split part in use, set by engine.use_split() or the default 100% train
    part: Literal["train", "trainval"]
    # [start, end) of each contiguous run of the rows, a cross-validation fold may have gaps.
    # derivable from the fields above, stored as what the split code produced when the model was trained
    intervals: tuple[tuple[datetime.datetime, datetime.datetime], ...]

    @model_validator(mode="after")
    def _validate_intervals(self) -> Self:
        for start, end in self.intervals:
            if start >= end:
                raise ValueError(f"interval start ({start}) must be < end ({end})")
        return self

    @classmethod
    def from_dataset_splits(
        cls,
        dataset_splits: DatasetSplits,
        part: Literal["train", "trainval"],
        fold: FoldNum | None = None,
    ) -> Self:
        """Builds the TrainedOn entry for `part` (and `fold`) of `dataset_splits`."""
        _, fold = dataset_splits.normalize_split(part, fold)
        return cls(
            data_start=dataset_splits.data_start,
            data_end=dataset_splits.data_end,
            split_recipe=dataset_splits.recipe,
            part=part,
            fold=fold,
            intervals=tuple(dataset_splits.intervals(part, fold)),
        )

    def build_dataset_splits(self) -> DatasetSplits:
        """Rebuilds the split the model was trained under, e.g. to find the val set of its fold."""
        return DatasetSplits(
            self.split_recipe, data_start=self.data_start, data_end=self.data_end
        )

    def __str__(self) -> str:
        # e.g. "train set (fold 2) [2026-07-01 00:00:00, 2026-07-05 00:00:00) of data range [2026-07-01 00:00:00, 2026-07-08 00:00:00), split on a 1d grid"
        show_fold = self.fold is not None and not self.split_recipe.is_holdout
        fold = f" (fold {self.fold})" if show_fold else ""
        intervals = ", ".join(f"[{start}, {end})" for start, end in self.intervals)
        data_start = datetime.datetime.combine(self.data_start, datetime.time())
        data_end = datetime.datetime.combine(
            self.data_end, datetime.time()
        ) + datetime.timedelta(days=1)
        return (
            f"{self.part} set{fold} {intervals} "
            + f"of data range [{data_start}, {data_end}), split on a {self.split_recipe.split_resolution} grid"
        )


def _make_grid(
    data_start: datetime.date, data_end: datetime.date, split_resolution: Resolution
) -> NDArray[np.datetime64]:
    """Bar start times at ``split_resolution`` over the inclusive date range."""
    if not split_resolution.is_bar():
        raise ValueError(
            f"split_resolution must be a bar resolution, got {split_resolution!r}"
        )
    start = np.datetime64(data_start, "us")
    end = np.datetime64(data_end + datetime.timedelta(days=1), "us")
    step = np.timedelta64(split_resolution.to_seconds(), "s")
    grid = np.arange(start, end, step)
    if len(grid) == 0:
        raise ValueError("cannot split an empty data range")
    return grid


def _cut_holdout(
    holdout: Holdout, num_times: int
) -> tuple[NDArray[np.int64], tuple[Fold, ...]]:
    """Ratios are of the whole grid, test is what is left after train and val."""
    train_end = _round_half_up(holdout.train * num_times)
    val_end = _round_half_up((holdout.train + holdout.val) * num_times)
    if train_end <= 0:
        raise ValueError(
            "resulting training set is empty "
            + f"(train ratio {holdout.train:.3f} over {num_times} grid bars); "
            + "use a larger `data_range`, a finer split_resolution or a higher train ratio"
        )
    for name, ratio, size in (
        ("validation", holdout.val, val_end - train_end),
        ("test", holdout.test, num_times - val_end),
    ):
        if ratio > 0 and size <= 0:
            cprint(
                f"{name} set is EMPTY: the data range is split into only {num_times} bars "
                + f"(one per split_resolution), and {ratio:.0%} of {num_times} bars rounds to 0; "
                + f"use a larger `data_range`, a finer split_resolution or a higher {name} ratio "
                + f"to avoid having an empty {name} set",
                style=TextStyle.BOLD,
            )
    fold = Fold(
        train=np.arange(train_end, dtype=np.int64),
        val=np.arange(train_end, val_end, dtype=np.int64),
    )
    return np.arange(val_end, num_times, dtype=np.int64), (fold,)


def _cut_folds(
    cross_validator: CrossValidator, test_ratio: float, grid: NDArray[np.datetime64]
) -> tuple[NDArray[np.int64], tuple[Fold, ...]]:
    """Carve the test tail, then let the cross-validator fold the rest."""
    num_times = len(grid)
    trainval_end = num_times - _round_half_up(test_ratio * num_times)
    if trainval_end <= 0:
        raise ValueError(
            "nothing is left before the test tail "
            + f"(test ratio {test_ratio:.3f} over {num_times} grid bars)"
        )
    folds = tuple(
        Fold(
            train=_to_positions(train, trainval_end, f"fold {index} train"),
            val=_to_positions(val, trainval_end, f"fold {index} val"),
        )
        for index, (train, val) in enumerate(cross_validator.split(grid[:trainval_end]))
    )
    if not folds:
        raise ValueError("cross-validator produced no folds")
    for index, fold in enumerate(folds):
        if np.intersect1d(fold.train, fold.val).size:
            raise ValueError(f"fold {index}: train and val overlap")
    return np.arange(trainval_end, num_times, dtype=np.int64), folds


def _to_positions(positions: Any, trainval_end: int, name: str) -> NDArray[np.int64]:
    positions = np.asarray(positions)
    if positions.ndim != 1 or positions.size == 0:
        raise ValueError(f"{name} positions must be a non-empty 1-D array")
    if not np.issubdtype(positions.dtype, np.integer):
        raise TypeError(f"{name} positions must be integers")
    if np.any(positions < 0) or np.any(positions >= trainval_end):
        raise IndexError(f"{name} positions fall outside trainval")
    if np.unique(positions).size != positions.size:
        raise ValueError(f"{name} positions must not contain duplicates")
    return np.sort(positions).astype(np.int64)
