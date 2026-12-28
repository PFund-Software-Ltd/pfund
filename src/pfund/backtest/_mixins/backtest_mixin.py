from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Self, cast, override

if TYPE_CHECKING:
    from pfund_blocks.datas import BarData, BaseData, MarketData
    from pfund_blocks.resolution import Resolution
    from pfund_blocks.typing import TradingVenue

    from pfund.backtest.cv.dataset_splits import DatasetSplits, FoldNum, SplitPart
    from pfund.components.actor_proxy import ActorProxy
    from pfund.components.features.feature_base import Transformation
    from pfund.components.models.model_base import Prediction
    from pfund.data_config import DataConfig
    from pfund.engines.contexts.backtest_engine_context import BacktestEngineContext
    from pfund.engines.settings.backtest_engine_settings import BacktestEngineSettings
    from pfund.typing import (
        BaseFeature,
        BaseModel,
        Component,
        ComponentName,
    )

from pathlib import Path

import polars as pl
from pfund_blocks.enums import DataCategory
from pfund_kit.style import RichColor, TextStyle

from pfund.backtest._mixins.portfolio_backtest_mixin import PortfolioBacktestMixin
from pfund.backtest._mixins.product_backtest_mixin import ProductBacktestMixin
from pfund.backtest.cv.indexing import SplittableData, take_rows
from pfund.components._mixins.component_mixin import ComponentMixin
from pfund.enums import ArtifactType, BacktestMode
from pfund.errors import StaleArtifactError
from pfund.signals import Signals

_DF_PROP_NAMES: dict[str, str] = {
    "data": "data_df",
    "features": "X",
    "signals": "signals_df",
    "trading": "df",
    "full": "full_df",
}


class BacktestDataFrame(ProductBacktestMixin, PortfolioBacktestMixin, pl.DataFrame):
    """Annotation-only type: at runtime the df is a plain native DataFrame
    whose class has the backtest methods attached by _preprocess_for_vectorized_backtest().

    Wrap the df in the strategy's backtest(X) so type checkers see the backtest methods:

        def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
            X = X.with_columns(...)
            return (
                pf.BacktestDataFrame(X)
                .create_signal(...)
                .open_position(...)
                .close_position(...)
                .backtest()
            )
    """

    def __new__(cls, df: pl.DataFrame) -> Self:
        # no-op at runtime: returns df itself (not an instance of cls, so
        # pl.DataFrame.__init__ never runs, nothing is constructed or copied)
        return cast("Self", df)

    # Both mixins define backtest() with different signatures; at runtime only
    # one is attached (by create_signal() or create_weight()). This merged stub
    # accepts both call shapes: product mode takes no args, portfolio mode uses them.
    def backtest(
        self,
        initial_capital: float = 1_000_000,
        compound: bool = True,
        check: bool = True,
    ) -> Self:
        raise NotImplementedError("BacktestDataFrame is an annotation-only type.")


class BacktestMixin(ComponentMixin):
    """Backtest behavior layered over a component.

    Subclassed per component type (BacktestModelMixin, BacktestStrategyMixin,
    BacktestFeatureMixin), which `_adopt()` mixes in as the first base of the
    component's class, e.g. ``(BacktestModelMixin, MyModel)``, so its overrides
    precede the component's and its ``super()`` calls resolve to the component
    class next in the MRO.
    """

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        # A backtest class never runs __init__: _adopt() swaps __class__ on an
        # already-constructed component, so an __init__ here would silently never run.
        # Backtest state belongs in _init_backtest_state() instead.
        assert "__init__" not in vars(cls), (
            f"{cls.__name__} must not define __init__(), put backtest state in _init_backtest_state()"
        )

    def __mixin_post_init__(self, *args: Any, **kwargs: Any):
        # A backtest component is never constructed directly: the user's component is
        # created (and post-initialized) under its own class, then adopted in place via
        # _adopt(), which swaps __class__ and calls _init_backtest_state() instead.
        # Reaching here means something constructed a backtest class directly,
        # bypassing _adopt().
        raise RuntimeError(
            f"{type(self).__name__} must be created via BacktestMixin._adopt(), not constructed directly"
        )

    def _init_backtest_state(self) -> None:
        # top components are the ones added by engine.add_strategy/model/feature()
        self._is_backtestee = False
        # the trading df over the whole data range, kept by _use_split() while X holds one split
        self._unsplit_trading_df: pl.DataFrame | None = None

    @classmethod
    def _adopt[C: Component](cls, component: C) -> C:
        """Turns an already-constructed component into its backtesting version, in place.

        The component keeps its identity and state (name, source artifact path, etc.),
        only its class is swapped to a backtest class built from ``(cls, type(component))``,
        e.g. ``(BacktestModelMixin, MyModel)``. A new backtest class is built per adopted
        instance (no caching), so two adopted ``MyModel`` instances have different types.

        Args:
            component: the component to adopt. Returned as is if already adopted,
                e.g. the same instance shared by two parents.

        Returns:
            The same component object, now an instance of the backtest class.
        """
        if isinstance(component, BacktestMixin):
            return component
        Component = type(component)
        # built with the component's metaclass (MetaModel etc.), like a class statement would.
        # __name__/__qualname__ make it look like the component's own class in logs/errors,
        # __module__ marks it as a pfund class, so the metaclass doesn't treat it as user-defined
        Backtest = type(Component)(
            Component.__name__,
            (cls, Component),
            {
                "__module__": cls.__module__,
                "__qualname__": Component.__qualname__,
                "__wrapped__": Component,
            },
        )
        # a class swap can't be typed: ty types __class__ as type[C], while Backtest is a
        # subclass of type(component) built at runtime
        cast("Any", component).__class__ = Backtest
        cast("BacktestMixin", component)._init_backtest_state()
        return component

    def set_as_backtestee(self):
        self._is_backtestee = True

    @property
    def context(self) -> BacktestEngineContext:  # ty: ignore[incompatible-property-override]
        assert self._context is not None, "context is not set"
        return cast("BacktestEngineContext", self._context)

    @property
    def settings(self) -> BacktestEngineSettings:  # ty: ignore[incompatible-property-override]
        return self.context.settings

    @property
    def backtest_mode(self) -> BacktestMode:
        return self.context.mode

    @property
    def dataset_splits(self) -> DatasetSplits:
        return self.context.dataset_splits

    @property
    def active_split(self) -> tuple[SplitPart, FoldNum | None]:
        return self.context.active_split

    @override
    def get_df(
        self,
        *,
        kind: Literal["data", "features", "signals", "trading", "full"] = "full",
        data_category: DataCategory | str | None = DataCategory.MARKET_DATA,
        window_size: int | None = None,
    ) -> pl.DataFrame:
        """Reads one of this component's dataframes, enforcing the active dataset split after build.

        Once built under a multi-part ``dataset_splits`` (one with val or test), every df kind requires
        ``engine.use_split()`` so val/test rows cannot leak into feature or target engineering (e.g. via
        ``model.df["close"].shift(-1)``). Inside ``use_split()``, every kind — including ``data_df`` and
        ``full_df`` — is sliced to the active split. During build, dfs remain readable over the whole range.
        """
        if self._is_built and self.context._active_split is None:
            prop = _DF_PROP_NAMES.get(kind, f"get_df(kind={kind!r})")
            raise RuntimeError(
                f"{self.name}.{prop} needs a dataset split, call engine.use_split() first"
            )
        if (
            kind == "data"
            and self._is_built
            and not self.dataset_splits.is_training_set_only()
        ):
            from pfund.components.bar_dataframe import tail_bars

            part, fold = self.context.active_split
            df = super().get_df(
                kind="data", data_category=data_category, window_size=None
            )
            rows = self.dataset_splits.row_indices(df, part, fold)
            df = take_rows(df, rows)
            return df if window_size is None else tail_bars(df, window_size)
        return super().get_df(
            kind=kind, data_category=data_category, window_size=window_size
        )

    def _assert_split_resolution(self) -> None:
        """Raises if split boundaries could fall inside one of this component's bars."""
        from pfund_blocks.resolution import Resolution

        # no cut inside the data range, so no bar can straddle one
        if self.dataset_splits.is_training_set_only():
            return
        split_resolution = Resolution(self.settings.split_resolution)
        if split_resolution > self.resolution:
            raise ValueError(
                f"split_resolution {split_resolution!r} is finer than {self.component_type} "
                + f"'{self.name}' resolution {self.resolution!r}; a split boundary would fall "
                + "inside a bar, set split_resolution in the backtest engine settings "
                + "to be equal to or coarser than every component's resolution"
            )

    def _get_trading_df(self) -> pl.DataFrame:
        """The trading df over the whole data range, whether or not use_split() has sliced it."""
        if self._unsplit_trading_df is not None:
            return self._unsplit_trading_df
        return self.store.get_df(kind="trading")

    def _take_split[DataT: SplittableData](
        self, data: DataT, part: SplitPart, fold: FoldNum | None = None
    ) -> DataT | None:
        """Rows of ``data`` in one split part, None if empty.

        ``data`` is row-aligned with the unsplit trading df, whose dates map its rows onto the split grid,
        so the result doesn't depend on which split use_split() has set.
        """
        rows = self.dataset_splits.row_indices(self._get_trading_df(), part, fold)
        return None if rows.size == 0 else take_rows(data, rows)

    def apply_split[DataT: SplittableData](self, data: DataT) -> DataT:
        """The rows of `data` in the split set by engine.use_split(), i.e. row-aligned with this component's X.

        `data` needs no `date` column of its own: it only has to be row-aligned 1:1 with
        this component's trading df over the whole data range (same length and order),
        e.g. external class labels or sample weights loaded outside pfund.
        For targets derived from this component's own bars (e.g. ``.shift(-1)``), compute them from
        ``model.X`` or ``model.df`` inside ``engine.use_split()`` instead so they cannot cross split boundaries.

        Args:
            data: a DataFrame, Series, or ndarray row-aligned 1:1 with this component's whole trading df.
        """
        from pfund.backtest.cv.indexing import row_count, validate_aligned

        part, fold = self.context.active_split
        try:
            validate_aligned(data, self._get_trading_df())
        except ValueError as err:
            if (
                self._unsplit_trading_df is not None
                and "row-aligned" in str(err)
                and row_count(data) == len(self.get_df(kind="trading"))
            ):
                raise ValueError(
                    f"{err} (which matches the active {part!r} split; "
                    + "data built inside engine.use_split() is already split and doesn't need apply_split())"
                ) from None
            raise
        split_data = self._take_split(data, part, fold)
        # use_split() has already rejected an empty split part
        assert split_data is not None
        return split_data

    def _use_split(
        self,
        part: SplitPart,
        fold: FoldNum | None = None,
        *,
        _visited: set[int] | None = None,
    ) -> None:
        """Sets the trading df of this component and its children to their rows in one split part, so X (its features) holds that split.

        Internal, called by BacktestEngine.use_split(): the split is engine state,
        so a component never sits on a different split from its parent.
        """
        if _visited is None:
            _visited = set()
        if id(self) in _visited:
            return
        _visited.add(id(self))
        # raises if the trading df is not ready, i.e. the engine hasn't been built yet
        trading_df = self._get_trading_df()
        split_df = self._take_split(trading_df, part, fold)
        if split_df is None:
            raise ValueError(f"{self.name} has no rows in the {part!r} set")
        self._unsplit_trading_df = trading_df
        self.store.set_df(split_df)
        in_fold = "" if fold is None else f" (fold {fold})"
        self.logger.warning(
            f"{self.name}.X now only holds the {part!r} set{in_fold}",
            style=TextStyle.BOLD + RichColor.MAGENTA,
        )
        for component in self.components:
            # components always run locally in backtesting, never as ActorProxy
            cast("BacktestMixin", component)._use_split(part, fold, _visited=_visited)

    def _clear_split(self, *, _visited: set[int] | None = None) -> None:
        """Sets the trading df of this component and its children back to the whole data range, see _use_split()."""
        if _visited is None:
            _visited = set()
        if id(self) in _visited:
            return
        _visited.add(id(self))
        if self._unsplit_trading_df is not None:
            self.store.set_df(self._unsplit_trading_df)
            self._unsplit_trading_df = None
        for component in self.components:
            cast("BacktestMixin", component)._clear_split(_visited=_visited)

    @property
    def _source_file_path(self) -> Path:
        if self._source_file_path_provided is not None:
            return self._source_file_path_provided

        import inspect

        # the user's component class, stored by _adopt(); the MRO position isn't reliable
        # since BacktestMixin's own bases (e.g. ComponentMixin) precede it
        source_class: type = getattr(type(self), "__wrapped__")  # noqa: B009
        source_file = inspect.getsourcefile(source_class)
        if source_file is None:
            raise ValueError(f"cannot locate source file for {source_class.__name__}")
        return Path(source_file)

    def _get_split_relative_path(
        self, split: tuple[SplitPart, FoldNum | None] | None = None
    ) -> Path:
        """The split path relative to the component's dir: recipe with its grid, part, and fold where it says something,
        e.g. Path("split=721_1d/train"), Path("split=WalkForward_1d/val/fold=3").

        The fold is left out where it says nothing: a holdout only has fold 0, trainval and test have none.
        No split in use reads "nosplit", e.g. a child model loaded during build.
        """
        recipe = self.dataset_splits.recipe
        if split is None:
            split = self.context._active_split
        split_dir = f"split={recipe.label}_{recipe.split_resolution}"
        if split is None:
            return Path(split_dir, "nosplit")
        part, fold = split
        has_fold = fold is not None and not recipe.is_holdout
        if has_fold:
            return Path(split_dir, part, f"fold={fold}")
        return Path(split_dir, part)

    @override
    def _get_artifact_relative_path(self, artifact_type: ArtifactType) -> Path:
        rel_path = super()._get_artifact_relative_path(artifact_type)
        # NOTE: ArtifactType.data shares one DuckLake dir per component, and is scoped per split
        # in the DuckLake table key by PFundComponentDataHandler._create_dataset_key().
        if artifact_type in (ArtifactType.source, ArtifactType.data):
            return rel_path
        return self._get_split_relative_path() / rel_path

    @override
    def _assert_load_false_allowed(self, model_name: str) -> None:
        # the backtestee is loaded after engine.run(), a child's load=False is checked at build,
        # see BacktestModelMixin._materialize()
        pass

    @override
    def _add_component[ComponentT: Component](
        self,
        component: ComponentT | ActorProxy[ComponentT],
        resolution: str,
        name: str,
        df_form: Literal["wide", "long"] | None = None,
        load: bool | str | Path | None = None,
        # NOTE: ray args are ignored in backtesting, components always run locally
        ray_actor_options: dict[str, Any] | None = None,
        **ray_kwargs: Any,
    ) -> ComponentT:
        component = cast("ComponentT", component)
        if ray_actor_options or ray_kwargs:
            self.logger.warning(
                f"ray_actor_options and ray_kwargs are ignored in backtesting, {component.component_type} {name or component.name} will run locally"
            )
        if component.is_strategy():
            raise NotImplementedError("Sub-strategies are not supported yet")
            # from pfund.backtest._mixins.strategy_mixin import BacktestStrategyMixin
            # component = BacktestStrategyMixin._adopt(component)
        elif component.is_model():
            from pfund.backtest._mixins.model_mixin import BacktestModelMixin

            component = BacktestModelMixin._adopt(component)
        elif component.is_feature():
            from pfund.backtest._mixins.feature_mixin import BacktestFeatureMixin

            component = BacktestFeatureMixin._adopt(component)
        else:
            raise ValueError(f"Unsupported component type: {component}")
        return cast(
            "ComponentT",
            super()._add_component(
                component=component,
                resolution=resolution,
                name=name,
                df_form=df_form,
                load=load,
            ),
        )

    @override
    def add_data(
        self,
        venue: TradingVenue,
        product: str,
        resolutions: list[Resolution | str] | None = None,
        exchange: str = "",
        symbol: str = "",
        product_name: str = "",
        config: DataConfig | None = None,
        as_features: bool = True,
        **product_specs: Any,
    ) -> list[MarketData]:
        """Same as ComponentMixin.add_data(), but drops tick and quote resolutions and ignores resample, with warnings.

        Backtesting runs on bars only: tick and quote data are never loaded, and on_tick()/on_quote() are never called.
        The stored data of each resolution is used as it is, so config.resample (e.g. build 1h bars from 1m) has no effect.
        They are ignored instead of rejected, so the same component code still runs in live trading, where they are used.
        """
        from pfund_blocks.resolution import Resolution

        kept_resolutions: list[Resolution | str] = []
        tick_and_quote_resolutions: list[Resolution | str] = []
        for resolution in resolutions or []:
            resol = Resolution(resolution)
            if resol.is_tick() or resol.is_quote():
                tick_and_quote_resolutions.append(resolution)
            else:
                kept_resolutions.append(resolution)
        if tick_and_quote_resolutions:
            self.logger.warning(
                f"{self.name}: {product} resolutions {tick_and_quote_resolutions} are ignored in backtesting, "
                + "which only uses bar data; on_tick()/on_quote() will not be called"
            )
        if config is not None and config.resample:
            self.logger.warning(
                f"{self.name}: {product} resample={config.resample} is ignored in backtesting, "
                + "the stored data of each resolution is used as it is"
            )
        return super().add_data(
            venue,
            product,
            kept_resolutions,
            exchange=exchange,
            symbol=symbol,
            product_name=product_name,
            config=config,
            as_features=as_features,
            **product_specs,
        )

    add_market_data = add_data

    def _is_dummy_strategy(self) -> bool:
        from pfund.components.strategies._dummy_strategy import _DummyStrategy

        return isinstance(self, _DummyStrategy)

    @property
    def _reuse_child_component_signals(self):
        return not self._is_backtestee and self.settings.reuse_signals

    @override
    def _get_components_signals(self, data: BarData) -> dict[ComponentName, Signals]:
        return {  # ty: ignore[invalid-explicit-return]
            component.name: component.store.get_signals(data)
            for component in self.components
        }

    # data df has already been loaded in full in backtesting, so no need to update
    @override
    def _update_data_df(self, data: BaseData) -> None:
        pass

    @override
    def step(self, data: BarData):
        try:
            if self._reuse_child_component_signals:
                # NOTE: child component's signals are already available (loaded during materialization), reuse them
                self._latest_signals = self.store.get_signals(data)  # ty: ignore[invalid-assignment]
                return
            return super().step(data)
        except Exception:
            self.logger.exception("Error forwarding data:")

    # no-op in backtesting, zeromq is not in use
    @override
    def _publish_signals(self, signals: Signals, data: BarData):
        pass

    @override
    def _get_trading_df_stamp(self) -> dict[str, Any]:
        from pfund.backtest.cv.dataset_splits import DataSelection

        part, fold = self.context._active_split or (None, None)
        return {
            **super()._get_trading_df_stamp(),
            "data_selection": DataSelection(
                data_start=self.context.data_start,
                data_end=self.context.data_end,
                split_recipe=self.dataset_splits.recipe,
                part=part,
                fold=fold,
            ),
        }

    def _assert_no_signal_col_clashes(
        self, signal_cols: list[str], feature_cols: list[str]
    ) -> None:
        clashing = [col for col in signal_cols if col in feature_cols]
        if clashing:
            raise ValueError(
                f"'{self.name}' signal column(s) {clashing} clash with existing columns in X "
                + f"({feature_cols}); rename the component or call set_signal_cols()"
            )

    def update_df(self, data: Prediction | Transformation | Signals) -> None:
        """Sets the trading df to X + signals, converting predict()/transform()'s output with to_signals() unless it's already Signals."""
        prev_signal_cols = list(self._signal_cols)
        # snapshot X before to_signals() sets _signal_cols, otherwise store.get_df("features")
        # would strip any input column sharing a name with a newly-inferred signal column
        features_df = self.X
        try:
            if not isinstance(data, Signals):
                data = cast("Component", self).to_signals(data)  # ty: ignore[invalid-argument-type]
            self._assert_no_signal_col_clashes(list(data), list(features_df.columns))
            signals_df = pl.DataFrame(data)
            trading_df = pl.concat([features_df, signals_df], how="horizontal")
        except Exception:
            self._signal_cols = prev_signal_cols
            raise
        self.store.set_df(trading_df)

    @override
    def load_df(self) -> pl.LazyFrame:
        """Reads back the saved trading df artifact, see DataFrameMixin.load_df()."""
        is_loading_without_split_after_built = (
            self._is_built and self.context._active_split is None
        )
        if is_loading_without_split_after_built:
            raise RuntimeError(
                f"{self.name}.load_df() needs a dataset split, call it inside engine.use_split()"
            )
        return super().load_df()

    @override
    def save_df(self) -> None:
        """Saves the trading df as the data artifact, see DataFrameMixin.save_df()."""
        # like load() and X: the trading df's signals belong to the split in use
        is_saving_without_split_after_built = (
            self._is_built and self.context._active_split is None
        )
        if is_saving_without_split_after_built:
            raise RuntimeError(
                f"{self.name}.save_df() needs a dataset split, call it inside engine.use_split()"
            )
        super().save_df()

    def _compute_signals_on_the_fly(self, reason: str):
        """Computes the trading df of a child whose persisted one can't be reused, and persists it.

        Args:
            reason: why the persisted trading df can't be reused, e.g. it isn't stored or it is stale.
        """
        self.logger.warning(
            f"{reason}. Computing its signals on X and saving a new trading df...",
            style=TextStyle.BOLD + RichColor.YELLOW,
        )
        signals = self._signalize(self.X)
        self.update_df(signals)
        self.save_df()

    @override
    def _materialize(self):
        for data_store in self.data_stores.values():
            data_store.materialize()
        if self.backtest_mode == BacktestMode.VECTORIZED:
            if self._is_backtestee:
                # backtestee: only prepare its input, engine._backtest() runs its backtest later
                features_df = self._build_features_df().to_native()
                if self._signal_cols:
                    self._assert_no_signal_col_clashes(
                        self._signal_cols, list(features_df.columns)
                    )
                self.store.set_df(features_df)
            else:
                # child component will load its trading_df so that its signals can be merged into its parent's trading df
                try:
                    self.store.materialize()
                except (FileNotFoundError, StaleArtifactError) as err:
                    features_df = self._build_features_df().to_native()
                    if self._signal_cols:
                        self._assert_no_signal_col_clashes(
                            self._signal_cols, list(features_df.columns)
                        )
                    self.store.set_df(features_df)
                    self._compute_signals_on_the_fly(reason=str(err))
            self._assert_split_resolution()
        # FIXME: event-driven should also call self._assert_split_resolution(),
        # brainstorm: let it own trading df the same way as VECTORIZED, empty it before looping
        # blocker: building X needs child signals up front (_build_features_df), but without reuse_signals children only compute them during the loop
        elif self.backtest_mode == BacktestMode.EVENT_DRIVEN:
            if self._reuse_child_component_signals:
                self.store.materialize()
        else:
            raise ValueError(f"Unknown backtest mode: {self.backtest_mode}")

    @override
    def _gather(self) -> None:
        if self._is_dummy_strategy():
            assert len(self.components) == 1, (
                "dummy strategy must have exactly one component"
            )
            component = cast("BaseModel | BaseFeature", self.components[0])
            component._gather()
            self._is_gathered = True
        else:
            return super()._gather()

    @override
    def _build(self, project: str | None = None, run: str | None = None) -> None:
        if self._is_dummy_strategy():
            # the dummy strategy only hosts its component, nothing of its own to build
            component = cast("BaseModel | BaseFeature", self.components[0])
            component._build(project=project, run=run)
            self._is_built = True
        else:
            super()._build(project=project, run=run)
