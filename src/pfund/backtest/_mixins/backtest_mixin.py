# ty: ignore[incompatible-property-override]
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


class BacktestDataFrame(ProductBacktestMixin, PortfolioBacktestMixin, pl.DataFrame):
    """Annotation-only type: at runtime the df is a plain native DataFrame
    whose class has the backtest methods attached by _setup_backtest_df_for_vectorized_mode()."""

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
    def context(self) -> BacktestEngineContext:
        assert self._context is not None, "context is not set"
        return cast("BacktestEngineContext", self._context)

    @property
    def settings(self) -> BacktestEngineSettings:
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
        """Raises on reading X (the features) after build with no split in use, see engine.use_split().

        X is what a model is fit and predicted on, so reading it over the whole range would silently
        include the val and test rows. Every other kind (e.g. model.df) stays readable over the whole range,
        e.g. to build a target y before use_split(). During build, X is read over the whole range,
        since child components compute their signals there before any split can be chosen.
        """
        is_getting_X_after_built = kind == "features" and self._is_built
        if is_getting_X_after_built and self.context._active_split is None:
            raise RuntimeError(
                f"{self.name}.X needs a dataset split, call engine.use_split() first"
            )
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
        return self.get_df(kind="trading")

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
        e.g. a target y, class labels or sample weights built from model.df before use_split().

            y = model.df.get_column(close).shift(-1) / model.df.get_column(close) - 1.0
            with engine.use_split("train"):
                model.fit(model.X, model.apply_split(y))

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

    def _use_split(self, part: SplitPart, fold: FoldNum | None = None) -> None:
        """Sets the trading df of this component and its children to their rows in one split part, so X (its features) holds that split.

        Internal, called by BacktestEngine.use_split(): the split is engine state,
        so a component never sits on a different split from its parent.
        """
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
            cast("BacktestMixin", component)._use_split(part, fold)

    def _clear_split(self) -> None:
        """Sets the trading df of this component and its children back to the whole data range, see _use_split()."""
        if self._unsplit_trading_df is not None:
            self.store.set_df(self._unsplit_trading_df)
            self._unsplit_trading_df = None
        for component in self.components:
            cast("BacktestMixin", component)._clear_split()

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

    def _get_split_dirs(
        self, split: tuple[SplitPart, FoldNum | None] | None = None
    ) -> dict[str, str]:
        """The split recipe with its grid, the part, and the fold where it says something,
        e.g. {"split": "split=721_1d", "part": "train"}, {"split": "split=WalkForward_1d", "part": "val", "fold": "fold=3"}.

        The fold is left out where it says nothing: a holdout only has fold 0, trainval and test have none.
        No split in use reads "nosplit", e.g. a child model loaded during build.
        """
        recipe = self.dataset_splits.recipe
        if split is None:
            split = self.context._active_split
        dirs = {"split": f"split={recipe.label}_{recipe.split_resolution}"}
        if split is None:
            dirs["part"] = "nosplit"
            return dirs
        part, fold = split
        dirs["part"] = part
        has_fold = fold is not None and not recipe.is_holdout
        if has_fold:
            dirs["fold"] = f"fold={fold}"
        return dirs

    @override
    def _get_artifact_dirs(self, artifact_type: ArtifactType) -> dict[str, str]:
        if artifact_type == ArtifactType.source:
            return {}
        dirs = self._get_split_dirs()
        if artifact_type == ArtifactType.data:
            dirs["mode"] = f"mode={self.backtest_mode.lower()}"
        return dirs

    @override
    def _add_component[ComponentT: Component](
        self,
        component: ComponentT | ActorProxy[ComponentT],
        resolution: str,
        name: str,
        df_form: Literal["wide", "long"],
        load: bool | str | Path = True,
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
            from pfund.backtest._mixins.strategy_mixin import BacktestStrategyMixin

            component = BacktestStrategyMixin._adopt(component)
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
        return {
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
                self._latest_signals = self.store.get_signals(data)
                return
            return super().step(data)
        except Exception:
            self.logger.exception("Error forwarding data:")

    # no-op in backtesting, zeromq is not in use
    @override
    def _publish_signals(self, signals: Signals, data: BarData):
        pass

    def update_df(self, data: Prediction | Transformation | Signals) -> None:
        """Sets the trading df to X + signals, converting predict()/transform()'s output with to_signals() unless it's already Signals."""
        if not isinstance(data, Signals):
            data = cast("Component", self).to_signals(data)  # ty: ignore[invalid-argument-type]
        signals_df = pl.DataFrame(data)
        trading_df = pl.concat([self.X, signals_df], how="horizontal")
        self.store.set_df(trading_df)

    @override
    def save_df(self) -> None:
        """Saves the trading df as the data artifact, see DataFrameMixin.save_df(), and logs it to the mtflow run."""
        # like load() and X: the trading df's signals and its split dirs belong to the split in use
        is_saving_without_split_after_built = (
            self._is_built and self.context._active_split is None
        )
        if is_saving_without_split_after_built:
            raise RuntimeError(
                f"{self.name}.save_df() needs a dataset split, call it inside engine.use_split()"
            )
        super().save_df()
        self._log_artifact(ArtifactType.data)

    def _log_artifact(
        self, artifact_type: ArtifactType, checkpoint_step: int | None = None
    ) -> None:
        """Logs the artifact just written to the engine's mtflow run, see get_artifact_spec().

        A no-op without an mtflow run, e.g. in a Ray chunk worker, see BacktestEngineContext.mtflow_run.
        """
        if (run := self.context.mtflow_run) is not None:
            run.log_artifact(**self.get_artifact_spec(artifact_type, checkpoint_step))

    def _use_artifact(
        self,
        artifact_type: ArtifactType,
        artifact_path: str | Path | None,
        checkpoint_step: int | None = None,
    ) -> None:
        """Links the engine's mtflow run to the run that logged the bytes artifact loaded from `artifact_path`,
        e.g. a model trained in run_001, see get_artifact_producer() and MTFlowRun.use_artifact().

        A no-op without an mtflow run or artifact_path, or if the file is of another env or project, or of this run.
        """
        run = self.context.mtflow_run
        if run is None or artifact_path is None:
            return
        producer = self.get_artifact_producer(
            artifact_type, artifact_path, checkpoint_step
        )
        # a run is only linked to another run of its own env and project, see MTFlowRun.use_artifact()
        is_other_run_of_project = (
            producer["env"],
            producer["project"],
        ) == (str(run.env), run.project) and producer["run"] != run.name
        if is_other_run_of_project:
            run.use_artifact(producer["name"], producer["run"])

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
                self.store.set_df(self._build_features_df().to_native())
            else:
                # child component will load its trading_df so that its signals can be merged into its parent's trading df
                try:
                    self.store.materialize()
                except (FileNotFoundError, StaleArtifactError) as err:
                    self.store.set_df(self._build_features_df().to_native())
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
            # a shared component is built once, its source logged once
            if not self._is_built:
                super()._build(project=project, run=run)
                # the build has written source.py and metadata.json
                self._log_artifact(ArtifactType.source)
