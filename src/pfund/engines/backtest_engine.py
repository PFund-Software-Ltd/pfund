from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, assert_never, cast, override

if TYPE_CHECKING:
    import polars as pl
    from mtflow.tracking.run import MTFlowRun
    from pfund_blocks.resolution import Resolution

    from pfund.backtest._mixins.backtest_mixin import BacktestMixin
    from pfund.backtest.cv.dataset_splits import DatasetSplits, FoldNum, SplitPart
    from pfund.backtest.cv.recipe import DatasetSplitsInput
    from pfund.components.features.feature_base import BaseFeature
    from pfund.components.models.model_base import BaseModel, UnderlyingModel
    from pfund.components.strategies.strategy_base import BaseStrategy
    from pfund.engines.base_engine import DataRangeDict
    from pfund.typing import Component

    type BacktesteeName = str

from pfund_blocks.enums import DataCategory, Environment

from pfund.components.strategies._dummy_strategy import _DummyStrategy
from pfund.engines.base_engine import _ENV_COLORS, BaseEngine
from pfund.engines.contexts.backtest_engine_context import BacktestEngineContext
from pfund.engines.settings.backtest_engine_settings import BacktestEngineSettings
from pfund.enums import BacktestMode


class _SplitScope:
    """Returned by BacktestEngine.use_split(): the split is already set, exiting a `with` block clears it."""

    def __init__(self, engine: BacktestEngine):
        self._engine = engine

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> None:
        self._engine.clear_split()


class BacktestEngine(BaseEngine[BacktestEngineSettings, BacktestEngineContext]):
    Context = BacktestEngineContext

    def __init__(
        self,
        *,
        name: str = "engine",
        data_range: str
        | Resolution
        | DataRangeDict
        | tuple[str, str]
        | Literal["ytd"] = "1mo",
        settings: BacktestEngineSettings | None = None,
        mode: BacktestMode
        | Literal["vectorized", "event_driven"] = BacktestMode.VECTORIZED,
        dataset_splits: DatasetSplitsInput | None = None,
    ):
        """
        Args:
            name: engine name
            data_range: range of data to be used for the engine,
                when it is a string, it is a resolution, e.g. '1m', '1d', '1w', '1mo', '1y'
                when it is a dict, it is a dict with keys 'start_date' and 'end_date',
                    e.g. {'start_date': '2024-01-01', 'end_date': '2024-12-31'}
                when it is a tuple, it is (start_date, end_date),
                    e.g. ('2024-01-01', '2024-12-31')
            settings:
                if not provided, settings.toml will be used.
                if provided, will override the settings in settings.toml.
            dataset_splits:
                how to split the dataset into train/val/test sets, e.g. a
                three-digit ratio such as 721, a ratio dict, Holdout, or an
                sklearn-compatible cross-validator. Defaults to None, i.e. 100% train
                (same as 100), where the train set is in use without engine.use_split().
                With any other split, select a split with engine.use_split() before
                accessing a component's X or saving a model.
                Dataset splitting is only available in vectorized mode.
        """
        env = Environment.BACKTEST
        super().__init__(
            env=env,
            name=name,
            data_range=data_range,
            settings=settings,
            mode=mode,
            dataset_splits=dataset_splits,
        )
        if self.dataset_splits.is_training_set_only():
            self.context.set_active_split(("train", 0))

    @property
    def backtest_mode(self) -> BacktestMode:
        return self.context.mode

    @property
    def dataset_splits(self) -> DatasetSplits:
        return self.context.dataset_splits

    @property
    def _dummy_strategy_name(self) -> str:
        return _DummyStrategy.__name__

    def add_strategy[StrategyT: BaseStrategy](
        self,
        strategy: StrategyT,
        resolution: str,
        name: str = "",
        # NOTE: ray args are ignored in backtesting, same as BacktestMixin._add_component
        ray_actor_options: dict[str, Any] | None = None,
        *,
        num_chunks: int = 1,
        num_cpus: float | None = None,
        **ray_kwargs: Any,
    ) -> StrategyT:
        """Add a strategy as the top-level backtesting component.

        Backtesting supports one top-level strategy per engine.

        Args:
            strategy: Strategy instance to backtest.
            resolution: Resolution at which the strategy runs.
            name: Optional name for the strategy. Defaults to its class name.
            num_chunks:
                Number of standalone backtests strategy.backtest(X) splits X into.
                if <= 1, process the whole df all at once (values below 1 are treated as 1).
                if > 1, use Ray for parallel processing.
                When chunked, the strategy's dfs (e.g. self.data_df, self.df) are None inside its backtest(),
                use the df passed in.
            num_cpus:
                Maximum number of chunks (Ray tasks) in flight at once, i.e. how many chunks run in parallel.
                if None, defaults to os.cpu_count(). A float is floored, e.g. 2.5 -> 2 (min. 1).
                Typed as float to match BaseEngine.add_strategy(), where it is the Ray actor's num_cpus.
                This will be ignored if Ray is not used (i.e. num_chunks = 1).
                Unlike in TradeEngine.add_strategy(), it does NOT run the strategy as a Ray actor.

        Returns:
            The strategy configured for backtesting.
        """
        from pfund.backtest._mixins.strategy_mixin import BacktestStrategyMixin

        if (dummy_strategy := self._get_dummy_strategy()) and (
            dummy_strategy.models or dummy_strategy.features
        ):
            raise Exception(
                f"{next(iter({**dummy_strategy.models, **dummy_strategy.features}))} is already being backtested, "
                + "cannot add a strategy to the engine. "
            )

        if self._strategies:
            raise Exception(
                f"strategy {next(iter(self._strategies))} already exists, only one strategy is allowed in backtesting"
            )

        if ray_actor_options or ray_kwargs:
            self._logger.warning(
                f"ray_actor_options and ray_kwargs are ignored in backtesting, strategy {name or strategy.name} will run locally"
            )

        strategy = BacktestStrategyMixin._adopt(strategy)
        cast("BacktestStrategyMixin", strategy)._set_chunking(num_chunks, num_cpus)
        strategy = super().add_strategy(
            strategy=strategy, resolution=resolution, name=name
        )
        cast("BacktestMixin", strategy).set_as_backtestee()
        return strategy

    def _create_dummy_strategy(self, resolution: str) -> _DummyStrategy:
        if self._strategies:
            raise ValueError(
                f"strategy {next(iter(self._strategies))} is already being backtested, cannot add a top-level model/feature to the engine. "
                + "Did you mean strategy.add_model/add_feature(...) instead of engine.add_model/add_feature(...)?"
            )
        return self.add_strategy(
            _DummyStrategy(),
            resolution,
            name=self._dummy_strategy_name,
        )

    def _get_run_identity(self) -> str:
        """What makes two executions the same run: the data range and every component's code and setup (simulated accounts included, see BaseStrategy._component_fields()).

        Like mtflow, the folder is named by the run name (e.g. run_001), and the run's identity,
        like mtflow's run_id, is kept separately (in identity.json, since backtesting has no pfund.db).
        Only an mtflow run has one, default_run holds artifacts of any identity, see _prepare_run().
        """
        import hashlib

        from pfund_kit.utils.json import stable_dumps

        payload = {
            "data_start": self.context.data_start,
            "data_end": self.context.data_end,
            "dataset_splits": self.dataset_splits.recipe,
            "components": {
                name: strategy.get_artifact_stamp()
                for name, strategy in sorted(self._strategies.items())
            },
        }
        return hashlib.sha256(stable_dumps(payload).encode()).hexdigest()

    @override
    def _prepare_run(self, *, project: str | None, run: str | None) -> None:
        """Stores an mtflow run's identity in its dir, see _get_run_identity(): one mtflow run holds one identity.

        default_run is left as is, never cleared: each artifact in it is checked against its own stamp on load,
        e.g. a trading df of another data range is stale (see DataFrameMixin.load_df()), so a strategy backtest
        never deletes the model a model backtest saved in it.
        An mtflow run holding another identity raises: its files are referenced by the artifacts it logged.
        """
        is_default_run = run is None
        if is_default_run:
            return
        identity = self._get_run_identity()
        stored_identity = self._feed.load_run_identity()
        if stored_identity == identity:
            return
        if stored_identity is not None:
            raise RuntimeError(
                f"run {run!r} holds another run (different code, setup, accounts, dataset splits or data range), use a new run"
            )
        self._feed.save_run_identity(identity)

    @override
    def _create_mtflow_run_metadata(self) -> dict[str, Any]:
        """Summarizes the backtestee, not the dummy strategy hosting a model/feature, and adds the backtest mode."""
        backtestee = self._backtestee
        return {
            **super()._create_mtflow_run_metadata(),
            "backtest_mode": str(self.backtest_mode),
            "components": {backtestee.name: self._summarize_component(backtestee)},
        }

    @property
    def _backtestee(self) -> Component:
        """The one component being backtested: the strategy, or the model/feature hosted by the dummy strategy."""
        if not self._strategies:
            raise ValueError(
                "Nothing to backtest, add a strategy/model/feature to the engine first"
            )
        if dummy_strategy := self._get_dummy_strategy():
            # the dummy strategy has exactly one model or one feature
            components = {**dummy_strategy.models, **dummy_strategy.features}
            if not components:
                raise ValueError("No model or feature to backtest")
            return cast("Component", next(iter(components.values())))
        # NOTE: only one strategy exists in backtesting
        return cast("Component", next(iter(self._strategies.values())))

    def _get_dummy_strategy(self) -> _DummyStrategy | None:
        if self._dummy_strategy_name in self._strategies:
            dummy_strategy = cast(
                "_DummyStrategy", self.get_strategy(self._dummy_strategy_name)
            )
            return dummy_strategy
        else:
            return None

    def _assert_no_component_in_dummy_strategy(self):
        if (dummy_strategy := self._get_dummy_strategy()) and (
            dummy_strategy.models or dummy_strategy.features
        ):
            raise ValueError(
                f"{next(iter({**dummy_strategy.models, **dummy_strategy.features}))} is already being backtested, "
                + "only one top-level model/feature is allowed in backtesting. "
                + "Backtest (train) and save your models/features one by one, "
                + "or add them to a strategy via strategy.add_model/add_feature(...)"
            )

    def add_model[ModelT: BaseModel](
        self,
        model: ModelT | UnderlyingModel,
        resolution: str,
        name: str = "",
        df_form: Literal["wide", "long"] | None = None,
    ) -> ModelT:
        """Add a model as the top-level backtesting component.

        The model is hosted by an internal dummy strategy. Only one top-level
        model or feature may be added per engine.

        Args:
            model: Model instance, or supported underlying model, to backtest.
            resolution: Resolution at which the model runs.
            name: Optional name for the model.
            df_form: Dataframe layout used by the model. Defaults to the model's
                DEFAULT_DF_FORM ("wide" unless the model declares otherwise).

        Returns:
            The model configured for backtesting.
        """
        self._assert_no_component_in_dummy_strategy()
        existing_dummy = self._get_dummy_strategy()
        dummy_strategy = existing_dummy or self._create_dummy_strategy(resolution)
        try:
            model = cast(
                "ModelT",
                dummy_strategy.add_model(
                    model=model,
                    resolution=resolution,
                    name=name,
                    df_form=df_form,
                    load=False,
                ),
            )
        except Exception:
            if existing_dummy is None:
                self._strategies.pop(self._dummy_strategy_name, None)
            raise
        cast("BacktestMixin", model).set_as_backtestee()
        return model

    def add_feature[FeatureT: BaseFeature](
        self,
        feature: FeatureT,
        resolution: str,
        name: str = "",
        df_form: Literal["wide", "long"] | None = None,
    ) -> FeatureT:
        """Add a feature as the top-level backtesting component.

        The feature is hosted by an internal dummy strategy. Only one top-level
        model or feature may be added per engine.

        Args:
            feature: Feature instance to backtest.
            resolution: Resolution at which the feature runs.
            name: Optional name for the feature.
            df_form: Dataframe layout used by the feature. Defaults to the feature's
                DEFAULT_DF_FORM ("wide" unless the feature declares otherwise, e.g. "long"
                for TA-Lib indicators).

        Returns:
            The feature configured for backtesting.
        """
        self._assert_no_component_in_dummy_strategy()
        existing_dummy = self._get_dummy_strategy()
        dummy_strategy = existing_dummy or self._create_dummy_strategy(resolution)
        try:
            feature = dummy_strategy.add_feature(
                feature=feature,
                resolution=resolution,
                name=name,
                df_form=df_form,
            )
        except Exception:
            if existing_dummy is None:
                self._strategies.pop(self._dummy_strategy_name, None)
            raise
        cast("BacktestMixin", feature).set_as_backtestee()
        return feature

    def use_split(self, part: SplitPart, fold: FoldNum | None = None) -> _SplitScope:
        """Scopes every component's dataframes (``X``, ``df``, ``signals_df``, ``data_df``, ``full_df``) to one split part.

        Once built under a multi-part ``dataset_splits`` (one with val or test), reading any component df
        requires ``use_split()``, so val/test rows cannot leak into feature or target engineering (e.g.
        ``model.df["close"].shift(-1)``). Backward-looking rolling features should be defined as a
        ``BaseFeature`` (computed over the full range at build time so there are no warmup nulls inside
        val/test). Any external data row-aligned with the whole range (e.g. labels or sample weights
        loaded outside pfund) can be split with the component's ``apply_split()``.
        The split is recorded, so ``model.save()`` stamps what the model was trained on.

        Use it as a context manager, so the split can't leak into the code after it:

            engine.run()
            with engine.use_split("train", fold=k):
                y = model.df.get_column(close).shift(-1) / model.df.get_column(close) - 1.0
                mask = y.is_not_null()
                model.fit(model.X.filter(mask), y.filter(mask))
                model.save()
            with engine.use_split("val", fold=k):
                model.predict(model.X)

        or call it plainly (e.g. across notebook cells) and end it with clear_split().

        Args:
            part: ``train``/``val`` of a fold, ``trainval`` (everything before test) or ``test``.
            fold: required for ``train``/``val`` under cross-validation,
                optional (only 0) under holdout.
        """
        if not self._is_built:
            raise RuntimeError(
                f"{self.name} has not built yet, call engine.run() first"
            )
        part, fold = self.dataset_splits.normalize_split(part, fold)
        backtestee = cast("BacktestMixin", self._backtestee)
        previous_split = self.context._active_split
        # set first: a component's data hash includes the active split, e.g. checked by a model's in-sample warning
        self.context.set_active_split((part, fold))
        try:
            backtestee._use_split(part, fold)
        except Exception:
            # e.g. a child has no rows in the part: undo the components already split,
            # then go back to the split in use before, so a failed call changes nothing
            self.clear_split()
            is_previous_split_lost = (
                previous_split is not None
                and previous_split != self.context._active_split
            )
            if is_previous_split_lost:
                self.context.set_active_split(previous_split)
                # it was just in use on the same data, so it can't fail
                backtestee._use_split(*previous_split)
            raise
        return _SplitScope(self)

    def clear_split(self) -> None:
        """Sets the trading df of every component back to the whole data range, ending use_split().

        The split in use goes back to the default: train if it's the only part, otherwise none.
        A no-op if use_split() isn't in use.
        """
        cast("BacktestMixin", self._backtestee)._clear_split()
        if self.dataset_splits.is_training_set_only():
            self.context.set_active_split(("train", 0))
        else:
            self.context.set_active_split(None)

    def run(self, *, run: MTFlowRun | None = None) -> pl.DataFrame | None:
        """Event-driven: runs the backtest and returns the backtestee's df.

        Vectorized: only prepares the components (e.g. X) and returns None,
        nothing is started or ended, the backtest is strategy.backtest() after it:

            engine.run()
            with engine.use_split("train"):
                strategy.backtest(strategy.X)
        """
        if self.backtest_mode == BacktestMode.VECTORIZED:
            self._set_mtflow_run(run)
            self._build()
            self._logger.warning(
                f"{self.env} {self.name} is running (data_range=({self._context.data_start}, {self._context.data_end}))",
                style=_ENV_COLORS[self.env],
            )
            return None
        elif self.backtest_mode == BacktestMode.EVENT_DRIVEN:
            try:
                # NOTE: inside the try, so the engine still ends if the component setup fails
                super().run(run=run)

                # # EXTEND: support non-bar data types:
                # brainstorm: heapq.merge(market_data_df, news_data_df), with a dispatcher to create data updates for each data type
                # TODO: write trading_df (trading_df.delta) and compare it with the one generated by vectorized backtesting
                # TODO: need to build a clock? coz looping bars has time gaps
                # TODO: support dataset_splits, pass in df into run()?
                from pfund_kit.style import RichColor
                from pfund_kit.utils.progress_bar import track

                backtestee = self._backtestee
                market_data_df = backtestee.get_df(
                    kind="data", data_category=DataCategory.MARKET_DATA
                )

                # OPTIMIZE: critical loop
                for row in track(
                    market_data_df.iter_rows(named=False),
                    total=market_data_df.shape[0],
                    description="",
                    bar_style=RichColor.BRIGHT_YELLOW,
                    disable=not self.context.config.show_progress_bar,
                ):
                    ts, resolution, product_name, source_type, o, h, l, c, v = row
                    # data = cast("BarData", self.get_data(product_name, resolution))
                    # update: BarUpdate = {
                    #     "ts": ts,
                    #     "open": o,
                    #     "high": h,
                    #     "low": l,
                    #     "close": c,
                    #     "volume": v,
                    #     "is_incremental": False,
                    #     "msg_ts": None,
                    #     "extra": {},
                    # }
                    # self._databoy.collect(...)
            except Exception:
                self._logger.exception("Error in backtesting:")
                raise
            finally:
                self.end()
            return self._backtestee.df
        else:
            assert_never(self.backtest_mode)
