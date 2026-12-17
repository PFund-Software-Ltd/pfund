"""Tests BacktestEngine: construction, the add-component and add-data flows, _build() and run(), plus the
strategy's chunked vectorized backtest, i.e. strategy.backtest(X) chunking the df (sequentially or over Ray).

engine._build() gathers and builds the components, the component side (_gather/_build/start/stop) is
stubbed in the _build() and run() tests. In the strategy.backtest(X) tests, the per-chunk backtest (_backtest_chunk) is
stubbed, only the chunking is tested here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

import contextlib
import datetime
import sys

import polars as pl
import pytest
from pfund_blocks.datas import BarData
from pfund_blocks.enums.env import Environment
from pfund_blocks.resolution import Resolution
from sklearn.linear_model import LinearRegression

import pfund as pf
from pfund.backtest._mixins.backtest_mixin import BacktestMixin
from pfund.backtest._mixins.feature_mixin import BacktestFeatureMixin
from pfund.backtest._mixins.model_mixin import BacktestModelMixin
from pfund.backtest._mixins.strategy_mixin import (
    BacktestStrategyMixin,
    _split_df_into_time_chunks,
    _without_dfs,
)
from pfund.backtest.cv.dataset_splits import DatasetSplits, TrainedOn
from pfund.components._mixins.component_mixin import ComponentMixin
from pfund.components._mixins.dataframe_mixin import DataFrameMixin
from pfund.components.actor_proxy import ActorProxy
from pfund.components.models.sklearn_model import SKLearnModel
from pfund.components.strategies._dummy_strategy import _DummyStrategy
from pfund.data_config import DataConfig
from pfund.engines.backtest_engine import BacktestEngine
from pfund.engines.settings.backtest_engine_settings import BacktestEngineSettings
from pfund.enums import BacktestMode, RunMode
from pfund.simulated import SimulatedVenue

VENUE = "BYBIT"
BTC = "BTC_USDT_PERP"
ETH = "ETH_USDT_PERP"
BTC_NAME = "BYBIT_BTC_USDT_PERPETUAL"
CHUNK_COL = BacktestStrategyMixin.CHUNK_COL


class MyStrategy(pf.Strategy):
    def trade(self, X: Any) -> list[Any]:
        return []


class MyFeature(pf.Feature):
    def transform(self, X: Any, *args: Any, **kwargs: Any) -> Any:
        return [0]


def _is_backtestee(component: Any) -> bool:
    return component._is_backtestee


@pytest.fixture
def engine() -> BacktestEngine:
    return BacktestEngine(data_range="1y", settings=BacktestEngineSettings())


@pytest.fixture
def strategy(engine: BacktestEngine) -> Any:
    """A backtest strategy at 1m, adopted by the engine, so add_data() runs the backtest flow."""
    return engine.add_strategy(MyStrategy(), "1m", name="alpha")


@pytest.fixture
def bybit() -> None:
    pytest.importorskip(
        "pfund_bybit", reason="the add-data flow needs an installed venue"
    )


@pytest.fixture
def create_actor(mocker: MockerFixture) -> Any:
    return mocker.patch.object(ActorProxy, "_create_actor")


class TestInit:
    def test_defaults(self, engine: BacktestEngine):
        assert engine.env == Environment.BACKTEST
        assert engine.backtest_mode == BacktestMode.VECTORIZED
        assert engine.dataset_splits.is_training_set_only()
        assert not engine.is_running()

    def test_mode_accepts_a_string(self):
        engine = BacktestEngine(settings=BacktestEngineSettings(), mode="vectorized")

        assert engine.backtest_mode == BacktestMode.VECTORIZED

    def test_dataset_splits_is_resolved_into_splits(self):
        engine = BacktestEngine(settings=BacktestEngineSettings(), dataset_splits=721)

        assert isinstance(engine.context.dataset_splits, DatasetSplits)
        assert engine.context.dataset_splits.is_holdout


class TestEngineAddStrategy:
    def test_strategy_is_adopted_hydrated_and_top(self, engine: BacktestEngine):
        strategy = MyStrategy()

        added = engine.add_strategy(strategy, "1d", name="alpha")

        assert added is strategy
        assert isinstance(strategy, BacktestStrategyMixin)
        assert isinstance(strategy, MyStrategy)
        assert strategy.name == "alpha"
        assert strategy.run_mode == RunMode.LOCAL
        assert strategy.resolution == Resolution("1d")
        assert strategy.df_form == "long"
        assert _is_backtestee(strategy)
        assert engine.get_strategy("alpha") is strategy

    def test_ray_args_are_ignored_with_a_warning(
        self, engine: BacktestEngine, mocker: MockerFixture, create_actor: Any
    ):
        warning = mocker.patch.object(engine._logger, "warning")
        strategy = MyStrategy()

        added = engine.add_strategy(
            strategy, "1d", ray_actor_options={"name": "x"}, num_gpus=1
        )

        assert added is strategy
        assert strategy.run_mode == RunMode.LOCAL
        warning.assert_called_once()
        assert "ignored in backtesting" in warning.call_args.args[0]
        create_actor.assert_not_called()

    def test_only_one_strategy_is_allowed(self, engine: BacktestEngine):
        engine.add_strategy(MyStrategy(), "1d")

        with pytest.raises(Exception, match="only one strategy is allowed"):
            engine.add_strategy(MyStrategy(), "1d", name="other")

    def test_dummy_strategy_name_is_reserved(self, engine: BacktestEngine):
        with pytest.raises(ValueError, match="is reserved"):
            engine.add_strategy(MyStrategy(), "1d", name=_DummyStrategy.__name__)

    def test_strategy_after_top_level_model_is_rejected(self, engine: BacktestEngine):
        engine.add_model(LinearRegression(), "1d")

        with pytest.raises(Exception, match="is already being backtested"):
            engine.add_strategy(MyStrategy(), "1d")


class TestEngineAddTopLevelModelFeature:
    def test_model_is_hosted_by_dummy_strategy(self, engine: BacktestEngine):
        model = engine.add_model(LinearRegression(), "1d", name="lr")

        dummy = engine.get_strategy(_DummyStrategy.__name__)
        assert isinstance(dummy, _DummyStrategy)
        assert isinstance(dummy, BacktestStrategyMixin)
        assert dummy.resolution == Resolution("1d")
        assert isinstance(model, SKLearnModel)
        assert isinstance(model, BacktestModelMixin)
        assert model.name == "lr"
        assert model.df_form == "wide"
        assert dummy.models == {"lr": model}
        assert _is_backtestee(model)

    def test_feature_is_hosted_by_dummy_strategy(self, engine: BacktestEngine):
        feature = MyFeature()

        added = engine.add_feature(feature, "1d", name="ema", df_form="long")

        dummy = engine.get_strategy(_DummyStrategy.__name__)
        assert added is feature
        assert isinstance(feature, BacktestFeatureMixin)
        assert feature.name == "ema"
        assert feature.df_form == "long"
        assert dummy.features == {"ema": feature}
        assert _is_backtestee(feature)

    @pytest.mark.parametrize("second", ["model", "feature"])
    def test_only_one_top_level_model_or_feature_is_allowed(
        self, engine: BacktestEngine, second: str
    ):
        engine.add_feature(MyFeature(), "1d")

        with pytest.raises(ValueError, match="only one top-level model/feature"):
            if second == "model":
                engine.add_model(LinearRegression(), "1d")
            else:
                engine.add_feature(MyFeature(), "1d", name="other")

    def test_top_level_model_after_strategy_is_rejected(self, engine: BacktestEngine):
        engine.add_strategy(MyStrategy(), "1d")

        with pytest.raises(ValueError, match="cannot add a top-level model/feature"):
            engine.add_model(LinearRegression(), "1d")

    def test_failed_add_model_cleans_up_dummy_strategy(self, engine: BacktestEngine):
        with pytest.raises(TypeError, match="Unsupported model type"):
            engine.add_model(object(), "5m")  # ty: ignore[invalid-argument-type]

        assert _DummyStrategy.__name__ not in engine.strategies
        # Adding a strategy afterwards works cleanly (no StopIteration from empty dummy)
        strategy = engine.add_strategy(MyStrategy(), "1m", name="alpha")
        assert engine.get_strategy("alpha") is strategy

    def test_failed_add_model_does_not_lock_dummy_resolution(
        self, engine: BacktestEngine
    ):
        with pytest.raises(TypeError, match="Unsupported model type"):
            engine.add_model(object(), "5m")  # ty: ignore[invalid-argument-type]

        # Retrying with a finer resolution succeeds because the dummy was cleaned up
        model = engine.add_model(LinearRegression(), "1m", name="lr")
        assert model.resolution == Resolution("1m")


class TestComponentAddChildren:
    @pytest.fixture
    def strategy(self, engine: BacktestEngine) -> MyStrategy:
        return engine.add_strategy(MyStrategy(), "1d")

    def test_child_feature_is_adopted_and_not_top(self, strategy: MyStrategy):
        feature = MyFeature()

        added = strategy.add_feature(feature, name="ema")

        assert added is feature
        assert isinstance(feature, BacktestFeatureMixin)
        assert isinstance(feature, MyFeature)
        assert feature.name == "ema"
        assert feature.resolution == strategy.resolution
        assert strategy.features == {"ema": feature}
        assert not _is_backtestee(feature)

    def test_child_model_is_wrapped_and_adopted(self, strategy: MyStrategy):
        model = strategy.add_model(LinearRegression())

        assert isinstance(model, SKLearnModel)
        assert isinstance(model, BacktestModelMixin)
        assert strategy.models == {"LinearRegression": model}
        assert not _is_backtestee(model)

    def test_substrategy_is_rejected(self, strategy: MyStrategy):
        sub = MyStrategy()

        with pytest.raises(
            NotImplementedError,
            match="Sub-strategies are not supported yet",
        ):
            strategy.add_strategy(sub, name="sub")
        assert strategy.strategies == {}

    def test_grandchild_is_adopted(self, strategy: MyStrategy):
        parent = strategy.add_feature(MyFeature(), name="parent")
        assert parent is not None

        child = parent.add_feature(MyFeature(), name="child")

        assert isinstance(child, BacktestFeatureMixin)
        assert parent.features == {"child": child}

    def test_child_ray_args_are_ignored_with_a_warning(
        self, strategy: MyStrategy, mocker: MockerFixture, create_actor: Any
    ):
        warning = mocker.patch.object(strategy.logger, "warning")
        feature = MyFeature()

        added = strategy.add_feature(feature, name="ema", num_cpus=1)

        assert added is feature
        assert not isinstance(added, ActorProxy)
        assert feature.run_mode == RunMode.LOCAL
        warning.assert_called_once()
        assert "ignored in backtesting" in warning.call_args.args[0]
        create_actor.assert_not_called()

    @pytest.mark.parametrize("second_name", ["ema", "EMA"])
    def test_duplicate_child_name_is_rejected(
        self, strategy: MyStrategy, second_name: str
    ):
        strategy.add_feature(MyFeature(), name="ema")

        with pytest.raises(ValueError, match="already exists"):
            strategy.add_feature(MyFeature(), name=second_name)

    def test_finer_child_resolution_is_rejected(self, strategy: MyStrategy):
        with pytest.raises(ValueError, match="is finer than parent"):
            strategy.add_feature(MyFeature(), "1m")


@pytest.mark.usefixtures("bybit")
class TestAddDataProduct:
    def test_product_is_created_by_the_simulated_venue(self, strategy: Any):
        assert strategy._get_venue_class(VENUE) is SimulatedVenue.for_venue(VENUE)

        strategy.add_data(VENUE, BTC)

        product = strategy.products[BTC_NAME]
        assert product.source == VENUE
        assert str(product.basis).startswith("BTC_USDT")

    def test_custom_product_name_is_used(self, strategy: Any):
        datas = strategy.add_data(VENUE, BTC, product_name="btc")

        assert list(strategy.products) == ["btc"]
        assert datas[0].product.name == "btc"
        assert strategy.get_data("btc", "1m") is datas[0]

    def test_same_name_for_a_different_product_is_rejected(self, strategy: Any):
        strategy.add_data(VENUE, BTC, product_name="coin")

        with pytest.raises(AssertionError, match="already used"):
            strategy.add_data(VENUE, ETH, product_name="coin")


@pytest.mark.usefixtures("bybit")
class TestAddDataResolutions:
    def test_component_resolution_is_always_added(self, strategy: Any):
        datas = strategy.add_data(VENUE, BTC)

        assert [data.resolution for data in datas] == [Resolution("1m")]
        assert isinstance(datas[0], BarData)

    def test_unstreamed_resolution_is_left_to_pfeed(self, strategy: Any):
        datas = strategy.add_data(VENUE, BTC, resolutions=["6m"])

        data_1m, data_6m = datas
        assert (data_1m.resolution, data_6m.resolution) == (
            Resolution("1m"),
            Resolution("6m"),
        )
        config = strategy.market_data_store.get_config(data_6m)
        assert config.resample == {}

    def test_tick_and_quote_resolutions_are_dropped_with_a_warning(
        self, strategy: Any, mocker: MockerFixture
    ):
        warning = mocker.patch.object(strategy.logger, "warning")

        datas = strategy.add_data(VENUE, BTC, resolutions=["1t", "1q", "6m"])

        assert [data.resolution for data in datas] == [
            Resolution("1m"),
            Resolution("6m"),
        ]
        assert strategy.get_data(BTC_NAME, "1t") is None
        warning.assert_called_once()
        assert "ignored in backtesting" in warning.call_args.args[0]

    def test_resample_is_ignored_with_a_warning(
        self, strategy: Any, mocker: MockerFixture
    ):
        warning = mocker.patch.object(strategy.logger, "warning")

        datas = strategy.add_data(VENUE, BTC, config=DataConfig(resample={"1h": "1m"}))

        # the resamplee is still added, only how it is built is ignored
        assert [data.resolution for data in datas] == [
            Resolution("1m"),
            Resolution("1h"),
        ]
        warning.assert_called_once()
        assert "is ignored in backtesting" in warning.call_args.args[0]

    def test_weekly_resolution_is_rejected(self, strategy: Any):
        with pytest.raises(ValueError, match="at least daily"):
            strategy.add_data(VENUE, BTC, resolutions=["1w"])


@pytest.mark.usefixtures("bybit")
class TestAddDataOneCallPerProduct:
    def test_adding_the_same_product_twice_is_rejected(self, strategy: Any):
        strategy.add_data(VENUE, BTC, resolutions=["6m"])

        with pytest.raises(ValueError, match="has already been added"):
            strategy.add_data(VENUE, BTC, resolutions=["1h"])
        assert strategy.get_data(BTC_NAME, "1h") is None

    def test_different_products_can_be_added(self, strategy: Any):
        strategy.add_data(VENUE, BTC)
        strategy.add_data(VENUE, ETH)

        assert len(strategy.products) == 2
        assert len(strategy.market_data_store.get_datas()) == 2

    def test_all_data_of_a_product_share_one_resolved_config(self, strategy: Any):
        config = DataConfig()
        datas = strategy.add_data(VENUE, BTC, resolutions=["6m", "1h"], config=config)

        store = strategy.market_data_store
        resolved = store.get_config(datas[0])
        assert all(store.get_config(data) is resolved for data in datas)
        # the user's config is not mutated when data_source is filled in
        assert config.data_source is None


@pytest.mark.usefixtures("bybit")
class TestAddDataAsFeatures:
    def test_as_features_defaults_to_true(self, strategy: Any):
        strategy.add_data(VENUE, BTC)

        assert strategy.market_data_store.data_as_features is True

    def test_as_features_false_is_overridden_in_vectorized_backtesting(
        self, strategy: Any, mocker: MockerFixture
    ):
        warning = mocker.patch.object(strategy.logger, "warning")

        strategy.add_data(VENUE, BTC, as_features=False)

        # the vectorized backtest needs OHLC in X
        assert strategy.market_data_store.data_as_features is True
        warning.assert_called_once()
        assert "as_features set to True" in warning.call_args.args[0]

    def test_as_features_false_is_kept_in_event_driven_backtesting(
        self, engine: BacktestEngine, strategy: Any, mocker: MockerFixture
    ):
        mocker.patch.object(engine.context, "mode", BacktestMode.EVENT_DRIVEN)

        strategy.add_data(VENUE, BTC, as_features=False)

        assert strategy.market_data_store.data_as_features is False

    def test_inconsistent_as_features_is_rejected(
        self, engine: BacktestEngine, strategy: Any, mocker: MockerFixture
    ):
        mocker.patch.object(engine.context, "mode", BacktestMode.EVENT_DRIVEN)
        strategy.add_data(VENUE, BTC, as_features=True)

        with pytest.raises(ValueError, match="data_as_features"):
            strategy.add_data(VENUE, ETH, as_features=False)


@pytest.mark.usefixtures("bybit")
class TestAddDataSourceAndOrigin:
    def test_source_defaults_to_the_product_venue(self, strategy: Any):
        datas = strategy.add_data(VENUE, BTC, resolutions=["6m"])

        assert all(data.source == VENUE for data in datas)
        assert all(data.origin == "" for data in datas)

    def test_data_source_overrides_the_venue(self, strategy: Any):
        datas = strategy.add_data(
            VENUE,
            BTC,
            resolutions=["6m"],
            config=DataConfig(data_source="databento", data_origin="glbx"),
        )

        assert all(data.source == "DATABENTO" for data in datas)
        assert all(data.origin == "glbx" for data in datas)


def _dates(n: int) -> list[datetime.datetime]:
    start = datetime.datetime(2025, 1, 1)
    return [start + datetime.timedelta(minutes=i) for i in range(n)]


def _wide_df(num_dates: int) -> pl.DataFrame:
    """One row per date."""
    return pl.DataFrame({"date": _dates(num_dates), "x": list(range(num_dates))})


def _long_df(num_dates: int, products: list[str]) -> pl.DataFrame:
    """One row per (date, product), sorted by date first like KEY_COLS."""
    rows = [
        {"date": date, "product": product, "x": i}
        for i, date in enumerate(_dates(num_dates))
        for product in products
    ]
    return pl.DataFrame(rows)


def _chunk_dates(chunk: pl.DataFrame) -> list[datetime.datetime]:
    return chunk.get_column("date").unique(maintain_order=True).to_list()


class TestSplitDfIntoTimeChunks:
    def test_single_chunk_is_the_whole_df(self):
        df = _wide_df(5)
        chunks = _split_df_into_time_chunks(df, 1)
        assert len(chunks) == 1
        chunk, chunk_num = chunks[0]
        assert chunk_num == 0
        assert chunk.equals(df)

    def test_chunk_nums_are_in_order(self):
        chunks = _split_df_into_time_chunks(_wide_df(10), 4)
        assert [chunk_num for _, chunk_num in chunks] == [0, 1, 2, 3]

    def test_chunks_are_contiguous_and_cover_every_row(self):
        df = _wide_df(10)
        chunks = _split_df_into_time_chunks(df, 3)
        recombined = pl.concat([chunk for chunk, _ in chunks], how="vertical")
        assert recombined.equals(df)

    def test_chunk_sizes_follow_array_split(self):
        # 10 dates into 3 chunks -> 4, 3, 3 dates (np.array_split puts the extra dates first)
        chunks = _split_df_into_time_chunks(_wide_df(10), 3)
        assert [len(chunk) for chunk, _ in chunks] == [4, 3, 3]

    def test_long_df_never_splits_a_timestamp(self):
        products = ["BTC", "ETH", "SOL"]
        df = _long_df(7, products)
        chunks = _split_df_into_time_chunks(df, 3)

        seen: set[datetime.datetime] = set()
        for chunk, _ in chunks:
            dates = _chunk_dates(chunk)
            # no date appears in more than one chunk
            assert seen.isdisjoint(dates)
            seen.update(dates)
            # every date in a chunk has all products, i.e. the timestamp was not cut
            assert len(chunk) == len(dates) * len(products)
        assert len(seen) == 7

    def test_chunks_split_by_unique_dates_not_rows(self):
        # 4 dates x 2 products = 8 rows, 2 chunks -> 2 dates (4 rows) each
        chunks = _split_df_into_time_chunks(_long_df(4, ["BTC", "ETH"]), 2)
        assert [len(_chunk_dates(chunk)) for chunk, _ in chunks] == [2, 2]
        assert [len(chunk) for chunk, _ in chunks] == [4, 4]

    def test_num_chunks_equal_to_num_dates(self):
        chunks = _split_df_into_time_chunks(_long_df(3, ["BTC", "ETH"]), 3)
        assert [len(_chunk_dates(chunk)) for chunk, _ in chunks] == [1, 1, 1]

    def test_raises_when_num_chunks_exceeds_num_dates(self):
        # 6 rows but only 3 unique dates
        with pytest.raises(ValueError, match="cannot exceed the number of unique"):
            _split_df_into_time_chunks(_long_df(3, ["BTC", "ETH"]), 4)

    def test_raises_when_num_chunks_below_one(self):
        with pytest.raises(ValueError, match="greater than 0"):
            _split_df_into_time_chunks(_wide_df(3), 0)

    def test_raises_without_date_column(self):
        df = pl.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError, match="requires a 'date' column"):
            _split_df_into_time_chunks(df, 2)

    def test_raises_on_empty_df(self):
        df = pl.DataFrame({"date": []}, schema={"date": pl.Datetime("us")})
        with pytest.raises(ValueError, match="at least one row"):
            _split_df_into_time_chunks(df, 1)

    def test_raises_on_null_dates(self):
        dates: list[datetime.datetime | None] = [*_dates(2), None]
        df = pl.DataFrame({"date": dates})
        with pytest.raises(ValueError, match="null dates"):
            _split_df_into_time_chunks(df, 2)

    def test_raises_when_not_sorted_by_date(self):
        df = pl.DataFrame({"date": list(reversed(_dates(3)))})
        with pytest.raises(ValueError, match="sorted by 'date'"):
            _split_df_into_time_chunks(df, 2)


class TestWithoutDfs:
    @pytest.fixture
    def tree(self, engine: BacktestEngine) -> tuple[Any, Any]:
        strategy = engine.add_strategy(MyStrategy(), "1d")
        feature = strategy.add_feature(MyFeature(), name="ema")
        return strategy, feature

    @staticmethod
    def _stores(*components: Any) -> list[Any]:
        return [
            store
            for component in components
            for store in [component.store, *component.data_stores.values()]
        ]

    def test_dfs_of_the_whole_tree_are_detached_and_restored(
        self, tree: tuple[Any, Any]
    ):
        stores = self._stores(*tree)
        dfs = [_wide_df(i + 1) for i in range(len(stores))]
        for store, df in zip(stores, dfs, strict=True):
            store._df = df

        with _without_dfs(tree[0]):
            assert all(store._df is None for store in stores)

        assert all(store._df is df for store, df in zip(stores, dfs, strict=True))

    def test_dfs_are_restored_on_error(self, tree: tuple[Any, Any]):
        stores = self._stores(*tree)
        dfs = [_wide_df(1) for _ in stores]
        for store, df in zip(stores, dfs, strict=True):
            store._df = df

        with pytest.raises(RuntimeError, match="boom"), _without_dfs(tree[0]):
            raise RuntimeError("boom")

        assert all(store._df is df for store, df in zip(stores, dfs, strict=True))

    def test_diamond_dag_preserves_shared_component_dfs_and_detaches_unsplit(
        self, engine: BacktestEngine
    ):
        strategy = engine.add_strategy(MyStrategy(), "1d", name="alpha")
        shared_feat = strategy.add_feature(MyFeature(), name="shared")
        model = strategy.add_model(LinearRegression(), name="lr")
        model.add_feature(shared_feat)

        components = cast("tuple[BacktestMixin, ...]", (strategy, model, shared_feat))
        stores = self._stores(*components)
        dfs = [_wide_df(i + 1) for i in range(len(stores))]
        for store, df in zip(stores, dfs, strict=True):
            store._df = df
        unsplit_dfs = [_wide_df(10 + i) for i in range(len(components))]
        for comp, df in zip(components, unsplit_dfs, strict=True):
            comp._unsplit_trading_df = df

        with _without_dfs(strategy):
            assert all(store._df is None for store in stores)
            assert all(comp._unsplit_trading_df is None for comp in components)

        assert all(store._df is df for store, df in zip(stores, dfs, strict=True))
        assert all(
            comp._unsplit_trading_df is df
            for comp, df in zip(components, unsplit_dfs, strict=True)
        )


def _backtested(df: pl.DataFrame) -> pl.DataFrame:
    """A fake backtest: adds a column computed from the df, so the result tells which rows went in."""
    return df.with_columns((pl.col("x") * 2).alias("signal"))


@pytest.fixture
def calls() -> list[str]:
    """Records the order of the stubbed component steps."""
    return []


@pytest.fixture
def no_component_build(mocker: MockerFixture, calls: list[str]) -> Any:
    """Stubs the component side of _build(): gathering and building need data and accounts,
    so _build() and run() only exercise the engine's own flow."""
    mocker.patch.object(ComponentMixin, "start")
    mocker.patch.object(ComponentMixin, "stop")
    mocker.patch.object(
        BacktestMixin,
        "_gather",
        autospec=True,
        side_effect=lambda component: calls.append(f"gather {component.name}"),
    )
    return mocker.patch.object(
        BacktestMixin,
        "_build",
        autospec=True,
        side_effect=lambda component, **kwargs: calls.append(f"build {component.name}"),
    )


@pytest.fixture
def event_driven(engine: BacktestEngine, mocker: MockerFixture) -> None:
    mocker.patch.object(engine.context, "mode", BacktestMode.EVENT_DRIVEN)
    # the build is mocked, so no market data is loaded: an empty df makes the bar loop a no-op
    mocker.patch.object(DataFrameMixin, "get_df", return_value=pl.DataFrame())


@pytest.mark.usefixtures("no_component_build")
class TestBuild:
    def test_graph_is_validated_before_any_component_is_built(
        self, engine: BacktestEngine, mocker: MockerFixture, calls: list[str]
    ):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")
        mocker.patch.object(
            engine,
            "_assert_unique_component_names",
            side_effect=lambda: calls.append("assert unique names"),
        )

        engine._build()

        assert calls == ["gather alpha", "assert unique names", "build alpha"]

    def test_build_does_not_start_the_engine(
        self, engine: BacktestEngine, mocker: MockerFixture
    ):
        strategy = engine.add_strategy(MyStrategy(), "1d", name="alpha")
        start = mocker.spy(strategy, "start")

        engine._build()

        assert not engine.is_running()
        start.assert_not_called()

    def test_second_build_is_a_no_op(self, engine: BacktestEngine, calls: list[str]):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")

        engine._build()
        engine._build()

        assert calls == ["gather alpha", "build alpha"]

    def test_failed_build_can_be_retried(
        self, engine: BacktestEngine, no_component_build: Any, calls: list[str]
    ):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")
        no_component_build.side_effect = RuntimeError("build failed")

        with pytest.raises(RuntimeError, match="build failed"):
            engine._build()

        no_component_build.side_effect = None
        engine._build()
        assert no_component_build.call_count == 2

    def test_use_split_before_build_is_rejected(self, engine: BacktestEngine):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")

        with pytest.raises(RuntimeError, match=r"call engine.run\(\) first"):
            engine.use_split("train")


@pytest.mark.usefixtures("no_component_build")
class TestRun:
    def test_vectorized_run_builds_and_ends(
        self, engine: BacktestEngine, calls: list[str]
    ):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")

        engine.run()

        assert calls == ["gather alpha", "build alpha"]
        assert not engine.is_running()

    @pytest.mark.usefixtures("event_driven")
    def test_run_builds_if_not_built(self, engine: BacktestEngine, calls: list[str]):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")

        engine.run()

        assert calls == ["gather alpha", "build alpha"]

    @pytest.mark.usefixtures("event_driven")
    def test_run_does_not_rebuild_after_build(
        self, engine: BacktestEngine, calls: list[str]
    ):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")

        engine._build()
        engine.run()

        assert calls == ["gather alpha", "build alpha"]

    @pytest.mark.usefixtures("event_driven")
    def test_engine_ends_after_a_successful_run(
        self, engine: BacktestEngine, mocker: MockerFixture
    ):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")
        end = mocker.spy(engine, "end")

        engine.run()

        end.assert_called_once()
        assert not engine.is_running()

    @pytest.mark.usefixtures("event_driven")
    def test_build_error_is_logged_reraised_and_the_engine_ends(
        self, engine: BacktestEngine, mocker: MockerFixture, no_component_build: Any
    ):
        engine.add_strategy(MyStrategy(), "1d", name="alpha")
        no_component_build.side_effect = RuntimeError("build failed")
        log_exception = mocker.patch.object(engine._logger, "exception")

        with pytest.raises(RuntimeError, match="build failed"):
            engine.run()

        log_exception.assert_called_once()
        assert not engine.is_running()
        # the engine can run again
        no_component_build.side_effect = None
        engine.run()
        assert not engine.is_running()

    @pytest.mark.usefixtures("event_driven")
    def test_event_driven_dummy_strategy_without_model_or_feature_is_rejected(
        self, engine: BacktestEngine
    ):
        engine._create_dummy_strategy("1d")

        with pytest.raises(ValueError, match="No model or feature to backtest"):
            engine.run()

        assert not engine.is_running()


class FakeRay:
    """Stands in for Ray in chunked backtesting.

    A task runs eagerly when submitted, ray.wait() finishes the newest in-flight task first (so chunks finish out
    of order), ray.get() returns the task's result or raises its error.
    """

    def __init__(self) -> None:
        self._results: dict[object, tuple[bool, Any]] = {}
        self._chunk_nums: dict[object, int] = {}
        self.in_flight = 0
        self.max_in_flight = 0
        self.finish_order: list[int] = []
        self.cancelled: list[tuple[int, bool]] = []
        self.put_with_dfs_detached: list[bool] = []

    def remote(self, func: Callable[..., Any]) -> Any:
        fake = self

        class _Task:
            @staticmethod
            def remote(*args: Any) -> object:
                ref = object()
                fake._chunk_nums[ref] = args[-1]
                try:
                    fake._results[ref] = (True, func(*args))
                except Exception as exc:
                    fake._results[ref] = (False, exc)
                fake.in_flight += 1
                fake.max_in_flight = max(fake.max_in_flight, fake.in_flight)
                return ref

        return _Task()

    def put(self, obj: Any) -> Any:
        self.put_with_dfs_detached.append(obj.store._df is None)
        return obj

    def wait(
        self, refs: list[object], num_returns: int = 1
    ) -> tuple[list[object], list[object]]:
        assert num_returns == 1
        self.in_flight -= 1
        self.finish_order.append(self._chunk_nums[refs[-1]])
        return [refs[-1]], refs[:-1]

    def get(self, ref: object) -> Any:
        ok, value = self._results[ref]
        if not ok:
            raise value
        return value

    def cancel(self, ref: object, force: bool = False) -> None:
        self.cancelled.append((self._chunk_nums[ref], force))


@pytest.fixture
def fake_ray(mocker: MockerFixture) -> FakeRay:
    # ray doesn't support python 3.15 yet, see pyproject.toml
    if sys.version_info >= (3, 15):
        pytest.skip("ray is not installed on python 3.15")
    import pfund_kit.utils.ray as ray_utils
    import ray

    fake = FakeRay()
    for name in ("remote", "put", "wait", "get", "cancel"):
        mocker.patch.object(ray, name, getattr(fake, name))
    mocker.patch.object(ray_utils, "setup_ray")
    mocker.patch.object(
        ray_utils,
        "ray_logging_context",
        return_value=contextlib.nullcontext(mocker.Mock()),
    )
    mocker.patch.object(
        ray_utils, "setup_logger_in_ray_task", return_value=mocker.Mock()
    )
    return fake


def _stub_strategy_backtest(
    mocker: MockerFixture,
    strategy: Any,
    side_effect: Callable[[pl.DataFrame], pl.DataFrame] = _backtested,
) -> Any:
    """Backtests each chunk of strategy.backtest(X) by side_effect, tagged with its chunk_num like _backtest_chunk() does."""

    def backtest_chunk(df_chunk: pl.DataFrame, chunk_num: int = 0) -> pl.DataFrame:
        return side_effect(df_chunk).with_columns(pl.lit(chunk_num).alias(CHUNK_COL))

    return mocker.patch.object(strategy, "_backtest_chunk", side_effect=backtest_chunk)


class TestStrategyBacktest:
    @pytest.fixture
    def add_strategy(self, engine: BacktestEngine) -> Callable[..., Any]:
        """Adds the strategy with the given chunking kwargs (num_chunks, num_cpus)."""

        def add(**chunking: Any) -> Any:
            return engine.add_strategy(MyStrategy(), "1d", name="alpha", **chunking)

        return add

    def test_unchunked_backtest_is_chunk_0_of_X(
        self, add_strategy: Callable[..., Any], mocker: MockerFixture, fake_ray: FakeRay
    ):
        strategy = add_strategy()
        X = _wide_df(4)
        backtest = _stub_strategy_backtest(mocker, strategy)

        result = strategy.backtest(X)

        backtest.assert_called_once()
        # X goes into the user's backtest(df) as is
        assert backtest.call_args.args[0] is X
        assert result.get_column(CHUNK_COL).to_list() == [0] * 4
        assert result.get_column("signal").to_list() == [0, 2, 4, 6]
        # no Ray without chunking
        assert fake_ray.put_with_dfs_detached == []
        assert fake_ray.finish_order == []

    @pytest.mark.parametrize("num_chunks", [0, -1])
    def test_num_chunks_below_one_is_one(
        self,
        add_strategy: Callable[..., Any],
        mocker: MockerFixture,
        fake_ray: FakeRay,
        num_chunks: int,
    ):
        strategy = add_strategy(num_chunks=num_chunks)
        _stub_strategy_backtest(mocker, strategy)

        result = strategy.backtest(_wide_df(3))

        assert result.get_column(CHUNK_COL).to_list() == [0] * 3
        assert fake_ray.finish_order == []

    def test_chunks_are_combined_in_chunk_order(
        self, add_strategy: Callable[..., Any], mocker: MockerFixture, fake_ray: FakeRay
    ):
        strategy = add_strategy(num_chunks=4, num_cpus=2)
        df = _wide_df(10)
        _stub_strategy_backtest(mocker, strategy)

        result = strategy.backtest(df)

        # finished out of order, combined in order
        assert fake_ray.finish_order != sorted(fake_ray.finish_order)
        assert (
            result.get_column(CHUNK_COL).to_list()
            == [0] * 3 + [1] * 3 + [2] * 2 + [3] * 2
        )
        assert result.drop(CHUNK_COL).equals(_backtested(df))

    def test_each_chunk_is_backtested_on_its_own_date_range(
        self, add_strategy: Callable[..., Any], mocker: MockerFixture, fake_ray: FakeRay
    ):
        strategy = add_strategy(num_chunks=3)
        df = _long_df(6, ["BTC", "ETH"])
        backtest = _stub_strategy_backtest(mocker, strategy)

        strategy.backtest(df)

        backtested = sorted(
            (call.args[0] for call in backtest.call_args_list),
            key=lambda chunk: chunk.get_column("date").min(),
        )
        expected = [chunk for chunk, _ in _split_df_into_time_chunks(df, 3)]
        assert len(backtested) == len(expected)
        assert all(a.equals(b) for a, b in zip(backtested, expected, strict=True))

    def test_strategy_is_put_once_with_its_dfs_detached(
        self, add_strategy: Callable[..., Any], mocker: MockerFixture, fake_ray: FakeRay
    ):
        strategy = add_strategy(num_chunks=3)
        _stub_strategy_backtest(mocker, strategy)
        df = _wide_df(1)
        strategy.store._df = df

        strategy.backtest(_wide_df(6))

        assert fake_ray.put_with_dfs_detached == [True]
        # restored after ray.put()
        assert strategy.store._df is df

    @pytest.mark.parametrize(
        ("num_cpus", "cpu_count", "expected"),
        [(2, None, 2), (0, None, 1), (None, 3, 3), (None, None, 1), (10, None, 5)],
    )
    def test_num_cpus_caps_the_chunks_in_flight(
        self,
        add_strategy: Callable[..., Any],
        mocker: MockerFixture,
        fake_ray: FakeRay,
        num_cpus: int | None,
        cpu_count: int | None,
        expected: int,
    ):
        # num_cpus is resolved in add_strategy(), so os.cpu_count() is patched before it
        mocker.patch("os.cpu_count", return_value=cpu_count)
        strategy = add_strategy(num_chunks=5, num_cpus=num_cpus)
        _stub_strategy_backtest(mocker, strategy)

        result = strategy.backtest(_wide_df(10))

        assert fake_ray.max_in_flight == expected
        assert result.get_column(CHUNK_COL).unique().sort().to_list() == [0, 1, 2, 3, 4]

    def test_failed_chunk_cancels_the_chunks_in_flight(
        self, add_strategy: Callable[..., Any], mocker: MockerFixture, fake_ray: FakeRay
    ):
        strategy = add_strategy(num_chunks=3, num_cpus=2)

        def backtest(df: pl.DataFrame) -> pl.DataFrame:
            # chunk 1 of 3 (x = 2, 3) fails
            if 2 in df.get_column("x").to_list():
                raise ValueError("chunk failed")
            return _backtested(df)

        _stub_strategy_backtest(mocker, strategy, side_effect=backtest)

        with pytest.raises(ValueError, match="chunk failed"):
            strategy.backtest(_wide_df(6))

        # chunks 0 and 1 in flight, chunk 1 finishes first and fails, chunk 0 is force-cancelled, chunk 2 never starts
        assert fake_ray.finish_order == [1]
        assert fake_ray.cancelled == [(0, True)]


class _SplitModel(SKLearnModel):
    def predict(self, X: Any, *args: Any, **kwargs: Any) -> Any:
        return [0]


SPLIT_DATES = [
    datetime.datetime(2024, 1, 1) + datetime.timedelta(days=i) for i in range(10)
]


@pytest.fixture
def split_engine() -> BacktestEngine:
    # 721 over 10 daily bars: train 1/1-1/7, val 1/8-1/9, test 1/10
    return BacktestEngine(
        data_range=("2024-01-01", "2024-01-10"),
        settings=BacktestEngineSettings(),
        dataset_splits=721,
    )


def _seed_model(engine: BacktestEngine) -> Any:
    """A model as the backtestee with its trading df seeded, as if the engine had built it."""
    model = engine.add_model(_SplitModel(LinearRegression()), "1d", name="model")
    model.store.set_df(pl.DataFrame({"date": SPLIT_DATES, "x": list(range(10))}))
    model.store.setup_lakehouse()
    model._is_built = True
    engine._is_built = True
    return model


@pytest.fixture
def split_model(split_engine: BacktestEngine) -> Any:
    return _seed_model(split_engine)


def _x_values(model: Any) -> list[int]:
    return model.X.get_column("x").to_list()


class TestUseSplit:
    def test_sets_x_and_records_the_split(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        split_engine.use_split("train")

        assert _x_values(split_model) == list(range(7))
        assert split_engine.context._active_split == ("train", 0)

    def test_clear_split_restores_the_whole_range(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        split_engine.use_split("test")
        split_engine.clear_split()

        assert split_model._get_trading_df().get_column("x").to_list() == list(
            range(10)
        )
        assert split_engine.context._active_split is None
        with pytest.raises(RuntimeError, match="needs a dataset split"):
            _x_values(split_model)

    def test_clear_split_without_a_split_is_a_no_op(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        split_engine.clear_split()

        assert split_model._get_trading_df().get_column("x").to_list() == list(
            range(10)
        )

    def test_use_split_visits_shared_component_only_once(
        self, split_engine: BacktestEngine, mocker: MockerFixture
    ):
        strategy = split_engine.add_strategy(MyStrategy(), "1d", name="alpha")
        shared_feat = strategy.add_feature(MyFeature(), name="shared")
        model = strategy.add_model(LinearRegression(), name="lr")
        model.add_feature(shared_feat)
        split_df = pl.DataFrame({"date": SPLIT_DATES, "x": list(range(10))})
        for comp in (strategy, model, shared_feat):
            comp.store.set_df(split_df)
            comp._is_built = True
        split_engine._is_built = True

        warn_spy = mocker.spy(shared_feat.logger, "warning")
        split_engine.use_split("train")

        shared_warnings = [
            c
            for c in warn_spy.call_args_list
            if "shared.X now only holds" in str(c.args[0])
        ]
        assert len(shared_warnings) == 1
        assert len(shared_feat.X) == 7
        split_engine.clear_split()
        assert len(cast("BacktestMixin", shared_feat)._get_trading_df()) == 10

    def test_switching_splits_maps_on_the_whole_range(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        split_engine.use_split("test")
        split_engine.use_split("val")

        assert _x_values(split_model) == [7, 8]

    def test_failed_switch_keeps_the_previous_split(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        split_engine.use_split("train")

        with pytest.raises(IndexError, match="fold must be in"):
            split_engine.use_split("val", fold=9)

        assert _x_values(split_model) == list(range(7))
        assert split_engine.context._active_split == ("train", 0)

    def test_failed_first_split_leaves_no_split(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        with pytest.raises(IndexError, match="fold must be in"):
            split_engine.use_split("val", fold=9)

        assert split_model._get_trading_df().get_column("x").to_list() == list(
            range(10)
        )
        assert split_engine.context._active_split is None

    def test_context_manager_clears_on_exit(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        with split_engine.use_split("train"):
            assert _x_values(split_model) == list(range(7))

        assert split_model._get_trading_df().get_column("x").to_list() == list(
            range(10)
        )
        assert split_engine.context._active_split is None

    def test_context_manager_clears_on_error(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        with pytest.raises(RuntimeError, match="boom"), split_engine.use_split("train"):
            raise RuntimeError("boom")

        assert split_model._get_trading_df().get_column("x").to_list() == list(
            range(10)
        )
        assert split_engine.context._active_split is None

    @pytest.mark.parametrize("prop", ["X", "df", "signals_df", "data_df", "full_df"])
    def test_all_dfs_require_use_split_after_build(self, split_model: Any, prop: str):
        with pytest.raises(RuntimeError, match=rf"model\.{prop} needs a dataset split"):
            getattr(split_model, prop)

    def test_load_df_requires_use_split_after_build(self, split_model: Any):
        with pytest.raises(
            RuntimeError, match=r"model\.load_df\(\) needs a dataset split"
        ):
            split_model.load_df()

    def test_data_df_and_full_df_are_sliced_to_active_split(
        self, split_engine: BacktestEngine, split_model: Any, mocker: MockerFixture
    ):
        market_df = pl.DataFrame(
            {
                "date": SPLIT_DATES,
                "product": ["BYBIT_BTCUSDT"] * 10,
                "resolution": ["1_DAY"] * 10,
                "close": [100.0 + i for i in range(10)],
            }
        )
        split_model.market_data_store._df = market_df
        mocker.patch.object(
            split_model.market_data_store, "get_datas", return_value=[object()]
        )

        with split_engine.use_split("train"):
            assert split_model.df.get_column("x").to_list() == list(range(7))
            assert split_model.df.get_column("x").shift(-1)[-1] is None
            assert split_model.data_df.get_column("close").to_list() == [
                100.0 + i for i in range(7)
            ]
            assert split_model.get_df(kind="data", window_size=2).get_column(
                "close"
            ).to_list() == [105.0, 106.0]
            assert split_model.full_df.get_column("date").to_list() == SPLIT_DATES[:7]
            assert (
                split_model.get_df(kind="full", window_size=2)
                .get_column("date")
                .to_list()
                == SPLIT_DATES[5:7]
            )

        with split_engine.use_split("val"):
            assert split_model.data_df.get_column("close").to_list() == [107.0, 108.0]
            assert split_model.full_df.get_column("date").to_list() == SPLIT_DATES[7:9]


class TestApplySplit:
    def test_returns_the_rows_of_the_active_split(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        y = pl.Series("y", [i * 10 for i in range(10)])

        with split_engine.use_split("val"):
            assert split_model.apply_split(y).to_list() == [70, 80]

    def test_is_aligned_with_x(self, split_engine: BacktestEngine, split_model: Any):
        y = pl.Series("y", list(range(10)))

        with split_engine.use_split("train"):
            assert split_model.apply_split(y).to_list() == _x_values(split_model)

    def test_requires_an_active_split(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        with pytest.raises(RuntimeError, match="No dataset split is active"):
            split_model.apply_split(pl.Series("y", list(range(10))))

    def test_rejects_data_aligned_with_the_split_x(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        with (
            split_engine.use_split("train"),
            pytest.raises(ValueError, match="already split"),
        ):
            split_model.apply_split(pl.Series("y", list(range(7))))

    def test_aligns_with_a_child_components_trading_df(
        self, split_engine: BacktestEngine
    ):
        # the strategy has one row per date, its child model two (e.g. two products)
        strategy = split_engine.add_strategy(MyStrategy(), "1d", name="alpha")
        strategy.store.set_df(pl.DataFrame({"date": SPLIT_DATES, "x": list(range(10))}))
        child = strategy.add_model(_SplitModel(LinearRegression()), name="child")
        child_dates = [date for date in SPLIT_DATES for _ in range(2)]
        child.store.set_df(pl.DataFrame({"date": child_dates, "x": list(range(20))}))
        strategy._is_built = child._is_built = split_engine._is_built = True
        y = pl.Series("y", list(range(20)))

        with split_engine.use_split("val"):
            assert child.apply_split(y).to_list() == _x_values(child)
            assert _x_values(child) == [14, 15, 16, 17]
            # the strategy has 10 rows, not y's 20
            with pytest.raises(ValueError, match="row-aligned"):
                cast("BacktestMixin", strategy).apply_split(y)


class TestTrainedOn:
    def test_stamps_the_active_split(
        self, split_engine: BacktestEngine, split_model: Any
    ):
        with split_engine.use_split("train"):
            [trained_on] = split_model._resolve_trained_on_for_save()

        assert trained_on.part == "train"
        assert trained_on.fold == 0
        assert trained_on.intervals == ((SPLIT_DATES[0], SPLIT_DATES[7]),)

    def test_trainval_is_allowed(self, split_engine: BacktestEngine, split_model: Any):
        with split_engine.use_split("trainval"):
            [trained_on] = split_model._resolve_trained_on_for_save()

        assert trained_on.intervals == ((SPLIT_DATES[0], SPLIT_DATES[9]),)

    def test_no_split_in_use_is_rejected(self, split_model: Any):
        with pytest.raises(RuntimeError, match="No dataset split is active"):
            split_model._resolve_trained_on_for_save()

    @pytest.mark.parametrize("part", ["val", "test"])
    def test_val_and_test_are_rejected(
        self, split_engine: BacktestEngine, split_model: Any, part: Any
    ):
        with (
            split_engine.use_split(part),
            pytest.raises(ValueError, match=f"trained on the {part} set"),
        ):
            split_model._resolve_trained_on_for_save()

    def test_without_dataset_splits_train_is_in_use(self):
        engine = BacktestEngine(
            data_range=("2024-01-01", "2024-01-10"), settings=BacktestEngineSettings()
        )
        model = _seed_model(engine)

        assert engine.context._active_split == ("train", 0)
        assert _x_values(model) == list(range(10))
        assert model._resolve_trained_on_for_save()[-1].part == "train"

    def test_all_train_split_is_explicit(self, mocker: MockerFixture):
        engine = BacktestEngine(
            data_range=("2024-01-01", "2024-01-10"),
            settings=BacktestEngineSettings(),
            dataset_splits=100,
        )
        model = _seed_model(engine)
        warning = mocker.patch.object(model.logger, "warning")

        with engine.use_split("train"):
            [trained_on] = model._resolve_trained_on_for_save()

        assert trained_on.part == "train"
        assert trained_on.intervals == (
            (SPLIT_DATES[0], SPLIT_DATES[-1] + datetime.timedelta(days=1)),
        )
        assert not any(
            "dataset_splits" in str(c.args[0]) for c in warning.call_args_list
        )

    def test_without_dataset_splits_it_is_the_whole_range(self):
        engine = BacktestEngine(
            data_range=("2024-01-01", "2024-01-10"), settings=BacktestEngineSettings()
        )
        model = _seed_model(engine)

        [trained_on] = model._resolve_trained_on_for_save()

        assert trained_on.part == "train"
        assert trained_on.intervals == (
            (SPLIT_DATES[0], SPLIT_DATES[-1] + datetime.timedelta(days=1)),
        )

    def test_is_frozen(self):
        from pydantic import ValidationError

        entry = _trained_on((JAN[0], JAN[7]))
        with pytest.raises(ValidationError):
            entry.part = "trainval"  # type: ignore[misc]

    def test_equality_with_sklearn_splitter(self):
        from sklearn.model_selection import KFold

        from pfund.backtest.cv.recipe import SplitRecipe

        def make() -> TrainedOn:
            return TrainedOn(
                data_start=datetime.date(2024, 1, 1),
                data_end=datetime.date(2024, 1, 10),
                split_recipe=SplitRecipe.from_input(
                    {"test": 0.2, "folds": KFold(n_splits=2)}, split_resolution="1d"
                ),
                part="train",
                fold=0,
                intervals=((JAN[0], JAN[4]),),
            )

        assert make() == make()

    def test_validates_invariants(self):
        from pydantic import ValidationError

        from pfund.backtest.cv.recipe import SplitRecipe

        recipe = SplitRecipe.from_input(721, split_resolution="1d")
        base: dict[str, Any] = {
            "data_start": datetime.date(2024, 1, 1),
            "data_end": datetime.date(2024, 1, 10),
            "split_recipe": recipe,
            "part": "train",
            "fold": 0,
            "intervals": ((JAN[0], JAN[7]),),
        }
        with pytest.raises(ValidationError, match="data_start"):
            TrainedOn.model_validate({**base, "data_start": datetime.date(2024, 1, 11)})
        with pytest.raises(ValidationError, match="'trainval' takes no fold"):
            TrainedOn.model_validate({**base, "part": "trainval", "fold": 0})
        with pytest.raises(
            ValidationError, match="'train' requires a non-negative fold"
        ):
            TrainedOn.model_validate({**base, "part": "train", "fold": None})
        with pytest.raises(
            ValidationError, match="'train' requires a non-negative fold"
        ):
            TrainedOn.model_validate({**base, "part": "train", "fold": -1})
        with pytest.raises(ValidationError, match="interval start"):
            TrainedOn.model_validate({**base, "intervals": ((JAN[7], JAN[7]),)})

    def test_data_selection_validates_invariants(self):
        from pydantic import ValidationError

        from pfund.backtest.cv.dataset_splits import DataSelection
        from pfund.backtest.cv.recipe import SplitRecipe

        recipe = SplitRecipe.from_input(721, split_resolution="1d")
        # open-ended (live trading) and nosplit (whole range in backtesting) are valid
        assert DataSelection() == DataSelection(data_start=None, data_end=None)
        assert (
            DataSelection(
                data_start=datetime.date(2024, 1, 1),
                data_end=datetime.date(2024, 1, 10),
                split_recipe=recipe,
                part="test",
                fold=None,
            ).part
            == "test"
        )
        with pytest.raises(ValidationError, match="data_start"):
            DataSelection(
                data_start=datetime.date(2024, 1, 11),
                data_end=datetime.date(2024, 1, 10),
            )
        with pytest.raises(ValidationError, match="fold requires a split part"):
            DataSelection(part=None, fold=0)
        with pytest.raises(ValidationError, match="'test' takes no fold"):
            DataSelection(part="test", fold=0)
        with pytest.raises(ValidationError, match="'val' requires a non-negative fold"):
            DataSelection(part="val", fold=None)
        with pytest.raises(ValidationError, match="'val' requires a non-negative fold"):
            DataSelection(part="val", fold=-1)

    def test_str_hides_holdout_fold_and_is_single_line(self):
        from sklearn.model_selection import KFold

        from pfund.backtest.cv.recipe import SplitRecipe

        holdout = _trained_on((JAN[0], JAN[7]))
        assert "\n" not in str(holdout)
        assert "(fold 0)" not in str(holdout)
        assert str(holdout).startswith(
            "train set [2024-01-01 00:00:00, 2024-01-08 00:00:00)"
        )

        cv = TrainedOn(
            data_start=datetime.date(2024, 1, 1),
            data_end=datetime.date(2024, 1, 10),
            split_recipe=SplitRecipe.from_input(
                {"test": 0.2, "folds": KFold(n_splits=2)}, split_resolution="1d"
            ),
            part="train",
            fold=1,
            intervals=((JAN[0], JAN[4]),),
        )
        assert "\n" not in str(cv)
        assert str(cv).startswith("train set (fold 1) ")


def _trained_on(*intervals: tuple[datetime.datetime, datetime.datetime]) -> Any:
    from pfund.backtest.cv.recipe import SplitRecipe

    return TrainedOn(
        data_start=datetime.date(2024, 1, 1),
        data_end=datetime.date(2024, 1, 10),
        split_recipe=SplitRecipe.from_input(100, split_resolution="1d"),
        part="train",
        fold=0,
        intervals=tuple(intervals),
    )


JAN = [datetime.datetime(2024, 1, day) for day in range(1, 12)]  # JAN[0] = 2024-01-01


class TestTrainedOnProperty:
    def test_save_sets_it(
        self, split_engine: BacktestEngine, split_model: Any, mocker: MockerFixture
    ):
        mocker.patch.object(split_model, "_encode", return_value=b"model")
        save_artifact = mocker.patch.object(split_model._feed, "save_artifact")

        with split_engine.use_split("train"):
            split_model.save()

        save_artifact.assert_called_once()
        assert [entry.intervals for entry in split_model.trained_on] == [
            ((JAN[0], JAN[7]),)
        ]

    def test_load_reads_it_from_the_stamp(
        self, split_model: Any, mocker: MockerFixture
    ):
        from pfund._pfeed_source.component.data_handler import (
            ModelArtifactMetadata,
        )

        metadata = ModelArtifactMetadata(
            component_sha256=split_model._component_sha256,
            source_sha256=split_model._source_sha256,
            trained_on=[_trained_on((JAN[0], JAN[7]))],
        )
        mocker.patch.object(
            split_model._feed, "load_artifact", return_value=(b"model", metadata)
        )
        mocker.patch.object(split_model, "_decode")
        mocker.patch.object(split_model, "_restore_state")
        mocker.patch.object(split_model, "_encode", return_value=b"model")

        # a path: after build, load() needs a split or a path
        split_model.load(artifact_path="model.safetensors")

        assert [entry.intervals for entry in split_model.trained_on] == [
            ((JAN[0], JAN[7]),)
        ]

    def test_retrained_on_another_split_raises_without_mtflow_run(
        self, split_engine: BacktestEngine, split_model: Any, mocker: MockerFixture
    ):
        from pfund.errors import InSampleWarning

        # v2: the weights changed after the train save, i.e. trained again under trainval
        mocker.patch.object(split_model, "_encode", side_effect=[b"v1", b"v2"])
        save_artifact = mocker.patch.object(split_model._feed, "save_artifact")

        with split_engine.use_split("train"):
            split_model.save()
        with (
            pytest.warns(InSampleWarning),
            split_engine.use_split("trainval"),
            pytest.raises(RuntimeError, match=r"reset\(\)"),
        ):
            split_model.save()

        # nothing written for trainval, trained_on is still the train save's
        save_artifact.assert_called_once()
        assert [entry.part for entry in split_model.trained_on] == ["train"]

    def test_unchanged_weights_keeps_trained_on_and_still_rejects_test(
        self, split_engine: BacktestEngine, split_model: Any, mocker: MockerFixture
    ):
        from pfund.errors import InSampleWarning

        mocker.patch.object(split_model, "_encode", return_value=b"same")
        mocker.patch.object(split_model._feed, "save_artifact")

        with split_engine.use_split("train"):
            split_model.save()
        # weights unchanged under trainval: keeps original trained_on
        with pytest.warns(InSampleWarning), split_engine.use_split("trainval"):
            split_model.save()
        assert [entry.part for entry in split_model.trained_on] == ["train"]
        # weights unchanged under test: still rejected
        with (
            split_engine.use_split("test"),
            pytest.raises(ValueError, match="trained on the test set"),
        ):
            split_model.save()

    def test_failed_save_restores_trained_on(
        self, split_engine: BacktestEngine, split_model: Any, mocker: MockerFixture
    ):
        mocker.patch.object(split_model, "_encode", return_value=b"v1")
        mocker.patch.object(
            split_model._feed, "save_artifact", side_effect=OSError("disk full")
        )

        with split_engine.use_split("train"), pytest.raises(OSError, match="disk full"):
            split_model.save()

        assert split_model.trained_on == []


class TestWarnIfInSample:
    def test_warns_after_save_without_load_on_overlapping_split(
        self, split_engine: BacktestEngine, split_model: Any, mocker: MockerFixture
    ):
        from pfund.errors import InSampleWarning

        mocker.patch.object(split_model, "_encode", return_value=b"model")
        mocker.patch.object(split_model._feed, "save_artifact")

        with split_engine.use_split("train"):
            split_model.save()

        # no load() was called; trainval overlaps train
        with (
            pytest.warns(InSampleWarning, match="'trainval' set:"),
            split_engine.use_split("trainval"),
        ):
            pass

    def test_holdout_warning_omits_fold_zero(
        self, split_engine: BacktestEngine, split_model: Any, mocker: MockerFixture
    ):
        from pfund.errors import InSampleWarning

        mocker.patch.object(split_model, "_encode", return_value=b"model")
        mocker.patch.object(split_model._feed, "save_artifact")

        # trained on trainval, then evaluated on train (overlaps, holdout fold 0)
        with split_engine.use_split("trainval"):
            split_model.save()

        with (
            pytest.warns(InSampleWarning) as record,
            split_engine.use_split("train"),
        ):
            pass

        message = str(record[0].message)
        assert "'train' set:" in message
        assert "(fold 0)" not in message


class TestSaveIsBacktestOnly:
    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(lambda model: model.reset(), id="reset"),
            pytest.param(lambda model: model.save(), id="save"),
            pytest.param(
                lambda model: model.save_checkpoint({}, step=1), id="save_checkpoint"
            ),
            pytest.param(
                lambda model: model.load_checkpoint(step=1), id="load_checkpoint"
            ),
            pytest.param(lambda model: model.load(split="train"), id="load_with_split"),
        ],
    )
    def test_raises_outside_the_backtest_engine(self, call: Callable[[Any], Any]):
        # not adopted by a BacktestEngine, e.g. a model under a TradeEngine
        model = _SplitModel(LinearRegression())

        with pytest.raises(RuntimeError, match="only available in backtesting"):
            call(model)

    def test_child_model_cannot_reset_and_does_not_snapshot_initial_weights(
        self, strategy: Any
    ):
        child = strategy.add_model(_SplitModel(LinearRegression()), name="child")

        assert child._initial_weights is None
        with pytest.raises(RuntimeError, match="only a top-level model"):
            child.reset()


class TestBacktestModelAutoLoad:
    def test_top_level_backtestee_sets_auto_load_false(self, engine: BacktestEngine):
        model = engine.add_model(_SplitModel(LinearRegression()), "1d")

        assert model._load_path is False

    def test_child_model_skips_load_when_load_false(
        self, strategy: Any, mocker: MockerFixture
    ):
        child = strategy.add_model(
            _SplitModel(LinearRegression()), name="child", load=False
        )
        load_mock = mocker.patch.object(child, "load")
        mocker.patch("pfund.backtest._mixins.backtest_mixin.BacktestMixin._materialize")

        # nothing loaded: raises before its saved trading df would be reused
        with pytest.raises(RuntimeError, match="has not been loaded"):
            child._materialize()

        load_mock.assert_not_called()

    def test_child_model_passes_explicit_artifact_path_to_load(
        self, strategy: Any, mocker: MockerFixture
    ):
        child = strategy.add_model(
            _SplitModel(LinearRegression()),
            name="child",
            load="split=721_1d/trainval/model.joblib",
        )
        # a real load() sets the hash _assert_loaded() checks
        load_mock = mocker.patch.object(
            child,
            "load",
            side_effect=lambda **_: setattr(child, "_last_weights_sha256", "loaded"),
        )
        mocker.patch("pfund.backtest._mixins.backtest_mixin.BacktestMixin._materialize")

        child._materialize()

        load_mock.assert_called_once_with(
            artifact_path="split=721_1d/trainval/model.joblib"
        )

    def test_child_model_preserves_missing_explicit_artifact_path_error(
        self, strategy: Any, mocker: MockerFixture
    ):
        child = strategy.add_model(
            _SplitModel(LinearRegression()),
            name="child",
            load="/missing/model.joblib",
        )
        mocker.patch.object(
            child, "load", side_effect=FileNotFoundError("/missing/model.joblib")
        )

        with pytest.raises(FileNotFoundError, match=r"/missing/model\.joblib"):
            child._materialize()


class TestLoadBeforeRun:
    def test_backtestee_is_told_to_load_after_run(self, engine: BacktestEngine):
        model = engine.add_model(_SplitModel(LinearRegression()), "1d")

        with pytest.raises(
            RuntimeError, match=r"call model\.load\(\) after engine\.run\(\)"
        ):
            model.load(artifact_path="model.safetensors")

    def test_child_model_is_told_to_pass_load_when_adding(self, strategy: Any):
        child = strategy.add_model(
            _SplitModel(LinearRegression()), name="child", load=False
        )

        with pytest.raises(
            RuntimeError, match="pass load=True or load=<artifact_path> when adding it"
        ):
            child.load(artifact_path="model.safetensors")


class TestStrategyAccountsInSetup:
    """A strategy's simulated accounts are part of its setup, so its artifacts go stale when they change."""

    @staticmethod
    def _component_sha256(**account_kwargs: Any) -> str:
        engine = BacktestEngine(data_range="1y", settings=BacktestEngineSettings())
        strategy = engine.add_strategy(MyStrategy(), "1m", name="alpha")
        # named: a default name counts up per account created in the process, e.g. SimulatedAccount-2
        strategy.add_account(
            pf.SimulatedAccount("bybit", name="main", **account_kwargs)
        )
        sha256 = strategy._component_sha256
        BacktestEngine._remove_singleton()
        return sha256

    def test_same_accounts_give_the_same_hash(self):
        assert self._component_sha256(
            balances={"USDT": 10_000}
        ) == self._component_sha256(balances={"USDT": 10_000})

    def test_other_balances_change_the_hash(self):
        assert self._component_sha256(
            balances={"USDT": 10_000}
        ) != self._component_sha256(balances={"USDT": 1_000_000})

    def test_other_positions_change_the_hash(self):
        assert self._component_sha256(
            positions={"BTC_USDT_PERP": 0.1}
        ) != self._component_sha256(positions={"BTC_USDT_PERP": 0.2})


class TestPrepareRun:
    """default_run is never cleared nor given an identity, an mtflow run keeps one identity."""

    @staticmethod
    def _set_run(engine: BacktestEngine, run: str | None) -> None:
        engine._feed.set_run(
            env=engine.env,
            lakehouse_path=engine.context.lakehouse_path,
            project=None,
            run=run,
        )

    def test_default_run_is_left_as_is(
        self, engine: BacktestEngine, mocker: MockerFixture
    ):
        self._set_run(engine, run=None)
        clear_run = mocker.patch.object(engine._feed, "clear_run")
        mocker.patch.object(engine, "_get_run_identity", return_value="a")
        engine._prepare_run(project=None, run=None)
        mocker.patch.object(engine, "_get_run_identity", return_value="b")
        engine._prepare_run(project=None, run=None)

        clear_run.assert_not_called()
        assert engine._feed.load_run_identity() is None

    def test_tracked_run_accepts_its_own_identity(
        self, engine: BacktestEngine, mocker: MockerFixture
    ):
        self._set_run(engine, run="run_001")
        mocker.patch.object(engine, "_get_run_identity", return_value="a")
        engine._prepare_run(project=None, run="run_001")
        engine._prepare_run(project=None, run="run_001")

        assert engine._feed.load_run_identity() == "a"

    def test_tracked_run_rejects_another_identity(
        self, engine: BacktestEngine, mocker: MockerFixture
    ):
        self._set_run(engine, run="run_001")
        mocker.patch.object(engine, "_get_run_identity", return_value="a")
        engine._prepare_run(project=None, run="run_001")
        mocker.patch.object(engine, "_get_run_identity", return_value="b")

        with pytest.raises(RuntimeError, match="holds another run"):
            engine._prepare_run(project=None, run="run_001")

    def test_run_identity_changes_with_dataset_splits(self):
        eng1 = BacktestEngine(
            data_range=("2024-01-01", "2024-01-10"),
            settings=BacktestEngineSettings(),
            dataset_splits=721,
        )
        eng1.add_feature(MyFeature(), "1d", name="f")
        id1 = eng1._get_run_identity()
        BacktestEngine._remove_singleton()

        eng2 = BacktestEngine(
            data_range=("2024-01-01", "2024-01-10"),
            settings=BacktestEngineSettings(),
            dataset_splits=622,
        )
        eng2.add_feature(MyFeature(), "1d", name="f")
        id2 = eng2._get_run_identity()
        assert id1 != id2


class TestRegressionFixes:
    def test_engine_add_feature_respects_default_df_form(self, engine: BacktestEngine):
        import talib

        sma = engine.add_feature(pf.Indicator(talib.SMA, timeperiod=3), "1d")
        assert sma.df_form == "long"

    def test_set_signal_cols_rejects_reserved_bar_keys(self, engine: BacktestEngine):
        feat = engine.add_feature(MyFeature(), "1d", name="feat")
        for key_col in ("date", "product", "resolution"):
            with pytest.raises(ValueError, match="reserved bar key"):
                feat.set_signal_cols([key_col])

    def test_update_df_rejects_signal_col_clashing_with_input_column(
        self, engine: BacktestEngine
    ):
        feat = engine.add_feature(MyFeature(), "1d", name="close", df_form="long")
        orig_df = _long_df(3, ["BTC"]).with_columns(pl.lit(100.0).alias("close"))
        feat.store.set_df(orig_df)

        with pytest.raises(ValueError, match="clash with existing columns in X"):
            feat.update_df(pl.Series([1.0, 2.0, 3.0]))

        # _signal_cols and store._df are rolled back untouched
        assert feat.get_signal_cols() == []
        assert feat.df.equals(orig_df)
        assert feat.X.equals(orig_df)

    def test_full_df_works_on_spine_from_child_component(self):
        eng = BacktestEngine(
            data_range=("2024-01-01", "2024-01-10"),
            settings=BacktestEngineSettings(),
            dataset_splits=721,
        )
        model = _seed_model(eng)
        with eng.use_split("train"):
            assert model.full_df.equals(model.df)
            assert model.full_df.get_column("date").to_list() == SPLIT_DATES[:7]

    def test_strategy_backtest_rejects_input_remark_column(
        self, engine: BacktestEngine
    ):
        class VectorizedStrategy(MyStrategy):
            def backtest(self, X: pl.DataFrame) -> pl.DataFrame:
                return X

        strat = engine.add_strategy(VectorizedStrategy(), "1d", name="alpha")
        df = _long_df(3, ["BTC"]).with_columns(
            pl.lit("1_DAY").alias("resolution"),
            pl.lit(100.0).alias("open"),
            pl.lit(105.0).alias("high"),
            pl.lit(95.0).alias("low"),
            pl.lit(100.0).alias("close"),
            pl.lit("note").alias("remark"),
        )
        with pytest.raises(ValueError, match="clash with backtest output columns"):
            strat.backtest(df)

    def test_wide_parent_preserves_long_exact_child_cols_when_dates_disjoint(
        self, engine: BacktestEngine
    ):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class _FakeProduct:
            name: str

        @dataclass(frozen=True)
        class _FakeData:
            product: _FakeProduct
            resolution: Resolution

        parent = engine.add_model(
            _SplitModel(LinearRegression()), "1d", name="parent", df_form="wide"
        )
        child = parent.add_feature(MyFeature(), "1d", name="child_f", df_form="long")
        parent_dates = SPLIT_DATES[:3]
        child_dates = SPLIT_DATES[5:8]
        # Seed parent market data on days 0..2 and child signals on disjoint days 5..7
        fake_data = _FakeData(_FakeProduct("BTC"), Resolution("1d"))
        parent.market_data_store._datas["BTC"] = {"1d": cast("Any", fake_data)}
        parent.market_data_store._data_as_features = True
        parent.market_data_store._df = pl.DataFrame(
            {
                "date": parent_dates,
                "product": ["BTC"] * 3,
                "resolution": ["1_DAY"] * 3,
                "close": [100.0, 101.0, 102.0],
                "source_type": ["BATCH"] * 3,
            }
        )
        child.set_signal_cols(["child_f"])
        child.store.set_df(
            pl.DataFrame(
                {
                    "date": child_dates,
                    "product": ["BTC"] * 3,
                    "resolution": ["1_DAY"] * 3,
                    "child_f": [1.0, 2.0, 3.0],
                }
            )
        )

        features_df = parent._build_features_df().to_native()
        assert "BTC:1_DAY:child_f" in features_df.columns
        assert features_df["BTC:1_DAY:child_f"].null_count() == 3
