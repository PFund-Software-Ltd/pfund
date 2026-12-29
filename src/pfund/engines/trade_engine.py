from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast, override

if TYPE_CHECKING:
    from mtflow.tracking.run import MTFlowRun
    from pfeed.engine import DataEngine
    from pfeed.market.feed import MarketFeed
    from pfeed.streaming.zeromq import ZeroMQ
    from pfund_blocks.datas import BaseData, MarketData
    from pfund_blocks.entities import BaseAccount, BaseVenue
    from pfund_blocks.entities.venues.venue_base import VenueConfig
    from pfund_blocks.resolution import Resolution
    from pfund_blocks.typing import Message, TradingVenue

    from pfund.data_config import DataConfig
    from pfund.engines.base_engine import DataRangeDict
    from pfund.typing import Component, ComponentProxy

import logging
import queue
import time
from threading import Event, Thread

from apscheduler.schedulers.background import BackgroundScheduler
from pfeed.io.table_io import TableIO
from pfeed.streaming.zeromq import (
    ZeroMQDataChannel,
)
from pfund_blocks.entities.balances.balance_update import BalanceUpdate
from pfund_blocks.entities.orders.order_update import OrderUpdate
from pfund_blocks.entities.positions.position_update import PositionUpdate
from pfund_blocks.entities.trades.trade_update import TradeUpdate
from pfund_blocks.enums import DataCategory
from pfund_blocks.enums.env import Environment
from pfund_kit.utils import get_notebook_type

from pfund.data_config import get_default_io
from pfund.engines.base_engine import BaseEngine
from pfund.engines.contexts.base_engine_context import BaseEngineContext
from pfund.engines.settings.trade_engine_settings import TradeEngineSettings


class TradeEngine(
    BaseEngine[TradeEngineSettings, BaseEngineContext[TradeEngineSettings]]
):
    def __init__(
        self,
        *,
        env: Literal[
            Environment.SANDBOX,
            Environment.PAPER,
            Environment.LIVE,
            "SANDBOX",
            "PAPER",
            "LIVE",
        ] = Environment.SANDBOX,
        name: str = "engine",
        data_range: str
        | Resolution
        | DataRangeDict
        | tuple[str, str]
        | Literal["ytd"]
        | None = None,
        settings: TradeEngineSettings | None = None,
    ):
        """
        Args:
            name: engine name
            data_range: range of data to be used for the engine,
                or None to skip historical materialization and start with live data
                when it is a string, it is a resolution, e.g. '1m', '1d', '1w', '1mo', '1y'
                when it is a dict, it is a dict with keys 'start_date' and 'end_date',
                    e.g. {'start_date': '2024-01-01', 'end_date': '2024-12-31'}
                when it is a tuple, it is (start_date, end_date),
                    e.g. ('2024-01-01', '2024-12-31')
            settings:
                if not provided, settings.toml will be used.
                if provided, will override the settings in settings.toml.
        """
        _env = Environment(env.upper())

        if _env not in (Environment.SANDBOX, Environment.PAPER, Environment.LIVE):
            raise ValueError(f"environment {_env} is not supported")

        # NOTE: re-running a cell replaces the engine, and a notebook can start one by itself (e.g. when opened),
        # as a script the same notebook file runs once
        if get_notebook_type() is not None:
            raise RuntimeError(
                "TradeEngine can't run in a notebook, run the file as a script instead, "
                + "e.g. `python my_strategy.py` (a marimo notebook is also a script)"
            )

        super().__init__(
            env=env,
            name=name,
            data_range=data_range,
            settings=settings,
        )

        # FIXME: do NOT allow LIVE env for now
        if self.env == Environment.LIVE:
            raise ValueError(f"{env=} is not allowed for now")

        self._proxy: ZeroMQ | None = None
        self._worker: ZeroMQ | None = None
        self._data_engine: DataEngine | None = None
        self._zmq_thread: Thread | None = None
        self._updates_thread: Thread | None = None
        # stops the zmq and updates loops, they start before the engine is running (see run())
        self._stop_loops = Event()
        self._owns_ray = False
        self._queue: queue.Queue[Any] = queue.Queue()
        self._scheduler: BackgroundScheduler = BackgroundScheduler()
        self._schedule_jobs(self._scheduler)

    def _get_pfeed_stream_kwargs(self) -> dict[str, Any]:
        return {"env": self.env}

    def _setup_data_engine(self):
        import pfeed as pe
        from pfeed.streaming.zeromq import ZeroMQ

        def _collect_msg(msg: Message):
            for strategy in self._strategies.values():
                strategy._databoy._collect(msg=msg)

        is_using_zmq = self._is_using_zmq()
        # NOTE: with zmq, the components receive the data on the data engine's XPUB, otherwise via the callback (with or without Ray)
        self._data_engine = pe.DataEngine(
            callback=None if is_using_zmq else _collect_msg
        )

        if is_using_zmq:
            # set up publishing for data engine
            sender_name = "data_engine"
            zmq_url = self.settings.zmq_urls.get(sender_name, ZeroMQ.DEFAULT_URL)
            zmq_port = self.settings.zmq_ports.get(sender_name, None)
            self._data_engine.setup_publishing(
                zmq_url=zmq_url,
                zmq_sender_port=zmq_port,
            )
            data_engine_zmq = self._data_engine._msg_queue
            assert data_engine_zmq is not None, "data engine zmq is not set"
            self.settings.zmq_urls.update({sender_name: zmq_url})
            data_engine_port = data_engine_zmq.get_ports_in_use(data_engine_zmq.sender)[
                0
            ]
            self.settings.zmq_ports.update({sender_name: data_engine_port})

        # data engine creates feeds and subscribes to market data to prepare for streaming
        for data, config in self._get_all_data_configs().items():
            if data.category != DataCategory.MARKET_DATA:
                raise NotImplementedError(f"Unhandled data type: {type(data)}")
            data = cast("MarketData", data)
            feed = cast(
                "MarketFeed[Any, Any, Any, Literal[True]]",
                self._data_engine.add_feed(
                    data_source=data.source,
                    data_category=data.category,
                    num_workers=config.num_stream_workers,
                ),
            )
            if data.resolution.is_bar():
                # bar data is stored so that the data df can be rebuilt after a restart,
                # a bar resolution resampled by pfeed (e.g. 1m bars from ticks) is stored as the resampled bars.
                # appending needs a datalake io (e.g. not ParquetIO)
                stream_io = (
                    config.io if isinstance(config.io, TableIO) else get_default_io()
                )
            else:
                # tick/quote data only feeds on_tick()/on_quote(), old ones are of no use, recording them is pfeed's job
                stream_io = None
            feed.stream(
                product=str(data.product.basis),
                # NOTE: VERY IMPORTANT, pfeed must build the same product name as pfund, since the name is part of the zmq channel
                # (see pfeed's MarketDataModel.create_zmq_channel). If they differ, e.g. pfund's product has a custom name,
                # pfeed publishes on a channel pfund isn't subscribed to, and pfund silently receives no data.
                symbol=data.product.symbol,
                name=data.product.name,
                resolution=repr(data.resolution),
                # None lets pfeed pick the source of a bar resolution the venue doesn't stream
                resample_from=config.resample.get(data.resolution),
                data_origin=data.origin,
                io=stream_io,
                **self._get_pfeed_stream_kwargs(),
                **data.product.specs,
            )

    def _setup_proxy(self):
        import zmq
        from pfeed.market.data_model import MarketDataModel
        from pfeed.streaming.zeromq import ZeroMQ

        self._proxy = ZeroMQ(
            name=self.name + "_proxy",
            logger=self._logger,
            io_threads=2,
            sender_type=zmq.XPUB,  # publish order updates (from websocket), engine states, to components and external listeners
            receiver_type=zmq.SUB,  # subscribe to data engine, component's logs (if using ray) etc.
        )
        # NOTE: decodes the data engine's market data back into Bar/Tick, other channels (e.g. logging) stay untyped
        for data in self._get_all_datas():
            if data.category == DataCategory.MARKET_DATA:
                market_data = cast("MarketData", data)
                self._proxy.register_codec(
                    MarketDataModel.create_zmq_channel(
                        market_data.product, market_data.resolution
                    ),
                    MarketDataModel.StreamMessage,
                    MarketDataModel.enc_hook,
                    MarketDataModel.dec_hook,
                )
        zmq_url = self.settings.zmq_urls.get(self.name, ZeroMQ.DEFAULT_URL)
        zmq_port = self.settings.zmq_ports.get(self.name, None)
        self._proxy.bind(
            socket=self._proxy.sender,
            port=zmq_port,
            url=zmq_url,
        )
        self.settings.zmq_urls.update({self.name: zmq_url})
        zmq_port = self._proxy.get_ports_in_use(self._proxy.sender)[0]
        self.settings.zmq_ports.update({self.name: zmq_port})
        self._logger.debug(f"{self.name} zmq proxy binded to {zmq_url}:{zmq_port}")

        # proxy connects to data engine and component's ZMQPubHandler (if using ray)
        for zmq_name, zmq_port in self.settings.zmq_ports.items():
            if zmq_name == "data_engine":
                zmq_url = self.settings.zmq_urls["data_engine"]
            else:
                is_component_logger = zmq_name.endswith("_logger")
                if is_component_logger:
                    component_name = zmq_name.replace("_logger", "")
                    zmq_url = self.settings.zmq_urls[component_name]
                else:
                    continue
            self._proxy.connect(
                socket=self._proxy.receiver,
                port=zmq_port,
                url=zmq_url,
            )
            self._logger.debug(
                f"{self.name} zmq proxy connected to {zmq_name} at {zmq_url}:{zmq_port}"
            )
        # subscribe XSUB to all topics from all connected upstream publishers
        self._proxy.receiver.setsockopt(zmq.SUBSCRIBE, b"")

    def _setup_worker(self):
        import zmq
        from pfeed.streaming.zeromq import ZeroMQ

        # pull from component, e.g. orders
        self._worker = ZeroMQ(
            name=self.name + "_worker", logger=self._logger, receiver_type=zmq.PULL
        )
        for zmq_name, zmq_port in self.settings.zmq_ports.items():
            if zmq_name in [self.name, "data_engine"] or zmq_name.endswith("_logger"):
                continue
            is_component_data_zmq = zmq_name.endswith("_data")
            if is_component_data_zmq:
                component_name = zmq_name.replace("_data", "")
            else:
                component_name = zmq_name
            zmq_url = self.settings.zmq_urls[component_name]
            self._worker.connect(
                socket=self._worker.receiver,
                port=zmq_port,
                url=zmq_url,
            )
            self._logger.debug(
                f"{self.name} zmq worker connected to {zmq_name} at {zmq_url}:{zmq_port}"
            )

    def _is_using_zmq(self):
        """Returns True if any strategy is remote or has any remote component.
        Data streamed with Ray (num_stream_workers) doesn't need ZeroMQ, the data engine's
        callback receives the Ray workers' outputs too.
        """

        def _has_any_remote_component(component: Component | ComponentProxy) -> bool:
            for _component in component.get_components():
                if _component.is_remote() or _has_any_remote_component(_component):
                    return True
            return False

        for strategy in self._strategies.values():
            if strategy.is_remote() or _has_any_remote_component(strategy):
                return True
        return False

    def _run_zmq_loop(self):
        """ZMQ I/O loop — only runs when self._is_using_zmq().

        Owns the RECEIVE side only: the proxy's SUB receiver and the worker's PULL. It
        never sends on the proxy — all outbound publishing happens in _run_updates_loop
        (which solely owns the proxy's XPUB sender). The two loops share the _proxy
        wrapper but touch disjoint sockets, which ZeroMQ permits (thread-safe context,
        one socket per thread). Sockets are built in _setup() and torn down in
        _teardown(), both on the main thread.
        """
        assert self._proxy is not None, "proxy is not set"
        assert self._worker is not None, "worker is not set"

        while not self._stop_loops.is_set():
            try:
                if msg := self._proxy.recv():
                    channel, topic, data, msg_ts = msg

                    if channel == ZeroMQDataChannel.logging:
                        log_level: str = topic
                        log_level: int = logging._nameToLevel.get(
                            log_level.upper(), logging.DEBUG
                        )
                        self._logger.log(log_level, f"{data}")
                    else:
                        # TEMP
                        print("proxy recv:", channel, topic, data, msg_ts)

                        self._logger.debug(f"{channel} {topic} {data} {msg_ts}")
                    # TODO: broker._distribute_msgs(channel, topic, data)

                # TODO: receive positions, balances, components orders etc.
                if msg := self._worker.recv():
                    channel, topic, data, msg_ts = msg

                    # TEMP
                    print("worker recv:", channel, topic, data, msg_ts)

                    # TODO: draft only, BaseVenue has neither of the two methods
                    venue = self.get_venue(...)  # ty: ignore[invalid-argument-type]
                    venue._run_coroutine_threadsafe(  # ty: ignore[missing-attribute]
                        func=venue.place_orders,  # ty: ignore[missing-attribute]
                        args=(...,),
                        kwargs={...},
                    )
            except Exception:
                self._logger.exception(f"Exception in {self.name} _run_zmq_loop():")
            except KeyboardInterrupt:
                self._logger.warning("KeyboardInterrupt received, ending ZMQ loop")
                break

    def _run_updates_loop(self):
        """Drain venue updates -> managers -> publish outward. ALWAYS runs.

        Venues push Balance/Position/Order/Trade updates into self._queue via
        venue._set_queue(), regardless of ZMQ. This loop is the single consumer, so the
        manager-routing runs identically in local and ZMQ modes with no duplicated code.
        Runs in its own thread; blocks on the queue (no busy-spin) and re-checks
        the stop event every 100ms for clean shutdown.
        """
        while not self._stop_loops.is_set():
            try:
                update = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                match update:
                    case BalanceUpdate():
                        self._portfolio_manager.on_balance_update(update)
                    case PositionUpdate():
                        self._portfolio_manager.on_position_update(update)
                    case OrderUpdate():
                        self._order_manager.on_order_update(update)  # ty: ignore[missing-attribute]  # TODO: live trading
                    case TradeUpdate():
                        self._order_manager.on_trade_update(update)  # ty: ignore[missing-attribute]  # TODO: live trading

                # publish outward: ZMQ path sends on the proxy's XPUB sender (this thread
                # solely owns that socket); local path delivers in-process to strategies.
                if self._proxy is not None:
                    # TODO(#2): derive the private channel/topic (venue.account.channel)
                    #   from update.account + type via create_private_channel, instead of
                    #   these placeholders (the old drain reused stale recv channel/topic).
                    channel, topic = "", ""

                    # TODO: only send to strategies
                    self._proxy.send(
                        channel, topic, data=update.model_dump(mode="json")
                    )
                else:
                    # local path: call the owning strategy's sink directly, no zmq hop.
                    # TODO: route by update.account instead of broadcasting to all.
                    for strategy in self._strategies.values():
                        strategy._on_update(update)
            except Exception:
                self._logger.exception(f"Exception in {self.name} _run_updates_loop():")

    def _schedule_jobs(self, scheduler: BackgroundScheduler):
        scheduler.add_job(self._get_trading_states, "interval", seconds=10)

    def _get_trading_states(self):
        THROTTLE = 0.5  # seconds between endpoint types, to not hammer the venue

        def _fetch(venue: BaseVenue, func_name: str, account: BaseAccount):
            func = getattr(venue, func_name)
            # TODO: live trading, not in BaseVenue
            venue._run_coroutine_threadsafe(func, args=(account,))  # ty: ignore[missing-attribute]

        pairs = [(v, a) for v in self._venues.values() for a in v.accounts.values()]
        for func_name in ("get_balances", "get_positions", "get_orders", "get_trades"):
            for venue, account in pairs:
                _fetch(venue, func_name, account)
            time.sleep(THROTTLE)

    @override
    def _create_venue(
        self, venue: TradingVenue, config: VenueConfig | None = None
    ) -> BaseVenue:
        trading_venue = super()._create_venue(venue, config=config)
        # NOTE: the queue is how the venue pushes updates (e.g. fills, balances) back to the updates loop,
        # needed by both the real venue (PAPER/LIVE) and the simulated venue (SANDBOX)
        trading_venue._set_queue(self._queue)
        return trading_venue

    @override
    def _build(self) -> None:
        if not self._is_built:
            from pfund_kit.utils.ray import is_ray_initialized

            # NOTE: before any Ray actor is created, i.e. before gathering (ActorProxy creates its actor on first use)
            # Ray already running means someone else owns it, e.g. this engine
            # runs inside a Ray actor; shutting it down would kill that actor.
            self._owns_ray = not is_ray_initialized()
        super()._build()

    @override
    def _prepare_run(self, *, project: str | None, run: str | None) -> None:
        """Every start is a new run: default_run is cleared, an mtflow run is always new.

        Unlike backtesting, a run is never reused: there are no splits or backtest modes to accumulate in it.
        """
        if run is None:
            self._clear_run(
                reason="every start is a new run, use mtflow to keep past runs"
            )

    def _clear_run(self, reason: str | None = None) -> None:
        """Deletes everything default_run stored, see PFundEngineFeed.clear_run().

        Args:
            reason: why it's cleared, logged as a warning, e.g. it holds another run. None clears it silently.
        """
        from pfund._pfeed_source.base.data_model import PFundBaseDataModel

        if reason is not None:
            self._logger.warning(
                f"clearing {PFundBaseDataModel.DEFAULT_RUN_NAME}: {reason}"
            )
        self._feed.clear_run()

    @override
    def run(self, *, run: MTFlowRun | None = None):
        if self.is_running():
            raise RuntimeError("Engine is already running")
        error: Exception | None = None
        try:
            # NOTE: before _build(), which stores the artifacts under the mtflow run
            self._set_mtflow_run(run)
            self._build()
            # NOTE: venues and loops must be up before the strategies start, on_start() may place orders
            self._setup()
            super().run(run=run)
            if self._data_engine:
                self._data_engine.run()  # blocking call
            else:
                while self.is_running():
                    time.sleep(0.1)
        except KeyboardInterrupt:
            self._logger.warning(f"KeyboardInterrupt received, ending {self.name}")
        except Exception as exc:
            self._logger.exception(f"Exception in {self.name} run():")
            error = exc
            raise
        finally:
            try:
                self.end()
            except Exception:
                if error is None:
                    raise
                # e.g. run() failed halfway through the setup, the caller needs that error, not this one
                self._logger.exception(f"Exception in {self.name} end():")

    def _get_all_datas(self) -> set[BaseData]:
        return set(self._get_all_data_configs())

    def _get_all_data_configs(self) -> dict[BaseData, DataConfig]:
        """Collects every component's data with its config.

        Components share one feed per data (e.g. two strategies both adding BYBIT BTC 1m),
        so the settings the feed uses must agree across them.

        Raises:
            ValueError: if the same data is added by components with different stream settings.
        """
        data_configs: dict[BaseData, DataConfig] = {}
        owners: dict[BaseData, str] = {}
        for strategy in self._strategies.values():
            for component in (strategy, *strategy.get_components()):
                for data, config in component.get_data_configs().items():
                    if data not in data_configs:
                        data_configs[data] = config
                        owners[data] = component.name
                        continue
                    existing = data_configs[data]
                    # NOTE: io is compared by where it points, not by identity, a remote component's
                    # config is a copy, so even the same io (e.g. the default) is a different object
                    if (
                        existing.num_stream_workers,
                        type(existing.io),
                        getattr(existing.io, "_base_path", None),
                    ) != (
                        config.num_stream_workers,
                        type(config.io),
                        getattr(config.io, "_base_path", None),
                    ):
                        raise ValueError(
                            f"{data} is added by '{owners[data]}' and '{component.name}' with different "
                            + "stream settings (num_stream_workers, io), they share one feed so these must match"
                        )
        return data_configs

    def _setup(self):
        """Runtime wiring before the strategies start, the components are already built."""
        self._stop_loops.clear()
        for strategy in self._strategies.values():
            strategy._setup_scheduler()
            for account in strategy.get_accounts():
                self._add_account(account)
        for data in self._get_all_datas():
            if data.category == DataCategory.MARKET_DATA:
                market_data = cast("MarketData", data)
                self._add_product(market_data.product)
            else:
                raise NotImplementedError(f"Unhandled data type: {type(data)}")
        if self.settings.auto_stream:
            self._setup_data_engine()
        if self._is_using_zmq():
            # build the proxy/worker sockets on the main thread, then hand each loop its
            # own: the I/O loop reads (SUB + PULL), the updates loop writes (XPUB) —
            # disjoint sockets, one context. Order matters: _setup_worker() must run
            # after strategy messaging so component data ports are already registered.
            self._setup_proxy()
            for strategy in self._strategies.values():
                strategy._setup_messaging()
            self._setup_worker()
            self._zmq_thread = Thread(target=self._run_zmq_loop, daemon=True)
            self._zmq_thread.start()
        else:
            # TODO
            # pure-local path: no zmq loop
            pass
        # the updates loop drains venue updates -> managers -> publish, ALWAYS (zmq or not)
        self._updates_thread = Thread(target=self._run_updates_loop, daemon=True)
        self._updates_thread.start()
        for venue in self._venues.values():
            venue.start()  # ty: ignore[missing-attribute]  # TODO: live trading, not in BaseVenue
        self._get_trading_states()  # initial fetch
        self._scheduler.start()

    def _teardown(self):
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
        for venue in self._venues.values():
            venue.stop()  # ty: ignore[missing-attribute]  # TODO: live trading, not in BaseVenue
        if self._data_engine:
            self._data_engine.end()
        # join both loops before touching their sockets, each exits within its poll/timeout window
        self._stop_loops.set()
        for thread_name, thread in (
            ("zmq", self._zmq_thread),
            ("updates", self._updates_thread),
        ):
            if thread and thread.is_alive():
                self._logger.debug(
                    f"{self.name} waiting for {thread_name} thread to finish"
                )
                thread.join(timeout=10)
                self._logger.debug(
                    f"{self.name} {thread_name} thread finished (alive={thread.is_alive()})"
                )
        # tear down zmq sockets on the main thread, now that both loops have stopped
        if self._proxy is not None:
            self._proxy.terminate()
        if self._worker is not None:
            self._worker.terminate()
        from pfund_kit.utils.ray import shutdown_ray

        if self._owns_ray:
            shutdown_ray()

    @override
    def end(self, reason: str = ""):
        # NOTE: strategies stop first, then the venues, loops and Ray are torn down
        super().end(reason=reason)
        self._teardown()
