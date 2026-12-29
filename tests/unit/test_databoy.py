from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

from types import SimpleNamespace

import pytest
from pfund_blocks.datas import Bar, BarData, QuoteData, TickData
from pfund_blocks.resolution import Resolution

from pfund.databoy import DataBoy

PRODUCT: Any = SimpleNamespace(name="BTC_USDT_PERP")
START_TS = 1_735_689_600 * 10**9
END_TS = START_TS + 60 * 10**9


def _bar_data(is_closed: bool) -> BarData:
    data = BarData(product=PRODUCT, resolution=Resolution("1m"))
    data.update(
        Bar(
            resolution=data.resolution,
            start_ts=START_TS,
            end_ts=END_TS,
            updated_ts=END_TS,
            open=1.0,
            high=1.0,
            low=1.0,
            close=1.0,
            volume=1.0,
            is_closed=is_closed,
        )
    )
    return data


@pytest.fixture
def component(mocker: MockerFixture) -> Any:
    component = mocker.MagicMock()
    component.name = "model"
    component.resolution = Resolution("1m")
    return component


@pytest.mark.parametrize(
    ("data", "handler"),
    [
        (QuoteData(PRODUCT, Resolution("1q")), "on_quote"),
        (TickData(PRODUCT, Resolution("1t")), "on_tick"),
        (_bar_data(is_closed=False), "on_bar"),
    ],
)
def test_deliver_calls_the_handler_of_the_data(
    component: Any, data: Any, handler: str
) -> None:
    DataBoy(component)._deliver(data)

    getattr(component, handler).assert_called_once_with(data)
    component.step.assert_not_called()
    # _deliver() logs exceptions instead of raising them
    component.logger.exception.assert_not_called()


def test_deliver_steps_only_on_closed_bars_of_the_component_resolution(
    component: Any,
) -> None:
    data = _bar_data(is_closed=True)
    DataBoy(component)._deliver(data)
    component.step.assert_called_once_with(data)

    component.step.reset_mock()
    component.resolution = Resolution("5m")
    DataBoy(component)._deliver(data)
    component.step.assert_not_called()


def test_signals_are_joined_by_the_bar_they_were_computed_from(
    component: Any, mocker: MockerFixture
) -> None:
    """A child's signals of another bar are dropped, the parent waits for the ones of its current bar."""
    child = mocker.MagicMock()
    child.name = "child"
    component.get_components.return_value = [child]
    component.settings.signals_timeout = 10
    data = _bar_data(is_closed=True)

    sender = DataBoy(child)
    sender._signals_zmq = mocker.MagicMock()
    sender._publish_signals({"signal": 1.0}, data)  # ty: ignore[invalid-argument-type]
    published = sender._signals_zmq.send.call_args.kwargs["data"]
    assert published["bar_end_ts"] == END_TS

    receiver = DataBoy(component)
    receiver._data_zmq = mocker.MagicMock()
    receiver._signals_zmq = mocker.MagicMock()
    stale = {"bar_end_ts": START_TS, "signals": {"signal": -1.0}}
    receiver._signals_zmq.recv.side_effect = [
        ("signal", "child", stale, 0.0),
        ("signal", "child", published, 0.0),
    ]
    assert receiver._wait_for_components_signals(data) == {"child": {"signal": 1.0}}
