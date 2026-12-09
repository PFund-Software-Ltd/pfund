from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

import pytest

from pfund.utils.ray_dict import RayCompatibleDict


@pytest.fixture(autouse=True)
def no_ray_shared_dicts(mocker: MockerFixture) -> None:
    """Creating an ActorProxy under a trade engine switches the zmq urls/ports dicts to Ray, which starts Ray."""
    mocker.patch.object(RayCompatibleDict, "enable_ray")
