from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from pfund.data_config import get_default_io


@pytest.mark.parametrize("run", [1, 2])
def test_default_io_is_isolated_per_test(tmp_path: Path, run: int) -> None:
    """The default io must not open the user's real market data, nor another test's (hence two runs)."""
    assert tmp_path in (tmp_path / get_default_io()._base_path).parents
