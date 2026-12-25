import os

import pfund_kit

import pfund
from pfund.utils.internal_paths import get_internal_paths


def test_returns_the_folders_of_pfund_and_pfund_kit() -> None:
    assert get_internal_paths() == (
        os.path.dirname(pfund.__file__),
        os.path.dirname(pfund_kit.__file__),
    )
