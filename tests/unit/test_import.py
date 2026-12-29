"""Guards `import pfund` against becoming slow.

The import runs in a fresh interpreter, because once pfund is in `sys.modules`
re-importing it costs nothing and would always pass.
"""

import subprocess
import sys

import pytest

# `import pfund` takes ~80ms warm as of 2026-12
# Windows starts Python much slower (file system, Defender scanning), so it gets more room
IMPORT_TIME_BUDGET = 0.8 if sys.platform == "win32" else 0.3  # seconds
NUM_RUNS = 5


@pytest.mark.smoke
def test_import_time_within_budget():
    code = "import time; t = time.perf_counter(); import pfund; print(time.perf_counter() - t)"
    # min() filters out noise, e.g. the first run compiling .pyc files or a busy machine
    import_time = min(
        float(
            subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True
            ).stdout
        )
        for _ in range(NUM_RUNS)
    )
    assert import_time < IMPORT_TIME_BUDGET, (
        f"`import pfund` took {import_time:.3f}s, budget is {IMPORT_TIME_BUDGET}s; "
        "run `python -X importtime -c 'import pfund'` to find the slow import"
    )


def test_storage_layer_does_not_import_component_classes():
    """Components import _pfeed_source to store their artifacts, the other way round would be an import cycle."""
    code = """
import sys
import pfund._pfeed_source.source, pfund._pfeed_source.component.data_model
prefixes = ("pfund.components", "pfund.backtest._mixins", "pfund.typing")
print(*[name for name in sys.modules if name.startswith(prefixes)])
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == []
