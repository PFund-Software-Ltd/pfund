"""Runs the README's backtesting examples, so that an API change can't break them unnoticed.

The code is taken from README.md. Only the market data, which comes from pfeed's fake source,
and the model example's placeholder for a training loop are replaced.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from types import ModuleType

import functools
import importlib
import re
from pathlib import Path

import polars as pl
import pytest

import pfund as pf
from pfund.components._mixins.component_mixin import ComponentMixin

README = Path(__file__).parents[2] / "README.md"


def _get_example(heading: str) -> str:
    """Returns the first python code block under the README's heading."""
    readme = README.read_text(encoding="utf-8")
    _, found, section = readme.partition(f"\n### {heading}\n")
    assert found, f"README.md has no heading '### {heading}'"
    # stop at the next heading of level 2 or 3, its code belongs to another example
    section = re.split(r"^#{2,3} ", section, maxsplit=1, flags=re.MULTILINE)[0]
    match = re.search(r"^```python\n(.*?)^```$", section, re.MULTILINE | re.DOTALL)
    assert match, f"README.md has no python code under '### {heading}'"
    return match[1]


def _run_example(
    code: str, module_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ModuleType:
    """Runs the code as a real module, like a user's script: pfund reads the source code of components."""
    (tmp_path / f"{module_name}.py").write_text(code, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    return importlib.import_module(module_name)


@pytest.fixture
def use_fake_data(
    fake_data_config: pf.DataConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Makes add_data() without a config, as in the README, take its data from the fake source."""
    add_data = ComponentMixin.add_data

    @functools.wraps(add_data)
    def add_fake_data(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("config") is None:
            kwargs["config"] = fake_data_config
        return add_data(*args, **kwargs)

    monkeypatch.setattr(ComponentMixin, "add_data", add_fake_data)


@pytest.mark.usefixtures("use_fake_data")
def test_vectorized_backtesting_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = _get_example("Vectorized Backtesting (Strategy Prototyping)")
    example = _run_example(code, "readme_vectorized_backtesting", tmp_path, monkeypatch)

    df: pl.DataFrame = example.backtested_df
    # the strategy traded, so its signals, orders and exits were really used
    assert df["trade_size"].fill_nan(None).drop_nulls().len() > 0


@pytest.mark.usefixtures("use_fake_data")
def test_model_backtesting_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = _get_example("Model Backtesting")
    # the user's own training loop: one forward pass is enough, it creates the lazy layer's weights
    placeholder = "\n    ...\n"
    assert code.count(placeholder) == 1
    code = code.replace(placeholder, "\n    model.predict(model.X)\n")
    # defined in the README's quick start, which this example continues
    code = 'trading_venue, product = "BYBIT", "BTC_USDT_PERP"\n' + code

    example = _run_example(code, "readme_model_backtesting", tmp_path, monkeypatch)

    # one prediction per bar of the test split, and they were saved
    with example.engine.use_split("test"):
        assert 0 < len(example.pred) == len(example.model.X)
        saved_df: pl.DataFrame = example.model.load_df().collect()
    assert len(saved_df) == len(example.pred)
