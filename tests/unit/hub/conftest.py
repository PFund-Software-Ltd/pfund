from __future__ import annotations

from typing import Any

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

import pytest


class FakeMarimo(ModuleType):
    """Stands in for marimo, which pfund doesn't depend on: only what pfund.hub uses."""

    def __init__(self) -> None:
        super().__init__("marimo")
        self.__spec__ = ModuleSpec("marimo", None)
        # what marimo read from the notebook's command line, None if marimo isn't running the notebook
        self.args: dict[str, Any] | None = None

    def cli_args(self) -> dict[str, Any]:
        if self.args is None:
            raise ContextNotInitializedError
        return self.args


class ContextNotInitializedError(Exception):
    pass


@pytest.fixture
def fake_marimo(monkeypatch: pytest.MonkeyPatch) -> FakeMarimo:
    marimo = FakeMarimo()
    context = ModuleType("marimo._runtime.context")
    vars(context)["ContextNotInitializedError"] = ContextNotInitializedError
    monkeypatch.setitem(sys.modules, "marimo", marimo)
    monkeypatch.setitem(sys.modules, "marimo._runtime", ModuleType("marimo._runtime"))
    monkeypatch.setitem(sys.modules, "marimo._runtime.context", context)
    return marimo


@pytest.fixture
def no_marimo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes marimo look not installed, whether or not it is."""
    import importlib.util

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "marimo" else find_spec(name, *args),
    )
