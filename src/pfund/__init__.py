from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    # need these imports to support IDE hints:
    from pfund_blocks.entities.venues.venue_base import VenueConfig
    from pfund_bybit import Bybit as Bybit

    # from pfund_hyperliquid import Hyperliquid
    # from pfund_binance import Binance
    # from pfund_okx import OKX
    import pfund.hub as hub
    from pfund.backtest._mixins.backtest_mixin import BacktestDataFrame
    from pfund.backtest.cv.cross_validation import WalkForward
    from pfund.components.features.feature_base import BaseFeature as Feature
    from pfund.components.features.feature_talib import Indicator
    from pfund.components.models.model_base import BaseModel as Model
    from pfund.components.models.pytorch_model import (
        PyTorchModel,
        PyTorchModel as PytorchModel,
    )
    from pfund.components.models.sklearn_model import (
        SKLearnModel,
        SKLearnModel as SklearnModel,
    )
    from pfund.components.strategies.strategy_base import BaseStrategy as Strategy
    from pfund.data_config import DataConfig
    from pfund.engines.backtest_engine import BacktestEngine
    from pfund.engines.settings.backtest_engine_settings import BacktestEngineSettings
    from pfund.engines.settings.trade_engine_settings import TradeEngineSettings
    from pfund.engines.trade_engine import TradeEngine
    from pfund.simulated.simulated_account import SimulatedAccount

from pfund.config import configure, configure_logging, get_config


def __getattr__(name: str):
    if name == "__version__":
        from importlib.metadata import version

        return version("pfund")
    elif name == "hub":
        import pfund.hub as hub

        return hub
    elif name == "VenueConfig":
        from pfund_blocks.entities.venues.venue_base import VenueConfig

        return VenueConfig
    elif name == "BacktestEngine":
        from pfund.engines.backtest_engine import BacktestEngine

        return BacktestEngine
    elif name == "WalkForward":
        from pfund.backtest.cv.cross_validation import WalkForward

        return WalkForward
    elif name == "DataConfig":
        from pfund.data_config import DataConfig

        return DataConfig
    elif name == "BacktestDataFrame":
        from pfund.backtest._mixins.backtest_mixin import BacktestDataFrame

        return BacktestDataFrame
    elif name == "SimulatedAccount":
        from pfund.simulated.simulated_account import SimulatedAccount

        return SimulatedAccount
    elif name == "TradeEngine":
        from pfund.engines.trade_engine import TradeEngine

        return TradeEngine
    elif name == "TradeEngineSettings":
        from pfund.engines.settings.trade_engine_settings import TradeEngineSettings

        return TradeEngineSettings
    elif name == "BacktestEngineSettings":
        from pfund.engines.settings.backtest_engine_settings import (
            BacktestEngineSettings,
        )

        return BacktestEngineSettings
    elif name == "Strategy":
        from pfund.components.strategies.strategy_base import BaseStrategy as Strategy

        return Strategy
    elif name == "Model":
        from pfund.components.models.model_base import BaseModel as Model

        return Model
    elif name == "Feature":
        from pfund.components.features.feature_base import BaseFeature as Feature

        return Feature
    elif name in ("PyTorchModel", "PytorchModel"):
        from pfund.components.models.pytorch_model import PyTorchModel

        return PyTorchModel
    elif name in ("SKLearnModel", "SklearnModel"):
        from pfund.components.models.sklearn_model import SKLearnModel

        return SKLearnModel
    elif name == "Indicator":
        from pfund.components.features.feature_talib import Indicator

        return Indicator
    # ***TRADING VENUES***
    elif name == "Bybit":
        return _import_official_venue("pfund_bybit", "Bybit")
    # elif name == "Hyperliquid":
    #     return _import_official_venue("pfund_hyperliquid", "Hyperliquid")
    # elif name == "Binance":
    #     return _import_official_venue("pfund_binance", "Binance")
    # elif name == "OKX":
    #     return _import_official_venue("pfund_okx", "OKX")
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def analyze(
    templates: list[str],
    parameters: dict[str, str | int | float | bool] | None = None,
    watch: bool = False,
    edit: bool = False,
) -> None:
    """Open analytics notebooks (marimo apps), passing `parameters` as the notebooks' CLI args.

    Each notebook reads them with `mo.cli_args()`. Every template is launched as its own
    `marimo run --sandbox` (or `marimo edit --sandbox`) server, i.e. in an isolated env built by uv from the notebook's
    PEP 723 header, so each notebook brings its own dependencies; this call does not wait for them.

    Args:
        templates: Notebooks to open, each either a path to the user's own notebook file
            (relative to the current working directory or absolute, checked first)
            or a bundled one as "<group>/<notebook>", e.g. "pfund_official/backtest_analysis".
            The ".py" suffix is optional for both.
        parameters: Passed to the notebooks as "--key=value" CLI args. A template that declares
            its parameters in its PEP 723 header (`[tool.pfund.parameters]`, see
            pf.hub.get_template_parameters()) gets only the ones it declares, checked for
            required keys and types; a template that declares none gets all of them.
            A key that no template declares raises. Read them in the notebook with
            pf.hub.load_params(__file__), which keeps str values such as "007" as str
            (`mo.cli_args()` alone would turn it into 7).
        watch: If True, reload the app whenever the notebook file is saved,
            e.g. while developing your own template in another editor.
        edit: If True, open the notebook in marimo's editor instead of as a read-only app.
            Edits are saved back to the notebook file, so for a bundled template this
            modifies the installed pfund package; use pf.hub.copy_template() to edit a copy instead.

    Raises:
        FileNotFoundError: If a template is neither a notebook file nor a bundled template.
        ValueError: If a parameter is declared by no template, or a required one is missing.
        TypeError: If a parameter's value does not match its declared type.
    """
    import importlib.util
    import subprocess
    import sys
    from importlib.resources import files
    from pathlib import Path

    if importlib.util.find_spec("marimo") is None:
        raise ImportError(
            "marimo is required to run the analytics notebooks but is not installed. "
            + "Install it with: pip install marimo"
        )

    from pfund.hub.parameter import (
        _encode_parameter,
        _select_parameters,
        get_template_parameters,
    )

    parameters = parameters or {}
    paths: list[Path] = []
    for template in templates:
        filename = template if template.endswith(".py") else f"{template}.py"
        if Path(filename).is_file():
            paths.append(Path(filename))
        else:
            bundled = files("pfund.hub.notebooks") / filename
            if not bundled.is_file():
                raise FileNotFoundError(
                    f"no notebook file or bundled template named {template!r}"
                )
            paths.append(Path(str(bundled)))

    # check every template before launching any, so a bad parameter opens nothing
    specs = [get_template_parameters(path) for path in paths]
    if all(spec is not None for spec in specs):
        declared = {name for spec in specs if spec is not None for name in spec}
        if unknown := parameters.keys() - declared:
            raise ValueError(
                f"parameters {sorted(unknown)} are not declared by any of the templates {templates}"
            )
    selected: list[Mapping[str, object]] = [
        parameters if spec is None else _select_parameters(path, spec, parameters)
        for path, spec in zip(paths, specs, strict=True)
    ]

    for path, params in zip(paths, selected, strict=True):
        notebook_args = [f"--{k}={_encode_parameter(v)}" for k, v in params.items()]
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "marimo",
                "edit" if edit else "run",
                "--sandbox=uv",
                *(["--watch"] if watch else []),
                str(path),
                "--",
                *notebook_args,
            ]
        )


def _import_official_venue(module: str, venue: str):
    """Imports an official trading venue class (e.g. pf.Bybit) from its plugin, e.g. module="pfund_bybit".

    The install hint points to pfund's extra (e.g. "pfund[bybit]"), which pins a verified plugin version.
    """
    from pfund_kit.plugins import import_official_plugin

    extra = module.removeprefix("pfund_")
    return import_official_plugin(
        module, venue, label=f"pf.{venue}", install=f'"pfund[{extra}]"'
    )


__all__ = (  # noqa: RUF022
    "__version__",
    "hub",
    "configure",
    "get_config",
    "configure_logging",
    "analyze",
    "DataConfig",
    "VenueConfig",
    "SimulatedAccount",
    "WalkForward",
    "BacktestDataFrame",
    # engines
    "BacktestEngine",
    "TradeEngine",
    "TradeEngineSettings",
    "BacktestEngineSettings",
    # components
    "Strategy",
    "Model",
    "Feature",
    "PyTorchModel",
    "PytorchModel",
    "SKLearnModel",
    "SklearnModel",
    "Indicator",
)


def __dir__():
    return sorted(__all__)
