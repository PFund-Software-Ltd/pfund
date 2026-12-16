"""Builds the parameters of analytics templates from a component in memory, see pf.Template(name, component)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pfund.backtest._mixins.backtest_mixin import BacktestMixin
    from pfund.components.strategies.strategy_base import BaseStrategy

import posixpath

from pfund_blocks.enums.env import Environment


def get_backtest_params(strategy: BaseStrategy) -> dict[str, str]:
    """The parameters locating a strategy's saved backtest df, for templates analyzing it.

    Call it after strategy.save_df(), inside the same engine.use_split(), since the split in use
    is part of where the backtest df is stored:

        with engine.use_split("test"):
            strategy.update_df(strategy.backtest(strategy.X))
            strategy.save_df()
            params = pf.hub.get_backtest_params(strategy)

    pf.Template("pfund_official/backtest_analysis", strategy) calls it for you.
    Any template declaring the same parameters can take its result.

    Args:
        strategy: a backtesting strategy.

    Returns:
        Every parameter, all required by the templates taking them:
        - strategy: the strategy's name.
        - engine: the engine's name.
        - project, run: the run the backtest df is stored in, e.g. "default_project", "default_run".
        - split: the dataset split in use as "<recipe>_<split_resolution>/<part>[/fold=<n>]",
          e.g. "721_1d/test", "WalkForward_1d/val/fold=3".
        - mode: the backtest mode, "vectorized" or "event_driven".
        - datalake_path: the lakehouse root the engine's dir is in, i.e. pfund's data_path,
          or the base_path of the engine settings' datalake if one was given.

    Raises:
        TypeError: If `strategy` is not a strategy.
        ValueError: If the strategy is not backtesting.
        RuntimeError: If no dataset split is in use, see engine.use_split().
    """
    from pfund._pfeed_source.base.data_model import PFundBaseDataModel

    if not strategy.is_strategy():
        raise TypeError(
            f"get_backtest_params() takes a strategy, got {strategy.component_type} '{strategy.name}'"
        )
    if strategy.env != Environment.BACKTEST:
        raise ValueError(
            f"'{strategy.name}' is not backtesting (env={strategy.env}), there is no backtest df to analyze"
        )
    backtest_strategy = cast("BacktestMixin", strategy)
    context = backtest_strategy.context
    # raises outside engine.use_split(), like save_df()
    _ = backtest_strategy.active_split
    split_dir, *split_rest = backtest_strategy._get_split_relative_path().parts
    split = posixpath.join(split_dir.removeprefix("split="), *split_rest)

    mtflow_run = context.mtflow_run
    project, run = (
        (mtflow_run.project, mtflow_run.name)
        if mtflow_run is not None
        else (
            PFundBaseDataModel.DEFAULT_PROJECT_NAME,
            PFundBaseDataModel.DEFAULT_RUN_NAME,
        )
    )
    # the lakehouse is always <root>/<engine name>, see BaseEngineContext._resolve_lakehouse_path();
    # either separator, since it's a local path (os.sep) or a joined URI ("/")
    lakehouse_path = context.lakehouse_path.rstrip("/\\")
    assert lakehouse_path.endswith(context.name), (
        f"lakehouse path {lakehouse_path} does not end with the engine name {context.name}"
    )
    datalake_path = lakehouse_path.removesuffix(context.name).rstrip("/\\")
    return {
        "strategy": strategy.name,
        "engine": context.name,
        "project": project.lower(),
        "run": run.lower(),
        "split": split,
        "mode": backtest_strategy.backtest_mode.lower(),
        "datalake_path": datalake_path,
    }
