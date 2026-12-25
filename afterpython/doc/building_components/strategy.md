# Strategy

- Example should have __init__ and tell users they don't need to call super()
- add_data can be moved inside add_datas(), see lifecycle
- mention strategy prototyping
- users must write two versions of the strategy logic, one in backtest() one in trade()
- df_form, refer to dataframes.md
- config, params

## Vectorized Backtesting
### Single-Product Vectorized Backtesting
### Multi-Product Vectorized Backtesting
### Multi-Period Multi-Product Vectorized Backtesting

(strategy-event-driven-backtesting)=
## Event-Driven Backtesting

## Using Dataset Splits
```python
for part in ("train", "val", "test"):
    with engine.use_split(part):
        strategy.update_df(strategy.backtest(strategy.X))
        strategy.save_df()
pf.Template("pfund_official/backtest_analysis", params=strategy)
```

## Engine Settings

## Analysis & Performance Metrics
- sharing on (github url)
- explain the concept of a Template (pf.Template)
- how to download templates?

Big shout out to `jquantstats`, unbelievably high quality project
