## [0.0.28](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.27...v0.0.28) - 2026-12-25

### 🚀 Features

- *(hub)* Show a sample backtest when backtest_analysis is opened without parameters
- *(hub)* Add a molab badge, full metrics table and light theme to backtest_analysis
- *(hub)* Support event-driven backtests in backtest_analysis
- *(hub)* Support several products in backtest_analysis
- *(hub)* Explain tilt and timing and mark the extremes in backtest_analysis
- *(hub)* Add export_html() and host, port and headless to analyze()
- *(hub)* Add dataset splits and template settings to backtest_analysis

### 🐛 Bug Fixes

- *(hub)* Show the charts in a second column in molab's preview
- *(hub)* Widen the notebook columns with the window in the app and the exported page
- *(hub)* Stop the legend from covering the drawdown title in backtest_analysis
- *(backtest)* Keep an unnamed simulated account's name across re-runs
- *(backtest)* Correct the numba install hint ([#9](https://github.com/PFund-Software-Ltd/pfund/pull/9))

### 📚 Documentation

- Add WASM marimo notebook for the project website
- Show the architecture diagram on the website's landing page
- Shorten README.py's code lines so they don't wrap in the website's notebook
- Use the README headline as the website's title, descriptions and thumbnail tagline
- Say live trading will only support Hyperliquid in the near term
- Update svg
- Update README
- Add concept pages, quickstart, and command and config references
- Smooth the backtest loop animation in the architecture diagram
- Add a backtest analysis section to the README
- Add a backtest analysis section to the quickstart
- Make the link to the sample backtest analysis more obvious
- Remove the placeholder index pages
- *(stores)* Finalize the design of the saved trading df

### 🚜 Refactor

- *(backtest)* Break the import cycle between the backtest mixins ([#12](https://github.com/PFund-Software-Ltd/pfund/pull/12))

### 🧪 Testing

- *(readme)* Run the vectorized backtesting quick start ([#13](https://github.com/PFund-Software-Ltd/pfund/pull/13))

### ⚙️ Miscellaneous Tasks

- Export the official notebooks to web pages on deploy
- Take a screenshot of each exported notebook page

### 💼 Other

- *(deps)* Bump apscheduler to 3.11.4 and refresh lockfiles
- Refresh molab session files of the official notebooks on commit
- Declare direct dependencies and check them with deptry in CI ([#10](https://github.com/PFund-Software-Ltd/pfund/pull/10))

## [0.0.27](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.26...v0.0.27) - 2026-12-19

### 🐛 Bug Fixes

- *(docs)* Use absolute URLs for README architecture diagram
- *(docs)* Use absolute URL for parity test link in README

### 📚 Documentation

- Update README
- Update README
- Update README
- Update README
- Add Interactive Brokers to the live trading roadmap

### ⚡ Performance

- *(backtest)* [MAJOR] vectorized product backtest up to 10x faster, on par with vectorbt

### ⚙️ Miscellaneous Tasks

- *(deploy)* Install all extras so pdoc can import optional components

### 💼 Other

- *(docs)* Rework README with architecture diagram
- *(docs)* Rework README core features and architecture diagram
- Skip numba on emscripten
- Bump uv_build to 0.14 and sync uv.lock with the numba marker

## [0.0.26](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.25...v0.0.26) - 2026-12-17

### 🚀 Features

- Add finer/coarser aliases to Resolution and Timeframe
- *(website)* Add PFund.ai link to the navbar
- *(data)* Carry source/origin on data, use pfund-blocks' DataCategory
- *(data)* Default DataConfig.io to DuckLake under pfeed's data_path
- *(data)* Show date range, source and storage path when auto-downloading
- *(data)* Default DataConfig.data_source to the product's trading venue in add_data()
- *(components)* Raise a clear TypeError for unknown add_data() kwargs instead of pydantic's extra_forbidden
- *(cli)* Add 'pfund settings reset' to back up and remove an engine's settings.toml
- *(components)* Add @overload typing to add_strategy/add_model/add_feature
- *(backtest)* Add engine.use_split() to set every component's X to one split
- *(engine)* Add engine.build() and move runtime setup/teardown into TradeEngine
- *(backtest)* Record what a model was trained on, split only through the engine
- *(models)* Warn on in-sample predictions, save models only under the backtest engine
- *(artifacts)* Fingerprint component definitions and dataset selections
- *(artifacts)* Store trading df, model and checkpoints per data selection
- *(models)* Load checkpoints with weights_only=True by default
- *(models)* Load models and checkpoints from an explicit artifact_path
- *(cli)* Add pfund model list and pfund model show
- *(models)* Reproducible trained_on stamps with split recipes and incremental history
- *(models)* Checkpoints restore the model's weights, one untrained check for save and checkpoints
- *(models)* Warn when a loaded model is used on rows it was trained on
- *(engines)* Summarize the run in the mtflow run's metadata, versions in metadata.json
- *(engines)* Add component params to the mtflow run's summary
- *(backtest)* Log component artifacts to the mtflow run
- *(models)* Load() finds the trained model for the split in use
- *(models)* Load(split=...) loads the model saved under a split
- *(artifacts)* Readable data dir names, e.g. data=260701-260705_721_train_594b9e
- *(models)* Add_model(load=...) to control auto-loading saved weights
- *(backtest)* [**breaking**] Add exit signal codes (0, +0.1, -0.1) to vectorized backtesting
- *(models)* Add model.reset() to train from scratch with a fresh trained_on
- *(models)* Make reset() backtestee-only and allow incremental training only across mtflow runs
- *(components)* Per-class default df_form, TA-Lib indicators default to long
- *(backtest)* Strategy update_df stores the backtested df as is
- *(components)* Declare update_df() on base components for type checkers
- *(hub)* Pf.analyze opens analytics notebooks with per-template parameters
- *(hub)* Pf.analyze(show=False) computes templates' metrics without opening them
- *(hub)* Build backtest_analysis params from the strategy and load its backtest df
- *(hub)* Compute product PnL and daily returns in a reporting currency
- *(hub)* Add slippage and trading fee (bps) to backtest_analysis PnL
- *(hub)* Build a jq Portfolio from PFund fill-based PnL in backtest_analysis

### 🐛 Bug Fixes

- Separate storage config into database/datalake_storage_config
- Remove unnecessary FilePath usage
- Keep the clicked FAQ question highlighted in the sidebar
- *(website)* Use absolute paths so post links don't 404 on client-side navigation
- *(website)* Give logo and icons fallback sizes so they can't flash large before CSS loads
- *(website)* Format post dates in UTC so they don't show a day early west of UTC
- *(components)* Correct event alignment in bar_dataframe and add tests
- *(backtest)* Harden product/portfolio kernels and mixins, add unit tests
- *(backtest)* Clear the registry when backtest() runs
- *(stores)* One add_data per product, apply bar shift, fix simulated venue class
- *(stores)* Don't let a partial cache shadow the original storage
- *(typing)* Import component base classes at runtime
- *(backtest)* Set up the lakehouse in BacktestMixin._materialize()
- *(engines)* Always end the engine in run(), and merge the backtest engine tests
- *(backtest)* Make volume optional in product backtesting
- *(backtest)* Derive the remark column from the product backtest outputs
- *(backtest)* Load a child model before computing its signals on the fly
- *(stores)* Restore a loaded trading df's signal_cols from its own stamp
- *(components)* Hash a component's source by its AST, ignoring comments, formatting and docstrings
- *(components)* Store the source artifact as source.py
- *(backtest)* Expose BacktestDataFrame for annotations
- *(backtest)* Make model loading explicit and track dataset splits
- *(components)* Stale trading df raises on load, save_df requires signals
- *(models)* Save tied-weight models, keep integer inputs' dtype
- *(models)* SKLearnModel.predict() drops the bar key columns
- *(models)* JAXModel checkpoints load through load_checkpoint()
- *(components)* Rename get_params() to get_component_params()
- *(stores)* Auto-download missing dates when storage is partial
- *(models)* Load() needs a dataset split, clearer empty split warning
- *(backtest)* Update_df accepts Signals, reword the on-the-fly trading df warning
- *(models)* Assigning model.model clears what load() recorded
- *(backtest)* Clarify apply_split() error when data is already split
- *(backtest)* Check self.trained_on in _warn_if_in_sample and omit holdout fold 0
- *(_pfeed_source)* Clean up artifact path normalization, feed logging, and run identity accounts
- Sanitize component’s ducklake table name
- *(website)* Make the landing page and nav usable on phones
- *(backtest)* Stop clearing default_run, validate artifacts by their own stamps
- *(models)* Raise before predict() runs on a model that was never loaded
- *(backtest)* Treat a trading df predicted by another model as stale
- *(backtest)* Raise before a child model's saved trading df is reused without a loaded model
- *(backtest)* Make a parent's trading df stale when its child model is retrained
- *(models)* Block retraining onto another split and refuse a stale model on implicit load
- *(models)* Check trained_on when load_checkpoint() resolves a split's checkpoint
- *(models)* Make a parent model's saved weights stale when a child model is retrained
- *(components)* Share components across parents, per-product TA-Lib, per-product tail and model load checks
- *(backtest)* Require a dataset split for every component df after build
- *(backtest)* Validate backtest() dates, shared re-adds, dummy cleanup and DAG traversal
- *(backtest)* Stamp data artifacts with their data selection, keep spine rows in exact alignment
- *(hub)* Let Ctrl+C stop pf.analyze() after engine.run()
- *(backtest)* Reject an input 'remark' column before the backtest
- *(types)* Make ty pass repo-wide

### 📚 Documentation

- Doc sketch
- Expand the README table of contents by default
- New logo, fix the API Reference nav link and add an FAQs nav link
- Update the README title
- Shorten the README title so it breaks cleanly into two lines
- Refresh the project description and keywords
- *(backtest)* Hint pf.BacktestDataFrame in the missing backtest() error
- Update README title
- Add car images to static assets
- Link X badge to the follow prompt

### 🚜 Refactor

- Rename _backtest/ to backtest/
- Cleanups
- Strip imports of removed pfeed storage/io enums and configs
- Use str for data sources instead of pfeed's DataSource enum
- Create feeds via pfeed's registry.get_feed
- Create feeds via pe.get_feed instead of pfeed's registry
- Move entities to pfund-blocks
- *(engines)* Replace deltalake storage config with a TableIO datalake
- *(engines)* Remove the component registry
- *(actor_proxy)* Use PEP 695 generics, keep getattr on ray handles
- *(backtest)* Restructure cv package and move dataset_splits into it
- Drop official JAX model support and tidy top-level exports
- *(engines)* Drop SandboxEngine, add simulated venue and accounts
- *(data)* Move auto-resampling into DataConfig, make venues BaseVenue-based
- *(components)* Split ComponentMixin into _mixins/
- *(simulated)* Guard sandbox-only venue methods with a decorator
- *(stores)* Store DataConfig per data and migrate materialize to pfeed's io API
- *(pfeed_source)* Make the component feed eager, split base feed/handler/model
- Disable usage of requests in pfund feeds
- *(backtest)* Adopt components in place instead of rebuilding them
- *(backtest)* Replace backtest factories with static mixins and a cached _adopt
- *(stores)* Move the datalake IO from the engine context to the trading store
- *(stores)* Build the lakehouse's datalake and blob IO under one root
- *(engines)* Simplify backtest add flow and drop TradeEngineContext
- *(backtest)* Move backtest mixins into _mixins and extract BacktestDataFrameMixin
- *(components)* Drop the component type suffix from names, add add-flow tests
- *(backtest)* Drop the backtest class cache in _adopt
- *(engines)* Create venues with env and config
- *(components)* Use polars for component dataframes and hooks
- *(stores)* Use polars instead of narwhals in stores
- *(stores)* Store component artifacts under runs/{ENV}/{project}/{run}/{components}/{component_id}/
- *(stores)* Set up the lakehouse in component _materialize() instead of lazily in TradingStore.materialize()
- *(backtest)* Clean up BacktestEngine.run() and _backtest()
- *(backtest)* Use polars in BacktestMixin and persist once in BacktestEngine
- *(backtest)* Persist in run() and drop the redundant non-strategy chunking guard
- *(components)* Pass component_type into post-init and keep backtest trading df untrimmed
- *(components)* Per-instance config/params, load_config/load_params, and logger set at hydration
- *(components)* Stable component_id and stricter name/input checks
- *(backtest)* Split vectorized pre-run validation from session setup
- *(backtest)* Move vectorized pre/postprocess into strategy mixin
- *(dataframe)* Share long-to-wide bar conversion
- *(backtest)* Centralize trading df setting and tidy materialization
- *(dataframe)* Move signal merging into component DataFrameMixin
- *(backtest)* Make engine.run() data-only and backtest via strategy.backtest(X)
- *(backtest)* Make DatasetSplits the engine's single split layer
- *(backtest)* Pass strategy X straight to backtest() and add engine._backtestee
- *(backtest)* Remove unused num_chunks from engine context
- *(backtest)* Pass num_chunks/num_cpus to BacktestEngine.add_strategy()
- *(components)* Save_df() always saves the trading df
- *(cv)* Rename CrossValidation to WalkForward, test_size to val_size
- *(components)* Split component identity from artifact validation
- *(components)* Drop component_id, name the component dir after the component
- *(models)* Keep pfund metadata out of the model bytes
- *(components)* Move artifact stamps into ArtifactMixin, hash the setup with stable_dumps
- *(backtest)* Normalize signals and update trading frames
- *(artifacts)* Shorten data hash to 16 hex chars
- *(artifacts)* Give each artifact its own metadata class
- *(cv)* One form per split and one place per test ratio
- *(backtest)* Apply_split moves to the component, a failed use_split changes nothing
- *(backtest)* X raises its own message when no split is in use
- *(components)* The component's fields live with its state, ArtifactMixin only hashes
- *(engines)* Run() is the only entry point, artifacts go under the mtflow run
- *(components)* Drop the list() conversion of multi-dimensional signals
- *(data)* Remove bar shift support (DataConfig.shift)
- *(data)* Let pfeed do all resampling, stop storing ticks/quotes
- *(features)* Rename TALibIndicator to Indicator and harden it
- *(cv)* Drop the 'dev' alias for 'val' in dataset_splits
- *(backtest)* Type update_df, save_df needs a dataset split
- *(runs)* A backtest run is one identity, splits and modes are dirs inside it
- *(artifacts)* Unify _get_artifact_dirs and clean up model auto-load
- *(artifacts)* Move backtest mode to table key and clean up artifact helpers
- *(artifacts)* Replace _get_artifact_dirs with _get_artifact_relative_path
- *(store)* Use single datalake per component and scope split in table key
- *(backtest)* Return Path from _get_split_relative_path
- *(mtflow)* Move mtflow_run to BaseEngineContext and artifact logging to ArtifactMixin
- *(backtest)* Freeze and validate TrainedOn, compare SplitRecipe by value
- *(backtest)* Move TrainedOn to cv and clean up model_mixin
- *(components)* Split static artifact stamp from the trading df stamp
- *(models)* Extract shared split, slot-check and save helpers in BacktestModelMixin
- *(hub)* Pf.analyze takes pf.Template objects carrying their own params
- *(hub)* Read the backtest df with plain duckdb; analyze() takes a single template

### 🎨 Styling

- *(website)* Add contrast to post cards and pluralize listing titles
- Ruff format component_mixin and strategy_base
- Move Callable from typing to collections
- Fix ruff errors repo-wide and re-enable the ty hook

### 🧪 Testing

- Give Ray more time to start its local cluster
- *(backtest)* Add direct tests for the product mixin helpers
- *(registry)* Give fake venues metadata.name, matching get_venue()
- *(stores)* Drop removed to_native arg from get_df calls
- *(backtest)* Update engine tests for data-only run() and strategy.backtest(X)
- *(engines)* Match the current no-active-split error message
- *(features)* Add unit tests for BaseFeature.to_signals and Indicator
- *(models)* Integration tests of the model train/save/load flow
- *(parity)* Add strategy backtest vs vectorbt parity test scaffold
- *(parity)* Add vectorbt parity cases for signals, sizing, stops and multi-product
- *(backtest)* Cover strategy reuse of saved artifacts across retrains, ranges and splits
- *(models)* Cover continued training's trained_on history under holdout and cross-validation
- *(backtest)* Cover refusing an auto-loaded model of another data range in test_artifact_reuse
- *(backtest)* Check as-of alignment on every row and chunked backtests through Ray
- Drop mtflow run tests and add an import-time budget test
- *(parity)* Backtest the vectorbt parity cases on one day of fake data
- Skip the ray tests on python 3.15

### ⚙️ Miscellaneous Tasks

- Run worktree setup as a prek post-checkout hook
- Move ruff and ty config into afterpython/
- Remove commitizen config and docs_OLD
- Re-init afterpython and link .venv to pixi's default environment
- Reload website pages during ap dev when static/*.json data changes
- Redesign the website FAQ page with an "On this page" sidebar
- Improve the website's SEO
- Run the pixi test matrix on windows-latest too
- Shrink the website's logo
- Skip ruff and ty for everything in afterpython/
- Add a script to generate website thumbnails and bump afterpython to 0.5.1
- Remove pyright
- *(components)* Stub out _reload_markets for now
- *(stores)* Add watermark TODO before persist_to_datalake
- *(backtest)* Reword the model save error and the run log

### 💼 Other

- *(deps)* Bump actions/setup-python in the github-actions group
- Update pixi.lock
- Add afterpython to the dev dependency group for the website deploy
- Bump afterpython to 0.4.8 in the dev dependency group
- Bump pfeed and afterpython, add a Windows ARM VM environment
- Bump afterpython to 0.5.2
- Bump afterpython to 0.5.3
- Bump pfeed and pfund-bybit
- *(deps)* Bump dependency versions
- *(deps)* Bump pixi, setup-uv, afterpython and vectorbt
- *(deps)* Bump ta-lib and uv_build
- *(deps)* Add local editable pfund-plot to the dev env, bump uv_build
- *(pixi)* Comment out the dev feature's sibling path deps
- Rebrand description and keywords for polars, drop pfund-plot comments

## [0.0.25](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.24...v0.0.25) - 2026-07-23

### 🚀 Features

- Add cross validation

### 🐛 Bug Fixes

- Remove passing in component.model in BacktestModel() creation, it is already included in __pfund_args__

### 💼 Other

- Version 0.0.24 → 0.0.25

## [0.0.24](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.23...v0.0.24) - 2026-07-22

### 💼 Other

- Update pfeed's version to 0.0.19
- Version 0.0.23 → 0.0.24

## [0.0.23](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.22...v0.0.23) - 2026-07-22

### 🚀 Features

- Add deltalake cli, vacuum/optimize lakehouse and schedule the cleaning in databoy
- (WIP) formalize using bar df key cols as the spine for both trading df and data df, handle long+long case in _merge_signals_dfs
- Override forward in event-driven backtesting
- Finish merge_signals_dfs for diff df form combos (long/long, wide/wide, long/wide), update get_df(kind="full")

### 🐛 Bug Fixes

- Chunking is only supported for strategy backtesting (exclude model and feature)
- _assert_unique_child_signal_cols
- Talib transform()
- Find the right source artifact before wrapping the component in e.g. ray actor, BacktestModel, wrap_model etc
- Cache component_id to prevent it from mutating, find source artifact at model base level

### 📚 Documentation

- Add docstring to add_strategy/model/feature functions

### 🚜 Refactor

- Make self.signals internal, rename to self._latest_signals

### 💼 Other

- Version 0.0.22 → 0.0.23

## [0.0.22](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.21...v0.0.22) - 2026-07-15

### 💼 Other

- Bump pfeed to v0.0.17
- Version 0.0.21 → 0.0.22

## [0.0.21](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.20...v0.0.21) - 2026-07-15

### 💼 Other

- Bump pfeed to 0.0.17
- Version 0.0.20 → 0.0.21

## [0.0.20](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.19...v0.0.20) - 2026-07-15

### 🚀 Features

- Add docker compose for ib gateway
- (WIP) draft order manager
- Finish get_markets() logic in venue base
- Add async loop to unify all async/sync function calls in venue
- Draft trailing stop
- Add FIX to order status
- Finish balance update flow from rest/ws api
- Add BacktestEngineContext
- (WIP) sandbox engine and venue, clean up engines
- Finish all models predict(), load/save flow, including load/save_checkpoint
- Finish features (merge with indicators), models, databoy and trading store's core data flow and clean up component's meta classes
- Finish strategy base except event-driven functions (e.g. place_orders)
- Add unpivot_wide_to_long (reverse pivoted df back to its original form)
- Add unique component_id, "new" params to engine.run() to avoid clearing the run path
- Add warning prompt before clearing run path

### 🐛 Bug Fixes

- Update ibkr venue and api for connection
- Separate update loop from zmq loop and update databoy and strategy to receive updates
- Strategy should be ALWAYS in long df form

### 📚 Documentation

- Remove outdated CONTRIBUTING.md

### 🚜 Refactor

- (MAJOR) change broker-based to venue-based, clean up entity classes
- Clean up order status
- (WIP) clean up entities, rest api, adapter, add signers, venue config/metadata,
- Clean up ws api, add_account/product flow at venue level
- Separate account-level balance and balance per currency
- Rename run_name to run_id

### 💼 Other

- Update pixi.lock after version bump
- *(deps)* Bump the github-actions group across 1 directory with 2 updates
- Version 0.0.19 → 0.0.20

## [0.0.19](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.18...v0.0.19) - 2026-06-16

### 🚀 Features

- Add component registry to assert unique component names globally
- (wip) multi-period multi-product/portfolio backtesting

### 🐛 Bug Fixes

- Engine uses singleton metaclass to disallow multiple engine creation
- Input df length mismatch between create_signal and open_position
- Close positions when a product is not in the universe anymore
- Only set up backtest_df for strategy backtestees

### 📚 Documentation

- Update README
- Update README

### 🚜 Refactor

- Remove vectorized backtesting, only two backtest modes left: FAST (numba) and EXACT (event-driven)
- Clean up create_signal and create_weight
- Clean up backtest() in product and portfolio backtesting
- Clean up integration with mtflow
- Reformat pivoted cols from field_{resolution,product} to resolution:product:field

### 🧪 Testing

- Remove temporary tests

### ⚙️ Miscellaneous Tasks

- Skip tests for now
- Skip linting for now

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.18 → 0.0.19

## [0.0.18](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.17...v0.0.18) - 2026-06-04

### 📚 Documentation

- Add Discord badge

### 🚜 Refactor

- Draft trading venue protocol
- Add default stale bar timeout

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.17 → 0.0.18

## [0.0.17](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.16...v0.0.17) - 2026-05-27

### 🚜 Refactor

- Clean up defi draft

### 💼 Other

- Update pixi.lock after version bump
- Update pfeed's version
- Version 0.0.16 → 0.0.17

## [0.0.16](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.15...v0.0.16) - 2026-05-25

### 📚 Documentation

- Update project website

### 💼 Other

- Update pixi.lock after version bump
- Update pfund-kit version
- Version 0.0.15 → 0.0.16

## [0.0.15](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.14...v0.0.15) - 2026-05-25

### 🐛 Bug Fixes

- Add back pfeed as dependency (workaround of interdependency is done)

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.14 → 0.0.15

## [0.0.14](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.13...v0.0.14) - 2026-05-24

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.13 → 0.0.14

## [0.0.13](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.12...v0.0.13) - 2026-05-20

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.12 → 0.0.13

## [0.0.12](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.11...v0.0.12) - 2026-05-18

### 🐛 Bug Fixes

- Standardize data update function to be on_update

### 💼 Other

- Update pixi.lock after version bump
- Update pixi.lock after version bump
- Version 0.0.11 → 0.0.12

## [0.0.11](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.10...v0.0.11) - 2026-05-18

### 🚀 Features

- Raise error if unexpected kwargs are passed into product specs

### 🐛 Bug Fixes

- Remove pfeed typing

### 🎨 Styling

- Clean up __init__

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.10 → 0.0.11

## [0.0.10](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.9...v0.0.10) - 2026-05-17

### 💼 Other

- Update pixi.lock after version bump
- Update pfund-kit version
- Version 0.0.9 → 0.0.10

## [0.0.9](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.8...v0.0.9) - 2026-05-17

### 💼 Other

- Update pixi.lock after version bump
- Update pixi.lock after version bump
- Update pfund-kit
- Version 0.0.8 → 0.0.9

## [0.0.8](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.7...v0.0.8) - 2026-05-14

### 🐛 Bug Fixes

- Apply shift to bar start_ts

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.7 → 0.0.8

## [0.0.7](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.6...v0.0.7) - 2026-05-14

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.6 → 0.0.7

## [0.0.6](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.5...v0.0.6) - 2026-05-13

### 💼 Other

- Update pixi.lock after version bump
- Remove dep overrides in pixi
- Move numba to core deps
- Version 0.0.5 → 0.0.6

## [0.0.5](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.4...v0.0.5) - 2026-05-13

### ⚙️ Miscellaneous Tasks

- Disable ruff check for now
- Disable ruff format for now

### 💼 Other

- Update pixi.lock after version bump
- Update pixi lock
- Version 0.0.4 → 0.0.5

## [0.0.4](https://github.com/PFund-Software-Ltd/pfund/compare/v0.0.3...v0.0.4) - 2026-05-13

### ⚙️ Miscellaneous Tasks

- Update github workflow versions

### 💼 Other

- Update pixi.lock after version bump
- Version 0.0.3 → 0.0.4

## [0.0.3] - 2026-05-13

### 🚀 Features

- Add cli commands "pfund config" and "pfund docker-compose"
- Run jupyter notebooks for analytics
- Auto-commit strategy as part of backtest history
- Analyzer load backtest history json file
- Add tqdm progress bar for event-driven backtesting
- Break df into chunks, handle df larger than memory
- Use ray to run event-driven backtesting in parallel
- Merge signal_dfs with the core df
- Assert signals from vectorized and event-driven backtesting are the same
- Add universe class for different types of universes
- Add portfolio class
- Vectorized backtesting framework
- Detect if the env is ipython
- Add terminal UI
- Rotate resolution and timeframe to higher or lower
- Add get_higher_resolutions() and get_lower_resolutions()

### 🐛 Bug Fixes

- Typo
- ConfigHandler data_path bug due to an extra ,
- Override current env variables in load_dotenv()
- Backtest data_source upper bug
- File_path in adapter should be lowercase
- Config command
- Paths
- Config_path in IB
- Click cli latency
- Test imports
- Metaclass bug due to __init__ in _BacktestStrategy/_BacktestModel
- Auto add_account and default initial balances in backtesting
- _adjust_min_data_points
- Import dependencies, e.g. torch, polars
- Diff new_pred in _next() with/out using signal_df
- Add consumer datas
- Create_signal and open_position in vectorized backtesting
- Close_position in vectorized backtesting
- Done() in vectorized backtesting
- Correct position after stop loss/take profit
- Bug when both first_only and long_only/short_only are enabled
- Bug in orders and trades in close_position()
- Remove config file before refetching
- Resolution orderbook_level
- Timeframe creation
- Orderbook level in resolution
- Singleton
- Default_factory bug in config dataclass
- Fetch_market_configs
- Remove logging configurator to avoid ray serialization error, multiple consumers
- Remove redundant subscribed_data
- Zmq ports in use in databoy
- Separate data objects from component's metadata for registration
- Bugs in product
- Get higher/lower resolutions correctly, fix bugs in higher/lower()
- Prevent negative period in resolution
- Auto_resample in data_config
- Data bar (e.g. pass in start_ts, end_ts, add is_snapshot, fix volume aggregation)
- Compute start_ts/end_ts from another in bar data
- Add resamplee and shift resolutions to data resolutions in data config

### 📚 Documentation

- Init jupyter book
- Update
- Update
- Update
- Finish overview and update README.md
- Update installation
- Update
- Update
- Update
- Fix jupyter notebooks
- Update
- Update
- Theme update
- Update
- Fix dark theme
- Fix typo
- Fix typo
- Update
- Update README
- Fix typo
- Update README
- Update README
- Update README

### ⚡ Performance

- Reduce the number of groupby to only 2 in _close_position() for vectorized backtesting

### 🚜 Refactor

- Move aliases
- Data_tool in engine, strategy and model
- Remove hacky product column in data tool
- Clean up backtesting flow
- Remove path and is_load in model classes
- Model min_data and max_data become per product per resolution
- Move signal_df to backtest only
- Move duplicate code from strategy/model_backtest to backtest mixin
- Change public variables and functions to private
- Separate models and indicators from init for better intellisense
- Move duplicate functions in strategy/model_base to trade_mixin
- Remove exchanges and products in strategy
- Remove brokers, use first account by default
- Universe class
- Improve import time
- Clean up add_data flow
- Remove time_window in close_position()
- Remove trailing_stop in close_position
- Merge done() into close_position() in vectorized backtesting
- Separate backtest history from backtest engine
- Change common consts to enums
- Rewrite Product classes with new concepts such as product basis and product specifications, better handle product name mapping in adapter
- Change _derive_product_category() param to product_type
- Update backtest data handling to be compatible with pfeed
- Add_data flow
- Major refactoring to integrate with mtflow, moving tradingOps logic including zeromq, ray etc. to mtflow
- Add ProductFactory, use asset types (e.g. stock, future) as mixins
- Order class using pydantic and oder factory
- Typing.py -> _typing.py, RestApi → RESTfulAPI, WebsocketApi → WebSocketAPI
- Move utils.py to utils/__init__.py, rename _typing.py to typing.py, _logging to logging
- Merge resolution unit with timeframe unit
- Product takes in data source instead of trading venue
- Remove data config resolve logic in mixin, clean up data objects to_dict() signature

### 🧪 Testing

- Test imports
- Imports
- Add basic tests
- Add models and indicators
- Add yfinance data fixture

### ⚙️ Miscellaneous Tasks

- Bump to 0.0.1
- Bump to 0.0.2.dev1
- Fix dependency versions for WASM and bump to 0.0.2.dev2
- Bump to 0.0.2
- Migrate from poetry to uv + pixi

### 💼 Other

- Use pfeed 0.0.1.dev3
- README.md
- Use trading_venue as default data_source
- ConfigHandler.load_config()
- Add config_file_path to the output of "pfund config --list"
- Init afterpython
- Update pixi.lock after version bump
- Version 0.0.2 → 0.0.3
