<!-- TODO: add back once the alphafund repo is public -->
<!-- [alphafund]: https://github.com/PFund-Software-Ltd/alphafund -->
[pfeed]: https://github.com/PFund-Software-Ltd/pfeed
[pytrade]: https://pytrade.org
[Hyperliquid]: https://hyperliquid.xyz/
[Interactive Brokers]: https://www.interactivebrokers.com
[polars]: https://pola.rs/
[pytorch]: https://pytorch.org/
[sklearn]: https://scikit-learn.org/
[duckdb]: https://duckdb.org/
[numba]: https://numba.pydata.org/
[ray]: https://www.ray.io/
[vectorbt]: https://github.com/polakowo/vectorbt
[uv]: https://docs.astral.sh/uv/
[NautilusTrader]: https://github.com/nautechsystems/nautilus_trader
[Monte]: https://github.com/monad-xyz/monte

# Overview
```{image} ../static/pfund-architecture-dark.svg
:alt: pfund — The Algo-Trading Framework for Polars
:width: 100%
:class: hidden dark:block
```

```{image} ../static/pfund-architecture-light.svg
:alt: pfund — The Algo-Trading Framework for Polars
:width: 100%
:class: dark:hidden
```

## What is `pfund`
`pfund` (/piː fʌnd/) is a **dataframe-centric** algo-trading framework built around [polars] with **a DAG-based component architecture ― features, models, and strategies**. It covers the full trading lifecycle, from strategy prototyping and backtesting, through sandbox, paper, and live trading, to monitoring, tracking, and tracing.

---

## Why use `pfund`
- ⚡ **_FAST_ Vectorized Backtesting at [vectorbt] Speed** ― [numba]-accelerated
- **Dataframe-Centric Workflow** ― Work directly with [polars] DataFrames to build components
- **Deep Learning Native** ― First-class support for [pytorch] and [sklearn]
- **Escape the GIL** ― Turn any component into a parallel [ray] actor by adding a single `num_cpus` parameter
- **LEGO-Style Components** ― Mix and match features, models, and strategies freely
- **End-to-End Trading Lifecycle** ― Go from prototyping and backtesting to sandbox, paper, and live trading with the same components

---

## Limitations
- **Limited live trading venues (for now)** ― In the near term, official live trading support focuses only on [Hyperliquid] and [Interactive Brokers]. For research, backtesting, and simulated trading, you can use any of [pfeed's supported data sources](https://pfeed.pfund.ai/doc/supported).
- **Bar-driven primary resolution** ― Every component runs on a bar-based primary resolution such as `1s`, `1m`, `1h`, or `1d`. Extra resolutions can still subscribe to tick and quote data in `SANDBOX`, `PAPER`, and `LIVE` — e.g. to get faster entries and exits — while `BACKTEST` only replays bar data. See [Primary Resolution & Extra Resolutions](concepts/components.md#primary-resolution-extra-resolutions) and [Why Bar-Only in `pfund`?](concepts/backtesting.md#why-bar-only).\
  If you want to do **market making or microsecond-latency trading, `pfund` is the wrong tool**; consider [NautilusTrader] or [Monte] instead.
- **Simplified execution in strategy prototyping** ― This applies **ONLY to vectorized backtesting**; whenever you need realistic order, balance, and venue simulation, use [event-driven backtesting](concepts/backtesting.md#event-driven-backtesting). Vectorized mode trades execution realism for speed — at most one trade per bar, no resting orders etc. See [Strategy Prototyping Limitations](concepts/prototyping.md#prototyping-limitations) for the full breakdown.

---

## Related Projects
- alphafund - AI-Powered Personal Hedge Fund. Be Your Own Fund Manager
- [pfeed] — Data engine for algo-trading, helping traders in getting real-time and historical data, and storing them in a local data lake for quantitative research.
- [pytrade] - An Educational Hub for Trading with Python. Where Python Trading Begins

---

```{warning} Disclaimer
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

This algo-trading framework is intended for educational and research purposes only. It should not be used for real trading without understanding the risks involved. Trading in financial markets involves significant risk, and there is always the potential for loss. Your trading results may vary. No representation is being made that any account will or is likely to achieve profits or losses similar to those discussed on this platform.

The developers of this framework are not responsible for any financial losses incurred from using this software. Users should conduct their due diligence and consult with a professional financial advisor before engaging in real trading activities.
```
