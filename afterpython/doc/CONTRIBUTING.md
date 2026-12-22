# CONTRIBUTING

`pfund` is an ambitious project with a simple goal: **one unified framework to research, backtest, and trade across any trading venue**, as easily as possible.

No single team can integrate every broker and exchange, so `pfund` is built to grow through plugins: the most valuable way to contribute is to bring a new trading venue to `pfund`.

---

## Trading Venue Plugins

Trading venues are not built into `pfund`. Each one ships as its own package, a **plugin**, named `pfund-xxx` by convention. A plugin registers its trading venue with `pfund` when installed, so it works with `pfund` without any change to `pfund` itself.

Official plugins are maintained by the PFund team and installed as extras of `pfund`, which pin a version verified to work with it:

```bash
pip install "pfund[bybit]"
```

Anyone can build and publish a plugin for the trading venue they need. Once installed, `pfund` discovers it automatically:

```bash
pip install pfund-xxx
```

```python
import pfund as pf

engine = pf.TradeEngine(env="PAPER")
engine.add_venue("xxx")
```

---

## Building a Plugin

🚧 Coming later: `pfund` will provide a template for `pfund-xxx` packages, along with a step-by-step guide on building a plugin for your trading venue. **If you are a broker or exchange, this will be the way to make your venue available to `pfund` users.**

---

## Other Ways to Contribute

Not building a plugin? You can still help by:
- Reporting bugs in [GitHub Issues](https://github.com/PFund-Software-Ltd/pfund/issues)
- Suggesting features and sharing feedback in [GitHub Discussions](https://github.com/PFund-Software-Ltd/pfund/discussions)
