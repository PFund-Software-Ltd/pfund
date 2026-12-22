# Retail Algo-Trading

::::{aside}
:::{glossary}
Algorithm
: A set of step-by-step rules written in code (such as when to enter, when to exit, and how much to trade) — in trading, more commonly called a **strategy**.

Latency
: The time delay between an event happening (e.g. a price change on an exchange) and your system receiving and reacting to it.

High-Frequency Trading (HFT)
: Institutional trading that competes on **nanosecond-to-microsecond** speed using co-located servers, custom hardware (FPGAs), direct exchange feeds, and low-level C++ systems.
:::
::::

Retail algo-trading usually refers to systematic trading done by individuals or small teams using standard hardware, the public internet, and open-source frameworks (e.g. [NautilusTrader](https://github.com/nautechsystems/nautilus_trader), [LEAN](https://github.com/QuantConnect/Lean), [Backtrader](https://github.com/mementum/backtrader)) or custom-built software to write trading {term}`algorithms <Algorithm>` — typically operating at **millisecond-to-second** {term}`latency <Latency>`, where network and data feed latency are the biggest bottlenecks.

---

## Realistic Expectations
Any open-source trading software calling itself "{term}`HFT <High-Frequency Trading (HFT)>`" isn't actually HFT — that label is just hype. True HFT lives behind closed doors at institutions with co-located servers and custom hardware, not on GitHub. However, even without access to HFT speed, you can still make good trades — even by trading manually. Retail traders are simply playing a different game than institutional HFT firms.

Think of it like cars: institutional HFT firms build **Formula 1 cars** to race for nanoseconds on a track, whereas **`pfund` aims to give everyone an everyday sedan for free** — a daily vehicle that takes you where you want to go and executes your trading rules **safely and reliably**.

::::{grid} 1 1 2 2
:gutter: 3

:::{figure} ../../static/average_car.jpg
:alt: Everyday sedan driving on a curving road
**`pfund`** — an everyday sedan for retail algo-trading
:::

:::{figure} ../../static/f1_car.jpg
:alt: Open-wheel race car cornering on a race track
**Institutional HFT** — a Formula 1 car
:::

::::

> Rust-powered frameworks like [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) sit in between as a **sports car** — faster under the hood, yet still far from an F1 car.
