[pfund-bybit]: https://github.com/PFund-Software-Ltd/pfund-bybit
[PyTorch]: https://pytorch.org/
[Ray]: https://www.ray.io/
[scikit-learn]: https://scikit-learn.org/
[TA-Lib]: https://ta-lib.org/
[uv]: https://docs.astral.sh/uv/

# Installation

[![Discord](https://img.shields.io/badge/Discord-%235865F2.svg?logo=discord&logoColor=white)](https://discord.gg/vqpS94tpdp)
[![X](https://img.shields.io/twitter/follow/pfund_ai?style=social)](https://x.com/pfund_ai)
[![Downloads](https://static.pepy.tech/badge/pfund/month)](https://pepy.tech/project/pfund)
[![PyPI](https://img.shields.io/pypi/v/pfund.svg)](https://pypi.org/project/pfund)
![PyPI - Support Python Versions](https://img.shields.io/pypi/pyversions/pfund)
[![afterpython](https://afterpython.org/shield.svg)](https://afterpython.org)

## Standard

Install `pfund` with a trading venue, e.g. Bybit, and [Ray] for parallel processing (recommended):
```bash
pip install "pfund[bybit,ray]"
```

:::{tip} Secure installation with uv (recommended)
Supply-chain attacks (such as the Trivy–LiteLLM incident) show how a compromised PyPI release can steal API keys and secrets. Because a trading framework handles sensitive credentials, we recommend installing with [uv] (`>= 0.9.17`) using a dependency cooldown (`--exclude-newer`) so the community has time to spot and yank malicious releases:

```bash
uv add "pfund" --exclude-newer "14 days"
```

Use `--exclude-newer-package` if you need to opt specific packages out of the cooldown.
:::


---

## Advanced

Pick only the extras you need:

| Extra | Adds |
| --- | --- |
| `bybit` | the [pfund-bybit] trading venue plugin (includes data support) |
| `ray` | parallel processing with [Ray] |
| `ta-lib` | technical indicators with [TA-Lib] |
| `sklearn` | machine learning support with [scikit-learn] and `joblib` |
| `torch` | deep learning support with [PyTorch] and `safetensors` |

Combine them in one command:
```bash
pip install "pfund[bybit,ray,ta-lib,sklearn,torch]"
```

---

:::{important} Windows users
Enable long paths before using `pfund` on Windows, or storing data will fail with `[WinError 206]`. See [pfeed's Windows long paths setup](https://pfeed.pfund.ai/doc/installation#windows-enable-long-paths).
:::
