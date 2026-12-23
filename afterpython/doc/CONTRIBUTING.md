# CONTRIBUTING

## Share Your Notebook Template

`pfund` analyzes backtest results with notebook templates, which are [marimo](https://marimo.io) notebooks written in plain Python. If you've built one that others would find useful, you can share it with the community by opening a pull request.

```{tip}
Templates aren't limited to strategies or backtesting. You can share a notebook for any kind of analysis, such as training or evaluating a machine learning model. Just explain at the top of the notebook what it does and how to use it.
```

### 1. Create your template

Start from a copy of the official backtest template:

```python
import pfund as pf

pf.hub.copy_template("pfund_official/backtest_analysis", "my_template.py")
```

Or start from an empty one:

```python
pf.hub.create_template("my_template.py")
```

### 2. Try it on your own backtest

After running and saving a backtest, open your template with its results:

```python
params = pf.hub.get_backtest_params(strategy)
pf.analyze(pf.Template("my_template.py", params))
```

### 3. Open a pull request

Your notebook goes in the hub, in a folder named after your GitHub username:

```text
src/pfund/hub/notebooks/
├── pfund_official/
│   └── backtest_analysis.py
└── your-github-username/
    └── my_template.py
```

**In your browser (easiest):**

1. Open the [new file page](https://github.com/PFund-Software-Ltd/pfund/new/main/src/pfund/hub/notebooks) in the hub folder. If GitHub asks you to fork the repository, accept: a fork is your own copy of `pfund`, where your change is saved.
2. Name the file `your-github-username/my_template.py`. Typing the `/` creates the folder.
3. Paste in your notebook's code, then click **Commit changes** and follow the steps to open the pull request.

**With git:** [fork `pfund`](https://github.com/PFund-Software-Ltd/pfund/fork), add your notebook on a new branch, push it, and open a pull request.

Before you open the pull request, check that:

- every package your notebook uses is listed in the `dependencies` at the top of the file
- it has no API keys, personal data, or paths that only exist on your computer
- the pull request says what your template shows, ideally with a screenshot

Once it's merged and released, anyone can open it by name:

```python
pf.analyze(pf.Template("your-github-username/my_template", params))
```

---

## Other Ways to Contribute

Not building a plugin? You can still help by:
- Reporting bugs in [GitHub Issues](https://github.com/PFund-Software-Ltd/pfund/issues)
- Suggesting features and sharing feedback in [GitHub Discussions](https://github.com/PFund-Software-Ltd/pfund/discussions)
