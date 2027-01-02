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

## Work on the Code

### 1. Set up the environment

Install [pixi](https://pixi.sh) and [uv](https://docs.astral.sh/uv/), then [fork `pfund`](https://github.com/PFund-Software-Ltd/pfund/fork), clone your fork, and run in its folder:

```bash
pixi install --locked
pixi run ap prek install
```

The first command creates the default environment (Python 3.13) with `pfund` in editable mode, its optional dependencies, and the test and development tools. The second one installs the git hooks. Their config is in `afterpython/`, not in the repository root, so use `ap prek` rather than `prek` or `pre-commit`.

### 2. Run the checks

CI runs these on every pull request:

| Check | Command |
| --- | --- |
| Lint and format | `pixi run ap prek run --all-files ruff-check ruff-format` |
| GitHub workflows | `pixi run ap prek run --all-files arbitre` |
| Types | `pixi run ap check` |
| Tests | `pixi run test` |
| Dependencies | `uv run --isolated --locked --all-extras --python 3.13 --with deptry==0.25.1 deptry src` |
| Build | `uv build --no-sources` |

Arguments after `pixi run test` go to pytest, e.g. `pixi run test tests/unit -n 4` runs the unit tests in 4 processes. The tests include the docstring examples (`>>>`) in `src/pfund/backtest/cv`; to add examples elsewhere, add the folder to `testpaths` in `pyproject.toml`. CI runs the tests on Linux and Windows with Python 3.13, 3.14 and 3.15. To use another version locally, name its environment:

```bash
pixi run -e py314 test
```

```{note}
Keep `--isolated` in the dependency check. pixi links `.venv` to its default environment, and without `--isolated`, uv would change that environment.
```

### 3. Commit

The hooks lint, format and type check your code on every commit. They also check that the commit message looks like `<type>(<scope>): <description>`, where the scope is optional:

```text
fix(cli): exit with an error when settings open fails
```

The types, such as `feat`, `fix`, `docs` and `test`, are listed under `[commit.types]` in `afterpython/afterpython.toml`.

---

## Other Ways to Contribute

Not building a plugin? You can still help by:
- Reporting bugs in [GitHub Issues](https://github.com/PFund-Software-Ltd/pfund/issues)
- Suggesting features and sharing feedback in [GitHub Discussions](https://github.com/PFund-Software-Ltd/pfund/discussions)
