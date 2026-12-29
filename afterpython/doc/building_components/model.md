# Model Training

## Models

A `pfund` model is a wrapper around an **underlying model**, i.e. your own PyTorch or scikit-learn model. The wrapper gives it everything a component has, such as data, `X` and signals, while the underlying model stays yours to design and train.

### Use Your Model Directly

Most of the time you don't need to write a `pfund` class. Pass your PyTorch or scikit-learn model to `add_model()`, and `pfund` wraps it for you:

```python
from sklearn.linear_model import LinearRegression

model = strategy.add_model(LinearRegression(), resolution="1m")

model.model  # the underlying LinearRegression
model.coef_  # attributes and methods not found on the wrapper come from the underlying model
```

### Customize a Model

Write your own class when you want to change how predictions are made, e.g. to ignore the weak ones:

```python
import numpy as np


class YourModel(pf.SKLearnModel):
    def __init__(self, model, threshold: float = 0.5):
        self.threshold = threshold  # self.model is already set for you

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        pred = super().predict(X)
        return np.where(np.abs(pred) > self.threshold, pred, 0.0)


model = strategy.add_model(YourModel(LinearRegression(), threshold=0.2), resolution="1m")
```

- **`model` comes first**: the first argument of `__init__` must be named `model`, and it is the underlying model.
- **Choose the right base class**: use `pf.PyTorchModel` for PyTorch and `pf.SKLearnModel` for scikit-learn. They already know how to make predictions, and how to save and load the model. `pf.Model` is the base of both and leaves all of that to you.


### Train a Model

`pfund` doesn't train your model. It prepares the data as `model.X`, then you train the model with your own code and call `model.save()`. See "Model Backtesting" in the [Quickstart](../quickstart.md) for an example, and [Dataset Splits](../concepts/dataset.md) for training and testing on different parts of the data.

```{warning}
Only load a scikit-learn model (`.joblib`) from a source you trust. The file is a pickle, which can run any code on your computer when it's loaded. This applies to both `model.load(artifact_path=...)` and `add_model(..., load=...)`.
```

## Research
can just use pfund for the data `X`
