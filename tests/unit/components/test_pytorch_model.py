"""Tests PyTorchModel: input coercion, predict(), and the weights/checkpoint encodings."""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn as nn

from pfund.components.models.pytorch_model import PyTorchModel


class TiedModel(nn.Module):
    """An embedding and an output head sharing one weight, like a language model's tied embeddings."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 4)
        self.head = nn.Linear(4, 10, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(x))


class TestToTensor:
    def test_float_array_takes_the_model_dtype(self):
        model = PyTorchModel(nn.Linear(2, 1).double())
        tensor = model.to_tensor(np.array([[1.0, 2.0]], dtype=np.float32))
        assert tensor.dtype == torch.float64

    def test_float_tensor_takes_the_model_dtype(self):
        model = PyTorchModel(nn.Linear(2, 1))
        tensor = model.to_tensor(torch.ones(1, 2, dtype=torch.float64))
        assert tensor.dtype == torch.float32

    @pytest.mark.parametrize(
        "X",
        [
            pytest.param(torch.tensor([1, 2]), id="tensor"),
            pytest.param(np.array([1, 2]), id="numpy"),
        ],
    )
    def test_integer_input_keeps_its_dtype(self, X: torch.Tensor | np.ndarray):
        # nn.Embedding needs integer indices, casting them to the model's float dtype breaks it
        model = PyTorchModel(TiedModel())
        tensor = model.to_tensor(X)
        assert tensor.dtype == torch.int64
        assert model.model(tensor).shape == (2, 10)

    def test_bool_input_keeps_its_dtype(self):
        model = PyTorchModel(nn.Linear(2, 1))
        tensor = model.to_tensor(torch.tensor([True, False]))
        assert tensor.dtype == torch.bool

    def test_dataframe_drops_bar_key_columns(self):
        model = PyTorchModel(nn.Linear(2, 1))
        df = pl.DataFrame(
            {
                "date": [datetime.datetime(2026, 1, 1)],
                "product": ["BTC_USDT_PERP"],
                "resolution": ["1d"],
                "a": [1.0],
                "b": [2.0],
            }
        )
        tensor = model.to_tensor(df)
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor, torch.tensor([[1.0, 2.0]]))

    def test_parameterless_model_falls_back_to_cpu_float32(self):
        model = PyTorchModel(nn.ReLU())
        tensor = model.to_tensor(np.array([1.0], dtype=np.float64))
        assert tensor.dtype == torch.float32
        assert tensor.device == torch.device("cpu")

    def test_unsupported_type_is_rejected(self):
        model = PyTorchModel(nn.Linear(2, 1))
        with pytest.raises(TypeError, match="unsupported data type for 'list'"):
            model.to_tensor([[1.0, 2.0]])  # ty: ignore[invalid-argument-type]


class TestPredict:
    def test_runs_without_grad_and_restores_training_mode(self):
        model = PyTorchModel(nn.Sequential(nn.Linear(2, 1), nn.Dropout(0.5)))
        model.model.train()
        pred = model.predict(pl.DataFrame({"a": [1.0], "b": [2.0]}))
        assert not pred.requires_grad
        assert model.model.training

    def test_eval_model_stays_in_eval(self):
        model = PyTorchModel(nn.Linear(2, 1))
        model.model.eval()
        model.predict(pl.DataFrame({"a": [1.0], "b": [2.0]}))
        assert not model.model.training


class TestEncodeDecode:
    def test_weights_round_trip(self):
        source, target = PyTorchModel(nn.Linear(2, 1)), PyTorchModel(nn.Linear(2, 1))
        target._restore_state(source._decode(source._encode()))
        assert torch.equal(source.model.weight, target.model.weight)
        assert torch.equal(source.model.bias, target.model.bias)

    def test_tied_weights_are_saved_once_and_stay_tied_on_load(self):
        source, target = PyTorchModel(TiedModel()), PyTorchModel(TiedModel())
        state = source._decode(source._encode())
        assert set(state) == {"emb.weight"}
        target._restore_state(state)
        assert torch.equal(source.model.emb.weight, target.model.emb.weight)
        assert target.model.head.weight is target.model.emb.weight

    def test_non_contiguous_weight_is_saved(self):
        linear = nn.Linear(3, 2)
        linear.weight = nn.Parameter(torch.randn(3, 2).t())
        assert not linear.weight.is_contiguous()
        model = PyTorchModel(linear)
        state = model._decode(model._encode())
        assert torch.equal(state["weight"], linear.weight)

    def test_missing_key_is_rejected(self):
        model = PyTorchModel(nn.Linear(2, 1))
        with pytest.raises(RuntimeError, match=r"missing keys: \['bias'\]"):
            model._restore_state({"weight": torch.zeros(1, 2)})

    def test_unexpected_key_is_rejected(self):
        model = PyTorchModel(nn.Linear(2, 1, bias=False))
        state = {"weight": torch.zeros(1, 2), "bias": torch.zeros(1)}
        with pytest.raises(RuntimeError, match=r"unexpected keys: \['bias'\]"):
            model._restore_state(state)

    def test_shape_mismatch_is_rejected(self):
        model = PyTorchModel(nn.Linear(2, 1))
        state = {"weight": torch.zeros(3, 2), "bias": torch.zeros(3)}
        with pytest.raises(RuntimeError, match="does not match the current model"):
            model._restore_state(state)

    def test_untied_model_cannot_skip_a_key_by_another_models_tie(self):
        # only the target model's own ties may be missing: an untied model still needs every key
        class Untied(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(10, 4)
                self.head = nn.Linear(4, 10, bias=False)

        source, target = PyTorchModel(TiedModel()), PyTorchModel(Untied())
        with pytest.raises(RuntimeError, match=r"missing keys: \['head.weight'\]"):
            target._restore_state(source._decode(source._encode()))


class TestCheckpoint:
    def test_round_trip_keeps_the_users_dict_and_the_weights(self):
        model = PyTorchModel(nn.Linear(2, 1))
        optimizer = torch.optim.SGD(model.model.parameters(), lr=0.1)
        data = model._encode_checkpoint(
            {"epoch": 3, "optimizer": optimizer.state_dict()}
        )
        checkpoint = model._decode_checkpoint(data)
        assert checkpoint["epoch"] == 3
        assert checkpoint["optimizer"] == optimizer.state_dict()
        weights = checkpoint[model._checkpoint_model_key]
        assert torch.equal(weights["weight"], model.model.weight)

    def test_tied_model_checkpoint_loads_back(self):
        source, target = PyTorchModel(TiedModel()), PyTorchModel(TiedModel())
        checkpoint = source._decode_checkpoint(source._encode_checkpoint({}))
        target._restore_state(checkpoint.pop(source._checkpoint_model_key))
        assert torch.equal(source.model.emb.weight, target.model.emb.weight)
        assert target.model.head.weight is target.model.emb.weight

    def test_reserved_model_key_is_rejected(self):
        model = PyTorchModel(nn.Linear(2, 1))
        with pytest.raises(ValueError, match="is reserved"):
            model._encode_checkpoint({model._checkpoint_model_key: {}})
