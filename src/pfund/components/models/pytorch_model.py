from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

if TYPE_CHECKING:
    from torch import Tensor

import io

import numpy as np
import polars as pl
import safetensors.torch
import torch
import torch.nn as nn

from pfund.components.bar_dataframe import KEY_COLS as BAR_KEY_COLS
from pfund.components.models.model_base import BaseModel


class PyTorchModel[UnderlyingModelT: nn.Module = nn.Module](
    BaseModel[UnderlyingModelT]
):
    _artifact_extension = ".safetensors"
    _checkpoint_extension = ".pth"

    def predict(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> Tensor:
        # inference: eval() gives dropout/batchnorm their inference behavior and
        # no_grad() skips the autograd graph. restore the prior mode so calling
        # predict() doesn't silently leave a still-training model stuck in eval.
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                pred_y = self.model(self.to_tensor(X), *args, **kwargs)
        finally:
            self.model.train(was_training)
        return pred_y

    def to_tensor(self, X: Tensor | np.ndarray | pl.DataFrame) -> Tensor:
        """Coerce X to a tensor matching the model's dtype and device.

        Accepts a torch.Tensor, a numpy array, or a polars dataframe. Float inputs are
        cast to the model's dtype, integer/bool inputs keep theirs, all move to its device.
        """
        # align the input with the model's device AND dtype (e.g. after
        # model.to("cuda") or a float64/bf16 model), else self.model(X) raises on
        # a device or dtype mismatch in the matmul; parameterless modules have no
        # parameter to read, so fall back to cpu/float32
        try:
            param = next(self.model.parameters())
            device, dtype = param.device, param.dtype
        except StopIteration:
            device, dtype = torch.device("cpu"), torch.float32

        if isinstance(X, torch.Tensor):
            tensor = X
        elif isinstance(X, np.ndarray):
            tensor = torch.tensor(X)
        elif isinstance(X, pl.DataFrame):
            # PFund keeps bar keys in feature dataframes for row alignment, but
            # date/product/resolution are not numerical model inputs.
            key_cols = [col for col in BAR_KEY_COLS if col in X.columns]
            tensor = torch.tensor(X.drop(key_cols).to_numpy())
        else:
            raise TypeError(
                f"unsupported data type for '{X.__class__.__name__}'; "
                + "predict() accepts a torch.Tensor, numpy array, or polars dataframe"
            )
        # only float inputs take the model's dtype: integer/bool inputs are indices or
        # masks (e.g. nn.Embedding needs Long), casting them to float breaks the model
        is_float = tensor.is_floating_point()
        return tensor.to(device=device, dtype=dtype if is_float else None)

    @staticmethod
    def _get_tied_keys(state: dict[str, Tensor]) -> set[str]:
        """Keys of a state_dict whose tensor is the same tensor as an earlier key's, e.g. tied weights."""
        seen: set[tuple[Any, ...]] = set()
        tied_keys: set[str] = set()
        for key, tensor in state.items():
            # empty tensors all have data_ptr 0, they share nothing
            if tensor.numel() == 0:
                continue
            identity = (
                tensor.untyped_storage().data_ptr(),
                tensor.storage_offset(),
                tuple(tensor.shape),
                tensor.stride(),
            )
            if identity in seen:
                tied_keys.add(key)
            else:
                seen.add(identity)
        return tied_keys

    @override
    def _get_initial_weights(self) -> bytes | None:
        # a lazy module's weights only exist after its first forward(), there's nothing to encode yet
        tensors = [*self.model.parameters(), *self.model.buffers()]
        if any(nn.parameter.is_lazy(tensor) for tensor in tensors):
            return None
        return super()._get_initial_weights()

    def _encode(self) -> bytes:
        # safetensors refuses tensors that share memory (e.g. head.weight = emb.weight) and
        # non-contiguous ones: save each tied tensor once, the module re-ties it on load
        state = self.model.state_dict()
        tied_keys = self._get_tied_keys(state)
        return safetensors.torch.save(
            {
                key: tensor.contiguous()
                for key, tensor in state.items()
                if key not in tied_keys
            }
        )

    def _decode(self, data: bytes) -> dict[str, Tensor]:
        return safetensors.torch.load(data)

    def _restore_state(self, state: dict[str, Any]) -> None:
        # frame torch's raw load error so architecture drift reads as a
        # pfund message instead of a bare "Missing key(s) in state_dict"
        error_msg = (
            f"failed to load saved weights into '{self.name}': the saved "
            + "state_dict does not match the current model architecture"
        )
        try:
            # strict=False: _encode() drops tied copies, loading the kept key fills them too.
            # size mismatches still raise here, missing/unexpected keys are checked below
            result = self.model.load_state_dict(state, strict=False)
        except RuntimeError as err:
            raise RuntimeError(error_msg) from err
        tied_keys = self._get_tied_keys(self.model.state_dict())
        missing_keys = set(result.missing_keys) - tied_keys
        if missing_keys or result.unexpected_keys:
            raise RuntimeError(
                f"{error_msg}, missing keys: {sorted(missing_keys)}, "
                + f"unexpected keys: {result.unexpected_keys}"
            )

    def _encode_checkpoint(self, checkpoint: dict[str, Any]) -> bytes:
        # the user's dict (optimizer, epoch, ...) plus the model's weights, which pfund saves and restores itself
        key = self._checkpoint_model_key
        if key in checkpoint:
            raise ValueError(
                f"checkpoint key {key!r} is reserved: pfund saves the model's weights itself, "
                + "pass only the rest, e.g. {'epoch': ..., 'optimizer': optimizer.state_dict()}"
            )
        buffer = io.BytesIO()
        torch.save({key: self.model.state_dict(), **checkpoint}, buffer)
        return buffer.getvalue()

    def _decode_checkpoint(
        self, data: bytes, *, weights_only: bool = True
    ) -> dict[str, Any]:
        # weights_only=True (default): a restricted unpickler (tensors, primitives, dicts/lists/tuples), so
        # loading a checkpoint can't run code. It covers state_dicts incl. the optimizer's, other types in the
        # user's dict need torch.serialization.add_safe_globals(), or weights_only=False for a trusted file.
        # map_location="cpu": land every tensor (incl. optimizer state) on CPU so a
        # GPU-saved checkpoint reloads on any box; the caller re-homes with .to(device).
        return torch.load(
            io.BytesIO(data), weights_only=weights_only, map_location="cpu"
        )
