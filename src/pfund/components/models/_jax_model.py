# TODO: not tested/officially supported
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jax import Array

import io
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

from pfund.components.bar_dataframe import KEY_COLS as BAR_KEY_COLS
from pfund.components.models.model_base import BaseModel


class JAXModel(BaseModel):
    """Wraps a Flax or Equinox model.

    Flax: assign the model's variables to `self.variables` — this is the FULL
    variables collection, not just the "params" subtree. For models with
    BatchNorm (or any mutable collection) it must include those too, e.g.
    `self.variables = {"params": ..., "batch_stats": ...}`; otherwise apply()
    raises ScopeCollectionNotFound. save()/load() persist every collection.

    (`self.variables`, not `self.params`: `params` is reserved on every
    component for user-declared hyperparameters — see ComponentMixin.params.)

    Inference determinism is the caller's responsibility: JAX has no global
    eval() switch, so dropout/batchnorm behaviour is controlled per call via
    the model's own apply kwargs (e.g. train=False / deterministic=True / an
    rngs= key), forwarded through predict(*args, **kwargs).

    Equinox: params live inside `self.model` (a PyTree). save()/load()
    serialise the model's array leaves via eqx; load() fills them into the
    current `self.model`, so its architecture must already match (like
    torch's load_state_dict).
    """

    # the artifact is safetensors (flax) or equinox's serialised leaves, so it keeps BaseModel's ".bin"
    _checkpoint_extension = ".pkl"

    variables: Any = None

    def predict(self, X: pl.DataFrame, *args: Any, **kwargs: Any) -> Array:
        X_array = self._to_array(X)
        if self._is_equinox():
            pred_y = self.model(X_array, *args, **kwargs)
        else:
            if self.variables is None:
                raise ValueError(
                    f"'{self.name}' is using Flax but self.variables is not set"
                )
            pred_y = self.model.apply(self.variables, X_array, *args, **kwargs)
        return pred_y

    @staticmethod
    def _to_array(X: Array | np.ndarray | pl.DataFrame) -> Array:
        """Coerce X to a jax array.

        Accepts a jax array (passed through), a numpy array, or a polars dataframe.
        """
        if isinstance(X, jax.Array):
            return X
        if isinstance(X, np.ndarray):
            return jnp.asarray(X)
        if not isinstance(X, pl.DataFrame):
            raise TypeError(
                f"unsupported data type for '{X.__class__.__name__}'; "
                + "predict() accepts a jax array, numpy array, or polars dataframe"
            )
        # PFund keeps bar keys in feature dataframes for row alignment, but
        # date/product/resolution are not numerical model inputs.
        key_cols = [col for col in BAR_KEY_COLS if col in X.columns]
        return jnp.asarray(X.drop(key_cols).to_numpy())

    def _is_equinox(self) -> bool:
        try:
            import equinox as eqx
        except ImportError:
            return False
        return isinstance(self.model, eqx.Module)

    def _encode(self) -> bytes:
        if self._is_equinox():
            import equinox as eqx

            buffer = io.BytesIO()
            eqx.tree_serialise_leaves(buffer, self.model)
            return buffer.getvalue()

        from flax.traverse_util import flatten_dict
        from safetensors.flax import save

        if self.variables is None:
            raise ValueError(
                f"'{self.name}' is using Flax but self.variables is not set"
            )

        flat_params = {
            "/".join(key): value for key, value in flatten_dict(self.variables).items()
        }
        return save(flat_params)

    def _decode(self, data: bytes) -> Any:
        if self._is_equinox():
            # equinox deserialises leaves INTO the current model as the template, see _restore_state()
            return data

        from flax.traverse_util import unflatten_dict
        from safetensors.flax import load

        return unflatten_dict({tuple(k.split("/")): v for k, v in load(data).items()})

    def _restore_state(self, state: Any) -> None:
        if self._is_equinox():
            import equinox as eqx

            # deserialise leaves INTO the current model as the structural template —
            # like load_state_dict, self.model must already be the right architecture
            self.model = eqx.tree_deserialise_leaves(io.BytesIO(state), self.model)
            return
        self.variables = state

    # --- checkpointing (training state: params + optimizer + bookkeeping) --------
    # pickle (not orbax/msgpack): it's a single blob like the torch path and preserves
    # node types, so optax opt_state NamedTuples round-trip intact and optimizer.update()
    # resumes — a target-less orbax/msgpack restore would flatten them to dicts and break resume.

    def _encode_checkpoint(self, checkpoint: dict[str, Any]) -> bytes:
        # the user's dict (optimizer, epoch, ...) plus the model's state, which pfund saves and
        # restores itself: load_checkpoint() pops it and passes it to _restore_state()
        key = self._checkpoint_model_key
        if key in checkpoint:
            raise ValueError(
                f"checkpoint key {key!r} is reserved: pfund saves the model's state itself, "
                + "pass only the rest, e.g. {'epoch': ..., 'opt_state': opt_state}"
            )
        # the decoded form is what _restore_state() takes: serialised leaves for equinox, variables for flax
        return pickle.dumps({key: self._decode(self._encode()), **checkpoint})

    def _decode_checkpoint(
        self, data: bytes, *, weights_only: bool = True
    ) -> dict[str, Any]:
        # pickle has no restricted mode like torch's weights_only=True: loading a pickle can run code,
        # so it's only done when the caller says the checkpoint is trusted
        if weights_only:
            raise ValueError(
                f"'{self.name}' checkpoints are pickles, which can run code when loaded; "
                + "pass weights_only=False to load_checkpoint() for a checkpoint you trust"
            )
        return pickle.loads(data)
