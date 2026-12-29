"""Stage-token transformer: one token per period plus one global token, variable horizon.

The input is the sequence ``[global, stage 1, ..., stage T]``:

- stage token ``t`` is ``[b_t, e_t, f_t, q_t]``: the right-hand sides of stage
  ``t``'s rows and its cost (``nn.batch.stage_tokens``);
- the global token is ``[g, 1/T]``: the right-hand side of the horizon-wide
  rows and the horizon length (``nn.batch.global_token``). Attention averages
  over stages, so without ``1/T`` it could not tell a sum over 4 stages from
  a sum over 8.

The right-hand sides are divided by their row norms on the data side, so they
are distances in the units of ``x``. Inside the model each feature is then
standardized with the mean and std of the training set (``fit_input_stats``),
which brings the cost, whose spread is small, to the scale of the rest. The
two statistics are stored in the model, so a checkpoint is self-contained.

Each kind of token has its own two-layer MLP embedding. A fixed sinusoidal
encoding marks the stage index (the global token has none), and attention is
bidirectional over the global token and the real stages. The matrices are
shared by the whole dataset and do not enter the network.

The encoder is pre-LN, so its residual stream keeps the scale of the embedded
tokens. A final LayerNorm (as ``ln_f`` in GPT-2) puts the head on an O(1)
input. Without it, a third to a half of the sigmoid outputs started saturated
on the tiny families, where they get almost no gradient.

The solution head reads the normalized hidden state ``h_t`` of each stage and
gives ``raw_t``, squashed into the box: ``x̂_t = lb + (ub - lb) sigmoid(raw_t)``.

``predict`` chains the tokens and the network and returns ``x̂`` of shape
``(B, t_max n_s)``, zero on padded stages.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from nn.batch import Layout, PaddedBatch, global_token, stage_tokens
from nn.mlp import MLP, default_float_dtype
from nn.transformer import TransformerEncoder


def bounded(raw: jnp.ndarray, lb, ub) -> jnp.ndarray:
    """``lb + (ub - lb) sigmoid(raw)``, broadcast over the last axis. Bounds must be finite."""
    lb = jnp.asarray(lb, dtype=raw.dtype)
    ub = jnp.asarray(ub, dtype=raw.dtype)
    return lb + (ub - lb) * jax.nn.sigmoid(raw)


class Buffer(nnx.Variable):
    """A saved model constant that is not trained (``nnx.Param`` is what the optimizer sees)."""


class StageTransformer(nnx.Module):
    """Stage tokens ``(B, t_max, stage_dim)`` and a global token ``(B, global_dim)`` to ``x̂``.

    ``__call__(stage_tok, global_tok, stage_mask, lb, ub)`` returns ``x̂``
    ``(B, t_max, n_s)`` inside ``[lb, ub]``, zero on padded stages. ``lb`` and
    ``ub`` are the stage box (length ``n_s``, finite). The input statistics
    start as mean 0 and std 1 (no change) until ``fit_input_stats`` sets them.
    ``offset`` ``(B,)`` shifts the stage index of each instance.
    """

    def __init__(self, *, stage_dim, global_dim, n_s, hid, num_heads, num_layers, rngs):
        dtype = default_float_dtype()
        self.n_s = int(n_s)
        self.stage_mean = Buffer(jnp.zeros(int(stage_dim), dtype))
        self.stage_std = Buffer(jnp.ones(int(stage_dim), dtype))
        self.global_mean = Buffer(jnp.zeros(int(global_dim), dtype))
        self.global_std = Buffer(jnp.ones(int(global_dim), dtype))
        self.embed_stage = MLP([int(stage_dim), hid, hid], rngs=rngs)
        self.embed_global = MLP([int(global_dim), hid, hid], rngs=rngs)
        self.transformer = TransformerEncoder(hid, num_heads, num_layers, rngs=rngs)
        self.norm = nnx.LayerNorm(hid, rngs=rngs, param_dtype=dtype)
        self.head = MLP([hid, hid, self.n_s], rngs=rngs)

    def _positional(self, t_max, dim, dtype, offset=None):
        """Fixed sinusoid of the stage index. Nothing is learned.

        ``(t_max, dim)``, or ``(B, t_max, dim)`` when ``offset`` ``(B,)`` shifts
        the index of each instance.
        """
        t = jnp.arange(t_max, dtype=jnp.float64)[:, None]
        if offset is not None:
            t = t + jnp.asarray(offset, dtype=jnp.float64)[:, None, None]
        k = jnp.arange(dim // 2, dtype=jnp.float64)
        angles = t * jnp.power(10000.0, -2.0 * k / dim)
        pe = jnp.zeros(t.shape[:-1] + (dim,), dtype=jnp.float64)
        pe = pe.at[..., 0::2].set(jnp.sin(angles))
        pe = pe.at[..., 1::2].set(jnp.cos(angles))
        return pe.astype(dtype)

    def __call__(self, stage_tok, global_tok, stage_mask, lb, ub, offset=None):
        # The data is float64. Without this cast, promotion would run a float32
        # network (mixed_precision) in float64.
        dtype = self.stage_mean[...].dtype
        stage_tok = jnp.asarray(stage_tok, dtype=dtype)
        global_tok = jnp.asarray(global_tok, dtype=dtype)
        stage_mask = jnp.asarray(stage_mask, dtype=bool)
        stage_tok = (stage_tok - self.stage_mean[...]) / self.stage_std[...]
        global_tok = (global_tok - self.global_mean[...]) / self.global_std[...]
        h = self.embed_stage(stage_tok)
        h = h + self._positional(h.shape[1], h.shape[-1], h.dtype, offset)
        h = jnp.concatenate([self.embed_global(global_tok)[:, None], h], axis=1)
        mask = jnp.concatenate([jnp.ones_like(stage_mask[:, :1]), stage_mask], axis=1)
        h = self.norm(self.transformer(h, mask))[:, 1:]
        x_hat = bounded(self.head(h), lb, ub)
        return x_hat * stage_mask[..., None].astype(x_hat.dtype)


def fit_input_stats(model: StageTransformer, batches, layout: Layout) -> None:
    """Set the input mean and std of ``model`` from the real tokens of ``batches``.

    Stage statistics run over the real stages of all instances, global
    statistics over the instances. A feature that is constant gets std 1.
    """
    stage_rows, global_rows = [], []
    for batch in batches:
        tokens = np.asarray(stage_tokens(batch, layout))
        stage_rows.append(tokens[np.asarray(batch.stage_mask, dtype=bool)])
        global_rows.append(np.asarray(global_token(batch, layout)))
    for rows, mean, std in ((np.concatenate(stage_rows), model.stage_mean, model.stage_std),
                            (np.concatenate(global_rows), model.global_mean, model.global_std)):
        sd = rows.std(axis=0)
        mean.set_value(jnp.asarray(rows.mean(axis=0), dtype=mean[...].dtype))
        std.set_value(jnp.asarray(np.where(sd > 1e-8, sd, 1.0), dtype=std[...].dtype))


def predict(model: StageTransformer, batch: PaddedBatch, layout: Layout, offset=None) -> jnp.ndarray:
    """The network on ``batch``: ``x̂`` of shape ``(B, t_max n_s)``, zero on padded stages.

    ``offset`` ``(B,)`` shifts the stage index of each instance (training only).
    """
    x_hat = model(stage_tokens(batch, layout), global_token(batch, layout),
                  batch.stage_mask, np.asarray(layout.lb), np.asarray(layout.ub), offset)
    return x_hat.reshape(x_hat.shape[0], -1)
