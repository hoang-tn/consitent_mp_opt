"""Permutation-equivariant transformer encoder over a padded token sequence.

The encoder adds no positional encoding (the caller does): attention and pointwise MLPs are
permutation-equivariant, so permuting tokens of an instance permutes the
output the same way.  Padding tokens are excluded from attention through a
boolean key-padding mask.

Attention is implemented with plain JAX matmuls so the stack stays in
``default_float_dtype()``: no fused-attention kernel is reachable on this
stack (``jax.nn.dot_product_attention`` / Flax's attention never dispatch to
one here, and their fallback path materializes float32 logits, so they use
*more* memory than the matmuls).  Instead, each layer runs inside
``jax.checkpoint`` so backward saves only the ``(B, T, hid)`` carries per
layer instead of the ``(B, H, T, T)`` attention intermediates.  Measured at
the sizes that used to OOM (B=24, T=1301, H=8, hid=256, f32): 24.1 GiB ->
7.0 GiB peak, for one extra layer forward in backward.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from nn.mlp import _linear, default_float_dtype


class MultiHeadAttention(nnx.Module):
    """Dot-product multi-head attention kept in the input dtype.

    ``mask`` is ``(B, 1, 1, T)`` boolean, ``True`` = token participates.
    """

    def __init__(self, hid: int, num_heads: int, *, rngs: nnx.Rngs) -> None:
        if hid % num_heads != 0:
            raise ValueError(
                f'hid ({hid}) must be divisible by num_heads ({num_heads})'
            )
        self.num_heads = num_heads
        self.head_dim = hid // num_heads
        self.qkv = _linear(hid, 3 * hid, rngs)
        self.out = _linear(hid, hid, rngs)

    def __call__(self, x, mask) -> jnp.ndarray:
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 3, 1)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        scores = (q @ k) / jnp.sqrt(self.head_dim).astype(x.dtype)
        scores = jnp.where(mask, scores, jnp.finfo(x.dtype).min)
        weights = jax.nn.softmax(scores, axis=-1)
        ctx = (weights @ v).transpose(0, 2, 1, 3).reshape(B, T, -1)
        return self.out(ctx)


class TransformerLayer(nnx.Module):
    """Pre-LN transformer encoder layer."""

    def __init__(self, hid: int, num_heads: int, hid_ff: int, *, rngs: nnx.Rngs) -> None:
        self.mha = MultiHeadAttention(hid, num_heads, rngs=rngs)
        self.norm1 = nnx.LayerNorm(hid, rngs=rngs, param_dtype=default_float_dtype())
        self.lin_ff = _linear(hid, hid_ff, rngs)
        self.lin_out = _linear(hid_ff, hid, rngs)
        self.norm2 = nnx.LayerNorm(hid, rngs=rngs, param_dtype=default_float_dtype())

    def __call__(self, x, mask) -> jnp.ndarray:
        attended = self.mha(self.norm1(x), mask=mask)
        x = x + attended
        ff = self.lin_out(jax.nn.gelu(self.lin_ff(self.norm2(x)), approximate=False))
        return x + ff


class TransformerEncoder(nnx.Module):
    """Stacked ``TransformerLayer``s applied via ``jax.lax.scan``.

    ``mask`` is the ``(batch, t_max)`` validity mask; it is broadcast to the
    ``(batch, heads, q, kv)`` attention shape here.  Each layer call is
    wrapped in ``jax.checkpoint`` (rematerialization): backward saves only
    the per-layer ``(B, T, hid)`` carries and recomputes one layer at a
    time, so the ``(B, H, T, T)`` attention buffers are never all live.
    """

    def __init__(
        self,
        hid: int,
        num_heads: int,
        num_layers: int,
        hid_ff: int = -1,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        if num_layers < 1:
            raise ValueError(f'num_layers must be positive, got {num_layers}')
        if hid_ff == -1:
            hid_ff = 4 * hid

        @nnx.split_rngs(splits=num_layers)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def make_layer(rngs: nnx.Rngs) -> TransformerLayer:
            return TransformerLayer(hid, num_heads, hid_ff, rngs=rngs)

        self.layers = make_layer(rngs)
        self.num_layers = num_layers

    def __call__(self, x, mask) -> jnp.ndarray:
        mask = mask[:, None, None, :]
        layer_def, layer_state = nnx.split(self.layers)

        def _layer(x, params):
            return nnx.merge(layer_def, params)(x, mask)

        _remat_layer = jax.checkpoint(_layer)

        def _scan_step(x_carry, layer_slice):
            return _remat_layer(x_carry, layer_slice), None

        x, _ = jax.lax.scan(_scan_step, x, layer_state, length=self.num_layers)
        return x
