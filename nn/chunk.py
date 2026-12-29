"""Tail chunks of the horizon, for the self-consistency loss.

Fix stages ``1..s`` of an instance at ``x`` and move them to the right-hand
side. What remains is a problem of the same family on the last ``T - s``
stages, with ``x_s`` as its initial state::

    b_tail - A_tail,prefix x_prefix,    q_tail + P_tail,prefix x_prefix

For the first remaining stage this gives ``f - E x_s``, ``e - C x_s`` and
``q + S' x_s``; the global rows lose ``sum_{t <= s} G x_t``. If ``x`` is optimal
for the full instance, its tail is optimal for the chunk. So the network's
answer on the chunk can be compared with the tail of the full solution.

A chunk in the middle of the horizon is not exact, because its last stage is
also coupled to the stage after it. Only tails are built here.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from nn.batch import _STATIC, Layout, PaddedBatch, _gather_static, static_arrays


class TailChunk(NamedTuple):
    """Network inputs of a chunk, with its first stage moved to position 0."""

    stage_tok: jnp.ndarray    # (B, t_max, stage_dim)
    global_tok: jnp.ndarray   # (B, global_dim)
    stage_mask: jnp.ndarray   # (B, t_max)


def shift_stages(values: jnp.ndarray, start: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """``values`` ``(B, t_max, d)`` with stage ``start`` moved to 0; zero where ``mask`` is False."""
    t_max = values.shape[1]
    idx = jnp.minimum(jnp.arange(t_max)[None] + start[:, None], t_max - 1)
    return jnp.take_along_axis(values, idx[..., None], axis=1) * mask[..., None].astype(values.dtype)


def tail_chunk(batch: PaddedBatch, layout: Layout, x: jnp.ndarray, start: jnp.ndarray) -> TailChunk:
    """Tokens of stages ``start..T-1`` (0-based) with the earlier stages fixed at ``x``.

    ``x`` is ``(B, t_max n_s)`` and ``start`` ``(B,)`` with ``0 <= start < T``.
    The tokens equal those of ``stage_tokens`` and ``global_token`` on the
    chunk written as its own instance; ``start = 0`` returns the full one.
    """
    L = layout
    bsz, t_max = batch.stage_mask.shape
    nx, rows = L.n_x(t_max), L.rows(t_max)
    start = jnp.asarray(start)
    kept = jnp.repeat(jnp.arange(t_max)[None] >= start[:, None], L.n_s, axis=1)
    a = jnp.asarray(batch.a_mat)[:, :, :nx]
    x_prefix = jnp.where(kept, 0.0, jnp.asarray(x, dtype=a.dtype))
    b = jnp.asarray(batch.b) - jnp.einsum('bmn,bn->bm', a, x_prefix)
    # As in ``stage_tokens``, a row is scaled by the norm of the coefficients
    # it still has. The fixed columns are gone.
    norm = jnp.linalg.norm(a * kept[:, None], axis=-1)
    b = b / jnp.where(norm > 0.0, norm, 1.0)
    p_mat = jnp.asarray(batch.p_mat)[:, :nx, :nx]
    q = jnp.asarray(batch.q)[:, :nx] + jnp.einsum('bij,bj->bi', p_mat, x_prefix)
    tokens = jnp.concatenate([
        b[:, rows['stage']].reshape(bsz, t_max, L.m_stage),
        b[:, rows['eq']].reshape(bsz, t_max, L.m_eq),
        q.reshape(bsz, t_max, L.n_s),
    ], axis=-1)
    length = jnp.asarray(batch.T) - start
    mask = jnp.arange(t_max)[None] < length[:, None]
    global_tok = jnp.concatenate(
        [b[:, rows['glob']], 1.0 / length.astype(b.dtype)[:, None]], axis=-1)
    return TailChunk(shift_stages(tokens, start, mask), global_tok, mask)


def horizon_table(template, layout: Layout, t_max: int) -> dict[str, jax.Array]:
    """``static_arrays`` of every horizon ``1..t_max``; row ``T - 1`` holds horizon ``T``.

    ``MPData`` keeps only the horizons of its instances, and chunks are shorter.
    """
    per_T = [static_arrays(template, layout, T, t_max) for T in range(1, t_max + 1)]
    return jax.device_put({k: np.stack([s[k] for s in per_T]) for k in _STATIC})


def tail_batch(batch: PaddedBatch, layout: Layout, x: jnp.ndarray, start: jnp.ndarray,
               table: dict[str, jax.Array]) -> PaddedBatch:
    """The problem of ``tail_chunk`` as an unlabeled batch, which can be projected and scored.

    ``table`` is ``horizon_table``. The objective leaves out the cost of the
    fixed stages, which is constant.
    """
    L = layout
    bsz, t_max = batch.stage_mask.shape
    nx, rows = L.n_x(t_max), L.rows(t_max)
    start = jnp.asarray(start)
    kept = jnp.repeat(jnp.arange(t_max)[None] >= start[:, None], L.n_s, axis=1)
    a = jnp.asarray(batch.a_mat)[:, :, :nx]
    x_prefix = jnp.where(kept, 0.0, jnp.asarray(x, dtype=a.dtype))
    b = jnp.asarray(batch.b) - jnp.einsum('bmn,bn->bm', a, x_prefix)
    q_full = jnp.asarray(batch.q)
    p_mat = jnp.asarray(batch.p_mat)[:, :nx, :nx]
    q = q_full[:, :nx] + jnp.einsum('bij,bj->bi', p_mat, x_prefix)
    length = jnp.asarray(batch.T) - start
    mask = jnp.arange(t_max)[None] < length[:, None]

    def shifted(values, width):
        return shift_stages(values.reshape(bsz, t_max, width), start, mask).reshape(bsz, -1)

    zeros = jnp.zeros(bsz, dtype=b.dtype)
    return PaddedBatch(
        T=length, stage_mask=mask,
        b=jnp.concatenate([shifted(b[:, rows['stage']], L.m_stage),
                           shifted(b[:, rows['eq']], L.m_eq), b[:, rows['glob']]], axis=1),
        q=jnp.concatenate([shifted(q, L.n_s), jnp.zeros_like(q_full[:, nx:])], axis=1),
        obj_solution=zeros, x_solution=jnp.zeros((bsz, nx), dtype=b.dtype),
        solve_time=zeros, has_label=zeros, **_gather_static(table, length - 1),
    )


def consistency_loss(x_chunk: jnp.ndarray, x: jnp.ndarray, start: jnp.ndarray,
                     mask: jnp.ndarray) -> jnp.ndarray:
    """``||x_chunk - sg(x[start:])||² / n`` over the chunk's coordinates, averaged over instances.

    ``x_chunk`` is ``(B, t_max, n_s)`` with the chunk at position 0, and ``x``
    the target on the full horizon, of the same shape: the projected solution
    or the raw network output. Rows with ``start = 0`` have no chunk
    and do not count.
    """
    dtype = x_chunk.dtype
    target = shift_stages(jax.lax.stop_gradient(x).astype(dtype), start, mask)
    diff = (x_chunk - target) * mask[..., None].astype(dtype)
    n = jnp.maximum(mask.sum(-1) * x.shape[-1], 1).astype(dtype)
    used = (jnp.asarray(start) > 0).astype(dtype)
    return ((diff * diff).sum((1, 2)) / n * used).sum() / jnp.maximum(used.sum(), 1.0)
