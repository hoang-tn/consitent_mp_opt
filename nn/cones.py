"""Cone partition of the variables and the Euclidean projection onto ``K ∩ box``.

Every block of ``K = K_1 x ... x K_B`` is one of

- ``FREE``   ``R^d``,
- ``NONNEG`` ``R^d_+``,
- ``SOC``    ``{(t, u) : ||u||_2 <= t}``, the first coordinate is the head.

``FREE`` and ``NONNEG`` blocks are split into singletons (``expand_cones``),
since their projection is coordinate-wise.

Each variable also has a box ``lb <= x <= ub`` (``±inf`` when there is none).
``project_cone`` projects onto ``K ∩ box`` in closed form:

- singletons: ``clip(x, lb, ub)``, with ``lb`` raised to 0 on ``NONNEG``;
- SOC blocks: the truncated cone ``{||u|| <= t <= ub_head}``. If the plain
  SOC projection has ``t <= ub_head`` it is the answer. Otherwise the
  projection lies on the cap ``t = ub_head`` (if it were inside the halfspace,
  it would be a local, hence global, projection onto the cone), so it is the
  projection onto the disk ``{t = ub_head, ||u|| <= ub_head}``.

Bounds on SOC tails are not enforced here. They are implied when
``lb_tail <= -ub_head`` and ``ub_tail >= ub_head``; ``nn.batch`` checks that.

``ConeOps`` reads the padded batch (see ``nn.batch``). Padding variables are
``FREE`` singletons with an infinite box and ``var_mask=False``. Every division
is guarded with the double-``where`` pattern, so gradients stay finite at
``||u|| = 0``, on the cone boundary, and with infinite bounds.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from nn.batch import PaddedBatch

FREE = 0
NONNEG = 1
SOC = 2


def expand_cones(cone_type, cone_dim) -> tuple[np.ndarray, np.ndarray]:
    """Split ``FREE`` / ``NONNEG`` blocks into singleton cones; keep SOC blocks."""
    cone_type = np.asarray(cone_type, dtype=np.int32).reshape(-1)
    cone_dim = np.asarray(cone_dim, dtype=np.int32).reshape(-1)
    soc = cone_type == SOC
    reps = np.where(soc, 1, cone_dim)
    out_type = np.repeat(cone_type, reps)
    out_dim = np.repeat(np.where(soc, cone_dim, 1), reps)
    return out_type.astype(np.int32), out_dim.astype(np.int32)


def variable_cones(cone_type, cone_dim) -> dict[str, np.ndarray]:
    """Per-variable ``cone_of`` (block id), ``var_type``, and ``cone_pos`` (1 on SOC tails)."""
    cone_type = np.asarray(cone_type, dtype=np.int32).reshape(-1)
    cone_dim = np.asarray(cone_dim, dtype=np.int32).reshape(-1)
    cone_of = np.repeat(np.arange(cone_type.shape[0], dtype=np.int32), cone_dim)
    var_type = cone_type[cone_of]
    starts = np.repeat(np.cumsum(cone_dim) - cone_dim, cone_dim)
    offset = np.arange(cone_of.shape[0], dtype=np.int32) - starts
    pos = np.where(var_type == SOC, np.minimum(offset, 1), 0)
    return {
        'cone_of': cone_of,
        'var_type': var_type.astype(np.int32),
        'cone_pos': pos.astype(np.int32),
    }


class ConeOps(NamedTuple):
    """Cone membership and box of one padded batch.

    Per-variable arrays are ``(B, n_max)``, per-cone arrays ``(B, n_cone_max)``.
    ``n_soc_max`` is the width of ``batch.soc_mask``, so it is static under jit.
    """

    cone_of: jnp.ndarray
    var_type: jnp.ndarray
    cone_pos: jnp.ndarray
    var_mask: jnp.ndarray
    lb: jnp.ndarray
    ub: jnp.ndarray
    n_cone_max: int
    n_soc_max: int

    @classmethod
    def from_batch(cls, batch: 'PaddedBatch') -> 'ConeOps':
        return cls(
            cone_of=jnp.asarray(batch.cone_of, dtype=jnp.int32),
            var_type=jnp.asarray(batch.var_type, dtype=jnp.int32),
            cone_pos=jnp.asarray(batch.cone_pos, dtype=jnp.int32),
            var_mask=jnp.asarray(batch.var_mask),
            lb=jnp.asarray(batch.lb),
            ub=jnp.asarray(batch.ub),
            n_cone_max=int(batch.cone_type.shape[1]),
            n_soc_max=int(batch.soc_mask.shape[1]),
        )

    def without_box(self) -> 'ConeOps':
        """The same partition with an infinite box, so ``project_cone`` is onto ``K`` alone."""
        inf = jnp.full_like(self.lb, jnp.inf)
        return self._replace(lb=-inf, ub=inf)

    @property
    def is_conic(self) -> jnp.ndarray:
        return self.var_type == SOC

    @property
    def is_head(self) -> jnp.ndarray:
        return (self.var_type == SOC) & (self.cone_pos == 0)


def safe_sqrt(s):
    """``sqrt(s)`` with a finite (zero) gradient at ``s == 0``."""
    positive = s > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, s, 1.0)), 0.0)


def _scatter_cone(x, mask, ops: ConeOps):
    """Sum ``x`` (where ``mask``) onto cone ids; ``x`` is ``(B, n_max, hid)``."""
    batch = jnp.arange(x.shape[0])[:, None]
    out = jnp.zeros((x.shape[0], ops.n_cone_max, x.shape[-1]), dtype=x.dtype)
    return out.at[batch, ops.cone_of].add(jnp.where(mask, x, 0.0))


def _gather_cone(cone_h, ops: ConeOps):
    """Broadcast ``(B, n_cone_max, hid)`` back to variables ``(B, n_max, hid)``."""
    batch = jnp.arange(cone_h.shape[0])[:, None]
    return cone_h[batch, ops.cone_of]


def _project_soc(x, ops: ConeOps):
    """Project SOC blocks onto the truncated cone ``{||u|| <= t <= ub_head}``.

    Per block with head ``t`` and ``nu = ||u||``, the plain SOC projection is::

        (t, u)                          if nu <= t
        0                               if nu <= -t
        (t + nu) / 2 * (1, u / nu)      otherwise

    If its head exceeds ``ub_head``, the result is the cap point
    ``(ub_head, u * min(1, ub_head / nu))``. Rows of other types pass through.
    """
    head = ops.is_head[..., None]
    tail = (ops.is_conic & (ops.cone_pos != 0))[..., None]
    t = _scatter_cone(x, head, ops)
    nu = safe_sqrt(_scatter_cone(x * x, tail, ops))
    inside = nu <= t
    polar = nu <= -t
    alpha = 0.5 * (t + nu)
    head_new = jnp.where(inside, t, jnp.where(polar, 0.0, alpha))
    nu_pos = nu > 0.0
    ratio = jnp.where(nu_pos, alpha / jnp.where(nu_pos, nu, 1.0), 0.0)
    tail_scale = jnp.where(inside, 1.0, jnp.where(polar, 0.0, ratio))

    # Cap at the head's upper bound. ``ub_head`` is data, so an infinite bound
    # is replaced before any arithmetic to keep the unselected branch finite.
    ub_head = _scatter_cone(ops.ub[..., None].astype(x.dtype), head, ops)
    finite = jnp.isfinite(ub_head)
    u = jnp.where(finite, ub_head, 0.0)
    cap = finite & (head_new > u)
    shrink = nu > u
    cap_scale = jnp.where(shrink, u / jnp.where(shrink, nu, 1.0), 1.0)
    head_new = jnp.where(cap, u, head_new)
    tail_scale = jnp.where(cap, cap_scale, tail_scale)
    return jnp.where(
        head,
        _gather_cone(head_new, ops),
        jnp.where(tail, x * _gather_cone(tail_scale, ops), x),
    )


def project_cone(x: jnp.ndarray, ops: ConeOps) -> jnp.ndarray:
    """Euclidean projection of every channel of ``x`` onto ``K ∩ box``, per block.

    ``x`` has shape ``(B, n_max, hid)`` or ``(B, n_max)``.
    """
    squeeze = x.ndim == 2
    if squeeze:
        x = x[..., None]
    lb = ops.lb.astype(x.dtype)
    lo = jnp.where(ops.var_type == NONNEG, jnp.maximum(lb, 0.0), lb)[..., None]
    hi = ops.ub.astype(x.dtype)[..., None]
    out = jnp.where(ops.is_conic[..., None], _project_soc(x, ops), jnp.clip(x, lo, hi))
    return out[..., 0] if squeeze else out


def dist_cone(x: jnp.ndarray, ops: ConeOps) -> jnp.ndarray:
    """``||x - project_cone(x)||_2`` per block and channel, ``(B, n_cone_max[, hid])``.

    Variables with ``var_mask=False`` do not contribute.
    """
    squeeze = x.ndim == 2
    if squeeze:
        x = x[..., None]
    r = x - project_cone(x, ops)
    d = safe_sqrt(_scatter_cone(r * r, ops.var_mask[..., None], ops))
    return d[..., 0] if squeeze else d
