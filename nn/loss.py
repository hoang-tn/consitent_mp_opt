"""Self-supervised loss and quality metrics on the lifted batch.

The objective is ``1/2 z'Pz + q'z`` on the lifted point ``z = (x, s)``. ``P``
and ``q`` are zero on the slacks, so it equals ``1/2 x'Px + q'x``.

Violations are measured on ``x`` against the original constraints
(``datagen.problems.check_feasible`` is the numpy twin):

- ``ineq``: ``max(A_in x - b_in, 0)``, the stage and global rows;
- ``eq``: ``|A_eq x - b_eq|``;
- ``box``: outside ``[lb, ub]``;
- ``cone``: ``dist(x_B, K_B)`` per block, without the box.

The loss follows eq. (2) of Tang et al. (arXiv:2410.11061), the objective
plus an L1 violation penalty, and adds the prox term that ties the network
output to its projection::

    coeff_obj f(x) + coeff_prox ||x̂ - sg(x)||² / n + coeff_vio ||violation(x)||_1

Douglas-Rachford stops after a fixed number of iterations, so ``x`` can still
violate the cone, box, and inequality constraints. The penalty covers that
remainder.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from nn.batch import Layout, PaddedBatch
from nn.cones import ConeOps, dist_cone

REL_GAP_FLOOR = 1.0


def masked_mean(values: jnp.ndarray, mask) -> jnp.ndarray:
    """Mean of ``values`` over entries where ``mask`` is True (0-safe)."""
    mask = jnp.asarray(mask, dtype=values.dtype).reshape(-1)
    return (values * mask).sum() / jnp.maximum(mask.sum(), 1.0)


def qp_obj(z: jnp.ndarray, batch: PaddedBatch) -> jnp.ndarray:
    """Per-problem ``1/2 z'Pz + q'z`` on the lifted point."""
    p_mat = jnp.asarray(batch.p_mat, dtype=z.dtype)
    q = jnp.asarray(batch.q, dtype=z.dtype)
    return 0.5 * jnp.einsum('bi,bij,bj->b', z, p_mat, z) + (z * q).sum(axis=-1)


def relative_gap(obj: jnp.ndarray, obj_star: jnp.ndarray) -> jnp.ndarray:
    """Signed relative optimality gap ``(f - f*) / max(|f*|, 1)``.

    Positive means worse than the solver. The floor turns it into the
    absolute gap when ``|f*| < 1``, so near-zero optima do not blow it up.
    """
    return (obj - obj_star) / jnp.maximum(jnp.abs(obj_star), REL_GAP_FLOOR)


def _x_mask(batch: PaddedBatch, layout: Layout, dtype) -> jnp.ndarray:
    """Real ``x`` coordinates, ``(B, t_max n_s)``."""
    stage_mask = jnp.asarray(batch.stage_mask)
    keep = jnp.broadcast_to(stage_mask[..., None], stage_mask.shape + (layout.n_s,))
    return keep.reshape(stage_mask.shape[0], -1).astype(dtype)


def violations(z: jnp.ndarray, batch: PaddedBatch, layout: Layout) -> dict[str, jnp.ndarray]:
    """Per-problem violations of the original constraints at ``x = z[:, :n_x]``.

    Returns the max of each group (``ineq``, ``eq``, ``box``, ``cone``),
    their overall ``max``, and ``l1``, the sum of every residual.
    """
    t_max = batch.stage_mask.shape[1]
    nx = layout.n_x(t_max)
    rows = layout.rows(t_max)
    x = z[:, :nx]
    dtype = x.dtype
    x_mask = _x_mask(batch, layout, dtype)
    a_x = jnp.asarray(batch.a_mat, dtype=dtype)[:, :, :nx]
    b = jnp.asarray(batch.b, dtype=dtype)
    cons_mask = jnp.asarray(batch.cons_mask, dtype=dtype)
    res = (jnp.einsum('bmn,bn->bm', a_x, x) - b) * cons_mask

    ineq = jnp.maximum(jnp.concatenate([res[:, rows['stage']], res[:, rows['glob']]], axis=1), 0.0)
    eq = jnp.abs(res[:, rows['eq']])
    lb = jnp.asarray(batch.lb, dtype=dtype)[:, :nx]
    ub = jnp.asarray(batch.ub, dtype=dtype)[:, :nx]
    box = (jnp.maximum(lb - x, 0.0) + jnp.maximum(x - ub, 0.0)) * x_mask

    ops = ConeOps.from_batch(batch).without_box()
    in_x = jnp.arange(ops.var_mask.shape[1]) < nx
    ops = ops._replace(var_mask=ops.var_mask & in_x[None, :])
    cone = dist_cone(z, ops)

    def worst(v):
        return v.max(axis=-1) if v.shape[-1] else jnp.zeros(v.shape[0], dtype=dtype)

    out = {'ineq': worst(ineq), 'eq': worst(eq), 'box': worst(box),
           'cone': worst(cone)}
    out['max'] = jnp.max(jnp.stack(list(out.values())), axis=0)
    out['l1'] = ineq.sum(-1) + eq.sum(-1) + box.sum(-1) + cone.sum(-1)
    return out


def solution_error_norms(z: jnp.ndarray, batch: PaddedBatch, layout: Layout):
    """Per-problem mean-absolute, L2, and Linf error of ``x`` against ``x_solution``."""
    nx = layout.n_x(batch.stage_mask.shape[1])
    x = z[:, :nx]
    mask = _x_mask(batch, layout, x.dtype)
    diff = (x - jnp.asarray(batch.x_solution, dtype=x.dtype)) * mask
    n = jnp.maximum(mask.sum(axis=-1), 1.0)
    return (jnp.abs(diff).sum(-1) / n, jnp.sqrt((diff * diff).sum(-1)),
            jnp.abs(diff).max(-1))


def projection_loss(
    z_proj: jnp.ndarray,
    x_hat: jnp.ndarray,
    batch: PaddedBatch,
    layout: Layout,
    *,
    coeff_obj: float = 1.0,
    coeff_prox: float = 0.1,
    coeff_vio: float = 10.0,
):
    """Batch-mean loss and aux metrics.

    ``z_proj`` is the projected lifted point and ``x_hat`` the network output
    ``(B, t_max n_s)``. The prox term is ``||x̂ - sg(x)||² / n`` over the real
    coordinates.
    """
    nx = x_hat.shape[1]
    obj = qp_obj(z_proj, batch)
    viol = violations(z_proj, batch, layout)
    mask = _x_mask(batch, layout, x_hat.dtype)
    diff = (x_hat - jax.lax.stop_gradient(z_proj[:, :nx]).astype(x_hat.dtype)) * mask
    prox = (diff * diff).sum(-1) / jnp.maximum(mask.sum(-1), 1.0)
    loss = (
        coeff_obj * obj.mean()
        + coeff_prox * prox.mean().astype(obj.dtype)
        + coeff_vio * viol['l1'].mean()
    )
    obj_star = jnp.asarray(batch.obj_solution, dtype=obj.dtype)
    label_mask = jnp.asarray(batch.has_label, dtype=obj.dtype)
    aux = {
        'obj': obj.mean(),
        'prox': prox.mean(),
        'viol_l1': viol['l1'].mean(),
        'viol_max': viol['max'].mean(),
        'obj_gap': masked_mean(relative_gap(obj, obj_star), label_mask),
        'n_labeled': label_mask.sum(),
    }
    return loss, aux
