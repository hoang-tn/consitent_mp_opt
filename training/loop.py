"""Train and test steps for the stage transformer on padded batches.

One step: tokens -> network -> ``x̂`` in the box -> lift -> Douglas-Rachford ->
``projection_loss``. A non-finite loss or gradient is skipped. The test step
times the network and DR apart and compares the projected point with the
Gurobi labels.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from nn.batch import Layout, PaddedBatch, lift
from nn.chunk import consistency_loss, tail_batch, tail_chunk
from nn.loss import (
    projection_loss,
    qp_obj,
    relative_gap,
    solution_error_norms,
    violations,
)
from nn.project import make_dr_projector
from nn.stage import predict


def make_project_fn(cfg):
    """Douglas-Rachford projector with the ``proj`` settings, for training and test."""
    proj = cfg.proj
    return make_dr_projector(
        n_iter=int(proj.n_iter),
        sigma=float(proj.sigma),
        omega=float(proj.omega),
        pinv_method='lu',
        dr_bwd=str(proj.dr_bwd),
        row_equilibrate=bool(proj.row_equilibrate),
    )


def make_loss_fn(cfg, layout: Layout):
    loss = cfg.loss
    return partial(
        projection_loss,
        layout=layout,
        coeff_obj=float(loss.coeff_obj),
        coeff_prox=float(loss.coeff_prox),
        coeff_vio=float(loss.coeff_vio),
    )


def make_optimizer(cfg, model, total_steps):
    """AdamW with a warmup-cosine schedule.

    This Optax treats ``decay_steps`` as the full schedule length, including
    warmup, so the cosine portion is ``decay_steps - warmup_steps``.
    """
    optim = cfg.optim
    total = max(int(total_steps), 2)
    requested = int(optim.warmup_steps)
    # A short run does not spend every step warming up.
    cap = max(total // 10, 1)
    warmup = min(requested, cap, total - 1) if requested > 0 else 0
    peak = float(optim.lr)
    end = peak * float(optim.min_lr_frac)
    if warmup == 0:
        schedule = optax.cosine_decay_schedule(peak, total, alpha=end / peak)
    else:
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=peak,
            warmup_steps=warmup,
            decay_steps=total,
            end_value=end,
        )
    return nnx.Optimizer(
        model,
        optax.chain(
            optax.clip_by_global_norm(float(optim.grad_clip)),
            optax.adamw(schedule, weight_decay=float(optim.weight_decay)),
        ),
        wrt=nnx.Param,
    )


def lift_and_project(project_fn, x_hat, batch, layout: Layout):
    """Lift ``x̂`` ``(B, t_max n_s)`` with its slacks and project it onto the feasible set."""
    return project_fn(lift(x_hat, batch, layout), batch)


CONSISTENCY_TARGETS = ('projected', 'raw')


def make_train_step(project_fn, loss_fn, layout: Layout, consistency_weight: float = 0.0,
                    consistency_target: str = 'projected', chunk_loss_weight: float = 0.0,
                    chunk_table=None):
    """Jitted step ``(graphdef, state, batch, draws) -> (loss, aux, grad_norm, state)``.

    ``draws`` holds the random integers of the step, each ``(B,)`` or absent:
    ``offset`` shifts the stage index of the full instance, ``start`` is the
    first stage of the tail chunk, and ``chunk_offset`` shifts the chunk's
    index. With ``consistency_weight > 0`` the network also solves the chunk,
    with the earlier stages fixed at the projected solution, and
    ``nn.chunk.consistency_loss`` ties its raw output on the chunk to the tail
    of ``consistency_target``: ``'projected'`` is the projected solution, and
    ``'raw'`` the network output before the projection. Either one is held
    constant, and the chunk is built from the projected solution in both cases.

    With ``chunk_loss_weight > 0`` the chunk's output is projected onto the
    chunk's own feasible set, and ``loss_fn`` on the chunk (objective, prox, and
    violations) is added. This needs ``chunk_table = nn.chunk.horizon_table(...)``.
    """
    weight = float(consistency_weight)
    chunk_weight = float(chunk_loss_weight)
    if chunk_weight > 0.0 and chunk_table is None:
        raise ValueError('chunk_loss_weight > 0 needs chunk_table')
    if consistency_target not in CONSISTENCY_TARGETS:
        raise ValueError(
            f'consistency.target must be one of {CONSISTENCY_TARGETS}, got {consistency_target!r}'
        )

    @jax.jit
    def train_step(graphdef, state, batch, draws):
        model, optimizer = nnx.merge(graphdef, state)

        def wrapped(mdl):
            x_hat = predict(mdl, batch, layout, draws.get('offset'))
            z_proj = lift_and_project(project_fn, x_hat, batch, layout)
            loss, aux = loss_fn(z_proj, x_hat, batch)
            if weight > 0.0 or chunk_weight > 0.0:
                start = draws['start']
                x_full = jax.lax.stop_gradient(z_proj[:, :x_hat.shape[1]])
                chunk = tail_chunk(batch, layout, x_full, start)
                x_chunk = mdl(*chunk, np.asarray(layout.lb), np.asarray(layout.ub),
                              draws.get('chunk_offset'))
                target = x_hat if consistency_target == 'raw' else x_full
                cons = consistency_loss(x_chunk, target.reshape(x_chunk.shape), start,
                                        chunk.stage_mask)
                loss = loss + weight * cons.astype(loss.dtype)
                aux = {**aux, 'consistency': cons}
                if chunk_weight > 0.0:
                    sub = tail_batch(batch, layout, x_full, start, chunk_table)
                    x_sub = x_chunk.reshape(x_hat.shape)
                    z_sub = lift_and_project(project_fn, x_sub, sub, layout)
                    sub_loss, sub_aux = loss_fn(z_sub, x_sub, sub)
                    loss = loss + chunk_weight * sub_loss
                    aux = {**aux, 'chunk_obj': sub_aux['obj'], 'chunk_viol': sub_aux['viol_l1']}
            return loss, aux

        (loss, aux), grads = nnx.value_and_grad(wrapped, has_aux=True)(model)
        grad_norm = optax.tree.norm(grads)
        ok = jnp.isfinite(loss) & jnp.isfinite(grad_norm)
        grads = jax.tree.map(lambda g: jnp.where(ok, g, jnp.zeros_like(g)), grads)
        optimizer.update(model, grads)
        aux = {**aux, 'skipped': jnp.where(ok, 0.0, 1.0)}
        return loss, aux, grad_norm, nnx.state((model, optimizer))

    return train_step


def make_timed_forward(project_fn, layout: Layout):
    """Jitted network and projection (with lifting), clocked apart."""

    @jax.jit
    def nn_fn(graphdef, state, batch):
        model, _optimizer = nnx.merge(graphdef, state)
        return predict(model, batch, layout)

    @jax.jit
    def proj_fn(x_hat, batch):
        return lift_and_project(project_fn, x_hat, batch, layout)

    return nn_fn, proj_fn


def make_test_quality_fn(loss_fn, layout: Layout, feas_tol: float):
    """Jitted per-instance quality of the projected point against the labels."""

    @jax.jit
    def quality_fn(z_proj, x_hat, batch):
        loss, _aux = loss_fn(z_proj, x_hat, batch)
        obj = qp_obj(z_proj, batch)
        obj_star = jnp.asarray(batch.obj_solution, dtype=obj.dtype)
        viol = violations(z_proj, batch, layout)
        x_l1, x_l2, x_linf = solution_error_norms(z_proj, batch, layout)
        return {
            'loss': jnp.full_like(obj, loss),
            'obj': obj,
            'obj_solver': obj_star,
            'obj_gap': relative_gap(obj, obj_star),
            'max_violation': viol['max'],
            'ineq_violation': viol['ineq'],
            'eq_violation': viol['eq'],
            'box_violation': viol['box'],
            'cone_violation': viol['cone'],
            'feasible': (viol['max'] <= feas_tol).astype(obj.dtype),
            'x_l1': x_l1,
            'x_l2': x_l2,
            'x_linf': x_linf,
        }

    return quality_fn


def validate(graphdef, state, batches: Callable[[], Iterator], *, nn_fn, proj_fn, quality_fn) -> dict:
    """Quality on labeled batches: relative gap and feasible fraction.

    One pass over ``batches()``. The first call of each shape compiles.
    Unlabeled rows are dropped. Raises when the pass is empty or none of its
    rows carry a solver label.
    """
    parts = {k: [] for k in ('obj_gap', 'feasible')}
    labeled_parts = []
    n = 0
    for batch in batches():
        x_hat = jax.block_until_ready(nn_fn(graphdef, state, batch))
        z_proj = jax.block_until_ready(proj_fn(x_hat, batch))
        quality = jax.device_get(quality_fn(z_proj, x_hat, batch))
        for key in parts:
            parts[key].append(np.asarray(quality[key], dtype=np.float64).reshape(-1))
        labeled_parts.append(np.asarray(batch.has_label, dtype=np.float64).reshape(-1))
        n += int(np.asarray(batch.stage_mask).shape[0])
    if n == 0:
        raise ValueError('validation saw no batches')
    labeled = np.concatenate(labeled_parts) > 0.0
    n_lab = int(labeled.sum())
    if n_lab == 0:
        raise ValueError('validation batches have no solver labels')
    out = {'num_samples': n, 'num_labeled': n_lab}
    for key, pieces in parts.items():
        values = np.concatenate(pieces)[labeled]
        out[key] = float(values.mean())
        if key == 'obj_gap':
            out['obj_gap_abs'] = float(np.abs(values).mean())
    return out


def per_sample_speedup(solve_time: np.ndarray, batch_time: float, batch_size: int) -> np.ndarray:
    """``solve_time_i / (batch_time / B)`` for each row of one batch."""
    if batch_size < 1:
        raise ValueError(f'batch_size must be >= 1, got {batch_size}')
    solve_time = np.asarray(solve_time, dtype=np.float64).reshape(-1)
    if solve_time.shape[0] != int(batch_size):
        raise ValueError(
            f'solve_time length {solve_time.shape[0]} != batch_size {batch_size}'
        )
    return solve_time / (float(batch_time) / float(batch_size))


def _shape_signature(tree) -> tuple:
    leaves, treedef = jax.tree.flatten(tree)
    return treedef, tuple(
        (np.shape(leaf), getattr(leaf, 'dtype', type(leaf))) for leaf in leaves
    )


# Averaged over every row. Everything else in the quality dict needs a label.
_ALL_ROWS = ('loss', 'obj', 'max_violation', 'ineq_violation', 'eq_violation',
             'box_violation', 'cone_violation', 'feasible')
# Reported as a max over rows as well as a mean.
_WORST = ('max_violation', 'ineq_violation', 'eq_violation', 'box_violation',
          'cone_violation', 'obj_gap', 'x_linf')


def evaluate(
    graphdef,
    state,
    batches: Callable[[], Iterator],
    batch_size: int,
    *,
    nn_fn,
    proj_fn,
    quality_fn,
) -> dict:
    """Timed test over ``batches()``, which yields ``PaddedBatch``es.

    An untimed pass compiles each distinct shape first. Prediction time is
    the network plus the projection (with lifting), and the
    speedup compares it with the stored Gurobi solve time. ``batch_size`` is
    the nominal size recorded in the summary.
    """
    seen = set()
    for batch in batches():
        key = _shape_signature(batch)
        if key not in seen:
            seen.add(key)
            x_hat = nn_fn(graphdef, state, batch)
            z_proj = proj_fn(x_hat, batch)
            jax.block_until_ready(quality_fn(z_proj, x_hat, batch))

    rows: dict[str, list] = {}
    batch_rows = []
    nn_total = proj_total = 0.0
    for batch_idx, batch in enumerate(batches()):
        b = int(batch.T.shape[0])
        t0 = time.perf_counter()
        x_hat = jax.block_until_ready(nn_fn(graphdef, state, batch))
        nn_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        z_proj = jax.block_until_ready(proj_fn(x_hat, batch))
        proj_time = time.perf_counter() - t0
        nn_total += nn_time
        proj_total += proj_time

        quality = {k: np.asarray(v, dtype=np.float64).reshape(-1)
                   for k, v in jax.device_get(quality_fn(z_proj, x_hat, batch)).items()}
        solve_time = np.asarray(batch.solve_time, dtype=np.float64)
        quality['speedup'] = per_sample_speedup(solve_time, nn_time + proj_time, b)
        quality['raw_speedup'] = per_sample_speedup(solve_time, nn_time, b)
        quality['solve_time'] = solve_time
        quality['has_label'] = np.asarray(batch.has_label, dtype=np.float64)
        for k, v in quality.items():
            rows.setdefault(k, []).append(v)
        batch_rows.append({
            'batch_idx': batch_idx, 'batch_size': b, 'nn_time': nn_time,
            'proj_time': proj_time, 'prediction_time': nn_time + proj_time,
            'obj_mean': float(quality['obj'].mean()),
            'max_violation_max': float(quality['max_violation'].max()),
            'feasible_mean': float(quality['feasible'].mean()),
        })

    if not rows:
        raise ValueError('timed test saw no batches')
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    labeled = rows.pop('has_label') > 0.0
    num = int(labeled.shape[0])
    n_lab = int(labeled.sum())
    n_batches = len(batch_rows)
    out = {
        'batch_size': int(batch_size), 'num_batches': n_batches, 'num_samples': num,
        'num_labeled': n_lab,
        'total_nn_time': nn_total, 'total_proj_time': proj_total,
        'total_prediction_time': nn_total + proj_total,
        'avg_nn_time_per_sample': nn_total / num,
        'avg_proj_time_per_sample': proj_total / num,
        'avg_prediction_time_per_sample': (nn_total + proj_total) / num,
        'avg_prediction_time_per_batch': (nn_total + proj_total) / n_batches,
    }
    for k, v in rows.items():
        values = v if k in _ALL_ROWS else v[labeled]
        if values.size == 0:
            continue
        out[k] = float(values.mean())
        if k in _WORST:
            out[f'{k}_max'] = float(values.max())
    if n_lab:
        out['obj_gap_abs'] = float(np.abs(rows['obj_gap'][labeled]).mean())
        out['total_solve_time'] = float(rows['solve_time'][labeled].sum())
        feasible = rows['feasible'][labeled] > 0.0
        if feasible.any():
            out['obj_gap_feasible'] = float(rows['obj_gap'][labeled][feasible].mean())
    out['batch_metrics'] = batch_rows
    return out
