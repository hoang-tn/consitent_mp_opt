"""Solve ``min 1/2 x'Px + q'x`` s.t. ``Ax = b``, ``x in K`` with Clarabel.

Clarabel wants ``A x + s = b``, ``s in K'``. We send ``A' = [A; -I_K]``,
``b' = [b; 0]``, and cones ``{0}^m × K_c``. ``I_K`` keeps only non-free
rows of the identity, and ``K_c`` is ``K`` with free blocks dropped.
Consecutive nonnegative blocks are merged. ``P`` is passed as its upper
triangle.

It is the independent continuous reference for the Gurobi labels
(``tests/test_gurobi.py``).
"""
from __future__ import annotations

import time

import clarabel
import numpy as np
from scipy import sparse as sp_sparse

from nn.cones import FREE, NONNEG, SOC


def clarabel_cones(cone_type, cone_dim):
    """Clarabel cones for the blocks of ``K`` (no equality zero cone).

    Consecutive ``NONNEG`` blocks become one ``NonnegativeConeT``.
    ``FREE`` blocks are skipped. ``SOC`` needs dimension at least 2.
    """
    cone_type = np.asarray(cone_type, dtype=np.int32).reshape(-1)
    cone_dim = np.asarray(cone_dim, dtype=np.int32).reshape(-1)
    if cone_type.shape != cone_dim.shape:
        raise ValueError('cone_type and cone_dim must have the same length')

    cones = []
    nn_run = 0
    for t, d in zip(cone_type, cone_dim):
        t, d = int(t), int(d)
        if d < 1:
            raise ValueError(f'cone_dim entries must be >= 1, got {d}')
        if t == FREE:
            if nn_run:
                cones.append(clarabel.NonnegativeConeT(nn_run))
                nn_run = 0
            continue
        if t == NONNEG:
            nn_run += d
            continue
        if nn_run:
            cones.append(clarabel.NonnegativeConeT(nn_run))
            nn_run = 0
        if t == SOC:
            if d < 2:
                raise ValueError(f'soc blocks need dimension >= 2, got {d}')
            cones.append(clarabel.SecondOrderConeT(d))
        else:
            raise ValueError(f'unknown cone_type {t}')
    if nn_run:
        cones.append(clarabel.NonnegativeConeT(nn_run))
    return cones


def _constrained_indices(cone_type, cone_dim):
    """Column indices of non-free variables, in variable order."""
    idx = []
    offset = 0
    for t, d in zip(cone_type, cone_dim):
        t, d = int(t), int(d)
        if t != FREE:
            idx.extend(range(offset, offset + d))
        offset += d
    return np.asarray(idx, dtype=np.int32)


def _as_csc(matrix, n, name):
    if sp_sparse.issparse(matrix):
        out = matrix.tocsc()
    else:
        out = sp_sparse.csc_matrix(np.asarray(matrix, dtype=np.float64))
    if out.shape != (n, n) and name == 'P':
        raise ValueError(f'P shape {out.shape} does not match n={n}')
    return out.astype(np.float64)


def solve_conic(P, q, A, b, cone_type, cone_dim, *, tol=None):
    """Solve with Clarabel; return ``(x, wall_time_s)``.

    ``cone_type`` / ``cone_dim`` are the per-block partition of ``x``
    (``nn.cones`` codes, ``sum(cone_dim) == n``). Raises ``RuntimeError``
    unless Clarabel reports ``Solved``. ``tol`` overrides Clarabel's
    duality-gap and feasibility tolerances (default ``1e-8``).
    """
    if sp_sparse.issparse(A):
        A_s = A.tocsc().astype(np.float64)
        m, n = int(A_s.shape[0]), int(A_s.shape[1])
    else:
        A_arr = np.asarray(A, dtype=np.float64)
        if A_arr.ndim != 2:
            raise ValueError(f'A must be 2-d, got shape {A_arr.shape}')
        m, n = int(A_arr.shape[0]), int(A_arr.shape[1])
        A_s = sp_sparse.csc_matrix(A_arr)

    q = np.asarray(q, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if q.shape != (n,):
        raise ValueError(f'q length {q.shape[0]} does not match n={n}')
    if b.shape != (m,):
        raise ValueError(f'b length {b.shape[0]} does not match m={m}')
    cone_type = np.asarray(cone_type, dtype=np.int32).reshape(-1)
    cone_dim = np.asarray(cone_dim, dtype=np.int32).reshape(-1)
    if cone_type.shape != cone_dim.shape or int(cone_dim.sum()) != n:
        raise ValueError(f'cone partition does not cover n={n} variables')

    P_s = _as_csc(P, n, 'P')
    if P_s.shape != (n, n):
        raise ValueError(f'P shape {P_s.shape} does not match n={n}')

    constrained = _constrained_indices(cone_type, cone_dim)
    n_k = int(constrained.shape[0])
    if n_k:
        I_k = sp_sparse.eye(n, format='csc', dtype=np.float64)[constrained].tocsc()
        A_cl = sp_sparse.vstack([A_s, -I_k], format='csc')
        b_cl = np.concatenate([b, np.zeros(n_k, dtype=np.float64)])
    else:
        A_cl = A_s
        b_cl = b
    cones = [clarabel.ZeroConeT(m)] + clarabel_cones(cone_type, cone_dim)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    if tol is not None:
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = float(tol)
    solver = clarabel.DefaultSolver(
        sp_sparse.triu(P_s, format='csc'), q, A_cl, b_cl, cones, settings,
    )
    t0 = time.perf_counter()
    sol = solver.solve()
    solve_time = time.perf_counter() - t0
    if sol.status != clarabel.SolverStatus.Solved:
        raise RuntimeError(f'clarabel returned {sol.status}')
    x = np.asarray(sol.x, dtype=np.float64).reshape(-1)
    if x.shape != (n,):
        raise RuntimeError(f'clarabel x length {x.shape[0]} does not match n={n}')
    return x, solve_time
