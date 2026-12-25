"""Synthetic family ``multiperiod``: random stage templates (see ``docs/formulation.md``).

One dataset fixes a **stage template** (``sample_template``): a random SPD
stage cost ``Q``, a cross-period cost ``S``, random row blocks
``A, C, D, E, F, G``, the cone layout of one period, and the box
``[l, u]``. Each instance (``sample_instance``) draws its own ``T``, an initial
state ``x_0``, the linear cost ``q_{1:T}``, and right-hand sides built from a
reference point, so every instance is feasible by construction.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from datagen.problems import FREE, MAX_TRIES, NONNEG, SOC, draw_horizon, spec_or

ENTRY_DISTS = frozenset({'normal', 'uniform', 'lognormal', 'rademacher'})


def validate_entries_spec(spec, name='values'):
    """Raise unless ``spec`` is a supported entry distribution."""
    if spec is None:
        return
    if not hasattr(spec, 'get'):
        raise TypeError(f'{name} must be a mapping or None, got {type(spec)!r}')
    dist = spec.get('dist', None)
    if dist is None:
        raise ValueError(f'{name} is missing required key dist')
    dist = str(dist).lower()
    if dist not in ENTRY_DISTS:
        raise ValueError(
            f'{name}.dist {dist!r} is unknown; expected one of {sorted(ENTRY_DISTS)}'
        )


def sample_entries(spec, n, rng, *, default=None, name='values'):
    """Draw ``n`` i.i.d. floats. ``None`` uses ``default``."""
    n = int(n)
    if n < 0:
        raise ValueError(f'{name}: n must be >= 0, got {n}')
    if spec is None:
        if default is None:
            raise ValueError(f'{name}: spec is None and no default was given')
        spec = default
    validate_entries_spec(spec, name=name)
    dist = str(spec_or(spec, 'dist')).lower()
    if dist == 'normal':
        loc = float(spec_or(spec, 'loc', 0.0))
        scale = float(spec_or(spec, 'scale', 1.0))
        return np.asarray(rng.normal(loc, scale, size=n), dtype=np.float64)
    if dist == 'uniform':
        lo = float(spec_or(spec, 'low'))
        hi = float(spec_or(spec, 'high'))
        return np.asarray(rng.uniform(lo, hi, size=n), dtype=np.float64)
    if dist == 'lognormal':
        mean = float(spec_or(spec, 'mean', 0.0))
        sigma = float(spec_or(spec, 'sigma', 1.0))
        return np.asarray(rng.lognormal(mean, sigma, size=n), dtype=np.float64)
    if dist == 'rademacher':
        return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n)
    raise ValueError(f'{name}.dist {dist!r} is unknown')


def sparse_spd_matrix(n, density, cond, rng, values=None):
    """Sparse SPD matrix with off-diagonal fill ``density`` and ``cond(P) == cond``.

    ``lambda_max(P) == 1``. The diagonal of the factor is full, so the
    condition-number shift adds no new nonzeros.
    """
    n = int(n)
    if n < 2:
        raise ValueError(f'n must be >= 2, got {n}')
    density = float(density)
    if not (0.0 <= density <= 1.0):
        raise ValueError(f'density must be in [0, 1], got {density}')
    cond = float(cond)
    if not np.isfinite(cond) or cond <= 1.0:
        raise ValueError(f'cond must be a finite float > 1, got {cond}')

    n_pairs = n * (n - 1) // 2
    k = int(round(density * n_pairs))
    iu, ju = np.triu_indices(n, k=1)
    pick = rng.choice(n_pairs, size=k, replace=False) if k else np.array([], dtype=int)
    default = {'dist': 'normal', 'loc': 0.0, 'scale': 1.0}
    diag = sample_entries(values, n, rng, default=default, name='p_values')
    off = sample_entries(values, k, rng, default=default, name='p_values')
    rows = np.concatenate([np.arange(n), iu[pick], ju[pick]])
    cols = np.concatenate([np.arange(n), ju[pick], iu[pick]])
    data = np.concatenate([diag, off, off])
    S = sp.csc_matrix((data, (rows, cols)), shape=(n, n))
    lam = np.linalg.eigvalsh(S.toarray())
    lo, hi = float(lam[0]), float(lam[-1])
    if not (hi > lo):
        raise ValueError(f'S is degenerate: lambda_min == lambda_max == {lo}')
    c = (hi - cond * lo) / (cond - 1.0)
    if not (lo + c > 0.0):
        raise ValueError(
            f'shift c={c} does not make S + cI positive definite '
            f'(lambda_min(S)={lo}, cond={cond})'
        )
    return ((S + c * sp.eye(n, format='csc')) / (hi + c)).tocsc()


def sparse_constraint_matrix(n, m, density, rng, a_values=None):
    """Sparse ``A`` of shape ``(m, n)`` with ``nnz == int(n * m * density)``.

    ``n`` is the number of variables and ``m`` the number of rows. Needs
    ``int(n * m * density) >= max(n, 2 * m)`` so every column has a nonzero
    and every row has at least two.
    """
    n = int(n)
    m = int(m)
    nnz = int(n * m * density)
    if n < 2 or m < 1:
        raise ValueError(f'need n >= 2 and m >= 1, got n={n}, m={m}')
    need = max(n, 2 * m)
    if nnz < need or nnz > n * m:
        raise ValueError(
            f'int({n}*{m}*{density})={nnz} is outside [{need}, {n * m}]'
        )
    # Build CSC of shape (n, m), then transpose to (m, n). Each of the m
    # columns of that CSC has between 2 and n entries.
    col_nnz = np.full(m, 2, dtype=int)
    remaining = nnz - 2 * m
    while remaining:
        free = np.flatnonzero(col_nnz < n)
        n_take = min(remaining, int(free.size))
        pick = free if n_take == free.size else rng.choice(free, size=n_take, replace=False)
        col_nnz[pick] += 1
        remaining -= n_take

    indices = np.empty(nnz, dtype=int)
    indices[:n] = rng.permutation(n)
    i = 0
    indptr = [0]
    for count in col_nnz:
        if i >= n:
            indices[i:i + count] = rng.choice(n, size=count, replace=False)
        elif i + count > n:
            taken = indices[i:n]
            rest = np.setdiff1d(np.arange(n), taken, assume_unique=True)
            indices[n:i + count] = rng.choice(rest, size=i + count - n, replace=False)
        i += int(count)
        indptr.append(i)
    default = {'dist': 'normal', 'loc': 0.0, 'scale': 1.0}
    values = sample_entries(
        a_values, nnz, rng, default=default, name='a_values',
    )
    return sp.csc_matrix((values, indices, indptr), shape=(n, m)).T.tocsc()


def _stage_layout(stage):
    """``(cone_type, cone_dim)`` of one period: free, nonneg, then each SOC block."""
    types, dims = [], []
    if int(stage.n_free):
        types.append(FREE)
        dims.append(int(stage.n_free))
    if int(stage.n_nonneg):
        types.append(NONNEG)
        dims.append(int(stage.n_nonneg))
    for d in spec_or(stage, 'soc_dims', []):
        if int(d) < 2:
            raise ValueError(f'soc_dims entries must be >= 2, got {d}')
        types.append(SOC)
        dims.append(int(d))
    if sum(dims) < 2:
        raise ValueError(f'a stage needs at least 2 variables, got {sum(dims)}')
    return np.asarray(types, dtype=np.int32), np.asarray(dims, dtype=np.int32)


def stage_box(cone_type, cone_dim, l, u):
    """Box ``(lb, ub)`` of one period. Nonneg coordinates and SOC heads get ``lb = max(l, 0)``."""
    lb = np.full(int(np.sum(cone_dim)), float(l))
    ub = np.full_like(lb, float(u))
    start = 0
    for t, d in zip(cone_type, cone_dim):
        if int(t) == NONNEG:
            lb[start:start + int(d)] = max(l, 0.0)
        elif int(t) == SOC:
            lb[start] = max(l, 0.0)
        start += int(d)
    return lb, ub


def _sparse_block(n, density, values, rng):
    """Dense ``(n, n)`` array with ``max(1, round(n^2 * density))`` random nonzeros."""
    k = max(1, int(round(n * n * float(density))))
    M = np.zeros(n * n)
    M[rng.choice(n * n, size=k, replace=False)] = sample_entries(
        values, k, rng, default={'dist': 'normal', 'loc': 0.0, 'scale': 1.0}, name='p_values',
    )
    return M.reshape(n, n)


def _row_block(n_s, m, density, values, rng):
    if m == 0:
        return np.zeros((0, n_s))
    return sparse_constraint_matrix(n_s, m, density, rng, a_values=values).toarray()


def sample_template(problem, rng):
    """Draw the stage template shared by every instance of a dataset.

    ``problem`` is the Hydra problem config (see
    ``configs/problem/multiperiod/tiny_socp.yaml``). The returned dict holds
    the matrices, the stage cone layout, the box, and ``spec``, the settings
    ``sample_instance`` needs. ``spec`` is not stored in HDF5.
    """
    stage, rows, bounds, cost = problem.stage, problem.rows, problem.bounds, problem.cost
    cone_type, cone_dim = _stage_layout(stage)
    n_s = int(cone_dim.sum())
    m_loc, m_cpl, m_eq, m_glob = (int(rows[k]) for k in ('m_loc', 'm_cpl', 'm_eq', 'm_glob'))
    l, u = float(bounds.l), float(bounds.u)
    if not l < 0.0 < u:
        raise ValueError(f'bounds must satisfy l < 0 < u, got l={l}, u={u}')
    if min(m_loc, m_cpl, m_eq, m_glob) < 0:
        raise ValueError('row counts must be >= 0')
    if m_eq >= n_s:
        raise ValueError(
            f'need m_eq < n_s so the equalities leave a stage some freedom, '
            f'got m_eq={m_eq}, n_s={n_s}'
        )
    slack_lo, slack_hi = float(problem.slack.low), float(problem.slack.high)
    if not 0.0 <= slack_lo <= slack_hi:
        raise ValueError(f'slack must satisfy 0 <= low <= high, got [{slack_lo}, {slack_hi}]')
    obj_scale = float(cost.obj_scale)
    if not np.isfinite(obj_scale) or obj_scale <= 0.0:
        raise ValueError(f'obj_scale must be finite and positive, got {obj_scale}')
    s_strength = float(cost.s_strength)
    if not 0.0 <= s_strength < 1.0:
        raise ValueError(f's_strength must be in [0, 1), got {s_strength}')
    q_spread = spec_or(cost, 'q_spread', None)
    validate_entries_spec(q_spread, name='q_spread')

    lb, ub = stage_box(cone_type, cone_dim, l, u)

    Q = obj_scale * sparse_spd_matrix(
        n_s, float(cost.p_density), float(cost.p_cond), rng, values=spec_or(cost, 'p_values', None),
    ).toarray()
    lam_min = float(np.linalg.eigvalsh(Q)[0])
    S = _sparse_block(n_s, float(cost.s_density), spec_or(cost, 'p_values', None), rng)
    S *= s_strength * lam_min / 2.0 / float(np.linalg.norm(S, 2))
    # Convexity for every horizon: the symbol Q + S e^{iw} + S' e^{-iw} is PSD
    # when lambda_min(Q) >= 2 ||S||_2 (validate_template checks it).

    a_density, a_values = float(problem.a_density), spec_or(problem, 'a_values', None)
    A = _row_block(n_s, m_loc, a_density, a_values, rng)
    C = _row_block(n_s, m_cpl, a_density, a_values, rng)
    D = _row_block(n_s, m_cpl, a_density, a_values, rng)
    for _ in range(MAX_TRIES):
        E = _row_block(n_s, m_eq, a_density, a_values, rng)
        F = _row_block(n_s, m_eq, a_density, a_values, rng)
        if m_eq == 0 or np.linalg.matrix_rank(F) == m_eq:
            break
    else:
        raise RuntimeError(f'no F with full row rank in {MAX_TRIES} tries')
    G = _row_block(n_s, m_glob, a_density, a_values, rng)
    q_bar = obj_scale * sample_entries(cost.q_values, n_s, rng, name='q_values')

    ref = spec_or(problem, 'ref', {})
    return {
        'Q': Q, 'S': S, 'A': A, 'C': C, 'D': D, 'E': E, 'F': F, 'G': G,
        'q_bar': q_bar, 'cone_type': cone_type, 'cone_dim': cone_dim,
        'lb': lb, 'ub': ub,
        'spec': {
            'l': l, 'u': u,
            'slack': (slack_lo, slack_hi), 'obj_scale': obj_scale,
            'q_spread': q_spread,
            'tail_scale': float(spec_or(ref, 'tail_scale', 0.5)),
            'soc_margin': tuple(float(v) for v in spec_or(ref, 'soc_margin', (0.05, 1.0))),
        },
    }


def _sample_stage_point(template, rng):
    """A point of ``K_s ∩ [l, u]^{n_s}``.

    Free coordinates lie in ``[l/2, u/2]``, nonneg ones in ``[0, u/2]``, SOC tails
    are small and the head is ``||tail|| + margin``. A draw that leaves
    ``[l, u]`` is redrawn.
    """
    spec = template['spec']
    lb, ub = template['lb'], template['ub']
    l, u = spec['l'], spec['u']
    margin_lo, margin_hi = spec['soc_margin']
    for _ in range(MAX_TRIES):
        x = np.empty(lb.shape[0])
        start = 0
        for t, d in zip(template['cone_type'], template['cone_dim']):
            stop = start + int(d)
            if int(t) == FREE:
                x[start:stop] = rng.uniform(l / 2.0, u / 2.0, size=int(d))
            elif int(t) == NONNEG:
                x[start:stop] = rng.uniform(0.0, u / 2.0, size=int(d))
            else:
                tail = rng.uniform(-spec['tail_scale'], spec['tail_scale'], size=int(d) - 1)
                x[start] = np.linalg.norm(tail) + rng.uniform(margin_lo, margin_hi)
                x[start + 1:stop] = tail
            start = stop
        if np.all(x >= lb) and np.all(x <= ub):
            return x
    raise RuntimeError(f'no reference point inside [{l}, {u}] in {MAX_TRIES} tries')


def sample_instance(template, rng):
    """Draw one instance: horizon, initial state, cost, and feasible right-hand sides.

    ``x_ref`` (the reference point ``x̄_{1:T}``, shape ``(T, n_s)``) is returned
    for tests only. It is feasible by construction and is not stored on disk.
    Stream order is ``T``, reference point, slacks, cost perturbation, so the
    cost spread does not change the right-hand sides.
    """
    spec = template['spec']
    n_s = template['Q'].shape[0]
    T = draw_horizon(spec, rng)
    X = np.stack([_sample_stage_point(template, rng) for _ in range(T + 1)])
    prev, cur = X[:-1], X[1:]

    def slack(m):
        return rng.uniform(*spec['slack'], size=(T, m))

    A, C, D, E, F, G = (template[k] for k in 'ACDEFG')
    f = prev @ E.T + cur @ F.T
    b = cur @ A.T + slack(A.shape[0])
    e = prev @ C.T + cur @ D.T + slack(C.shape[0])
    g = (cur @ G.T).sum(axis=0) + rng.uniform(*spec['slack'], size=G.shape[0])
    q = np.tile(template['q_bar'], (T, 1))
    if spec['q_spread'] is not None:
        delta = sample_entries(spec['q_spread'], T * n_s, rng, name='q_spread')
        q = q + spec['obj_scale'] * delta.reshape(T, n_s)
    return {
        'T': T, 'x0': X[0].copy(), 'q': q.reshape(-1), 'b': b.reshape(-1),
        'e': e.reshape(-1), 'f': f.reshape(-1), 'g': g, 'x_ref': cur.copy(),
    }
