"""Shared core of the continuous multi-period QP and SOCP problems (see ``docs/formulation.md``).

Every problem family (``datagen.families``) produces a **stage template**: the
cost blocks ``Q, S``, the row blocks ``A, C, D, E, F, G``, the cone layout of
one period, and the per-coordinate box ``lb, ub`` of one period.
The template does not depend on the horizon. Each instance holds its own ``T``,
an initial state ``x_0``, the linear cost ``q_{1:T}``, and the right-hand sides. ``docs/problem_families.md`` states the contract and
``validate_template`` checks it.

``sample_template`` and ``sample_instance`` dispatch on the family name.
``assemble`` stacks one instance into

    min  1/2 x' P x + q' x
    s.t. A_in x <= b_in,  A_eq x = b_eq,  x in K,  lb <= x <= ub

with ``x = (x_1, ..., x_T)``. Rows are ordered by stage (``[A; D]`` for stage 1,
``[A; C D]`` after that) and the global rows come last. The solver, the tests,
and the HDF5 loader all go through ``assemble``.

``check_feasible`` is our own residual check. We run it on every stored label
instead of trusting the solver's tolerances.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# Cone codes match ``nn.cones`` (a test checks this). They are repeated here so
# the sampler does not import JAX.
FREE, NONNEG, SOC = 0, 1, 2
MAX_TRIES = 200


def as_range(value, name):
    """Inclusive integer range. A scalar becomes ``(v, v)``."""
    if isinstance(value, (str, bytes)):
        raise TypeError(f'{name} must be an int or [lo, hi], got {value!r}')
    if hasattr(value, '__iter__'):
        pair = [int(v) for v in value]
        if len(pair) != 2:
            raise ValueError(f'{name} must be a scalar or [lo, hi], got {value!r}')
        if pair[0] > pair[1]:
            raise ValueError(f'{name} lo > hi: {pair}')
        return pair[0], pair[1]
    return int(value), int(value)


def spec_or(cfg, key, default=None):
    """``cfg[key]`` for a mapping, or ``default`` when it is missing or null."""
    value = cfg.get(key, None)
    return default if value is None else value


# ---------------------------------------------------------------- template

TEMPLATE_KEYS = ('Q', 'S', 'A', 'C', 'D', 'E', 'F', 'G', 'q_bar',
                 'cone_type', 'cone_dim', 'lb', 'ub')


def validate_template(template, *, tol=1e-9):
    """Raise unless ``template`` meets the contract in ``docs/problem_families.md``.

    Checks shapes, symmetry of ``Q``, convexity for every horizon
    (``lambda_min(Q) >= 2 ||S||_2``), that ``F`` has full row rank (so the
    lifted system the projector factors is nonsingular), and the box: finite,
    ``lb <= ub``, ``lb >= 0`` on nonneg coordinates and SOC heads, and SOC
    tails whose bounds are implied by the head bound (the projector enforces
    only the head).
    """
    missing = [k for k in TEMPLATE_KEYS if k not in template]
    if missing:
        raise ValueError(f'template is missing {missing}')
    Q, S = (np.asarray(template[k], dtype=np.float64) for k in ('Q', 'S'))
    n_s = Q.shape[0]
    if Q.shape != (n_s, n_s) or S.shape != (n_s, n_s):
        raise ValueError(f'Q and S must be ({n_s}, {n_s}), got {Q.shape} and {S.shape}')
    if n_s < 2:
        raise ValueError(f'a stage needs at least 2 variables, got {n_s}')
    for k in 'ACDEFG':
        if np.asarray(template[k]).ndim != 2 or np.asarray(template[k]).shape[1] != n_s:
            raise ValueError(f'{k} must have {n_s} columns, got {np.asarray(template[k]).shape}')
    if template['C'].shape != template['D'].shape or template['E'].shape != template['F'].shape:
        raise ValueError('C and D, and E and F, must have the same shape')
    for k in ('q_bar', 'lb', 'ub'):
        if np.asarray(template[k]).shape != (n_s,):
            raise ValueError(f'{k} must have shape ({n_s},), got {np.asarray(template[k]).shape}')
    cone_type = np.asarray(template['cone_type'])
    cone_dim = np.asarray(template['cone_dim'])
    if cone_type.shape != cone_dim.shape or int(cone_dim.sum()) != n_s:
        raise ValueError(f'cone_dim must sum to n_s={n_s}, got {cone_dim}')
    if not np.all(np.isin(cone_type, (FREE, NONNEG, SOC))):
        raise ValueError(f'unknown cone codes in {cone_type}')
    if np.any(cone_dim[cone_type == SOC] < 2) or np.any(cone_dim < 1):
        raise ValueError(f'bad cone dims {cone_dim}')

    if not np.allclose(Q, Q.T, atol=tol):
        raise ValueError('Q must be symmetric')
    lam_min = float(np.linalg.eigvalsh(Q)[0])
    s_norm = float(np.linalg.norm(S, 2))
    if lam_min < 2.0 * s_norm - tol:
        raise ValueError(
            f'need lambda_min(Q) >= 2 ||S||_2 for convexity at every T, got '
            f'{lam_min:.3g} < 2 * {s_norm:.3g}'
        )

    m_eq = template['F'].shape[0]
    if m_eq and np.linalg.matrix_rank(np.asarray(template['F'])) != m_eq:
        # Every inequality has its own slack and the equalities are block lower
        # triangular with F on the diagonal, so the lifted system has full row
        # rank at every horizon when F does.
        raise ValueError('F must have full row rank')

    lb = np.asarray(template['lb'], dtype=np.float64)
    ub = np.asarray(template['ub'], dtype=np.float64)
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError('lb and ub must be finite')
    if np.any(lb > ub):
        raise ValueError(f'lb > ub at {np.flatnonzero(lb > ub)}')
    start = 0
    for t, d in zip(cone_type, cone_dim):
        stop = start + int(d)
        if int(t) == NONNEG and np.any(lb[start:stop] < 0.0):
            raise ValueError(f'nonneg block {start}:{stop} needs lb >= 0')
        if int(t) == SOC:
            if lb[start] < 0.0:
                raise ValueError(f'SOC head {start} needs lb >= 0')
            tail = slice(start + 1, stop)
            if np.any(lb[tail] > -ub[start]) or np.any(ub[tail] < ub[start]):
                raise ValueError(
                    f'SOC block {start}:{stop}: tail box must contain [-ub_head, ub_head] '
                    'because the projector enforces only the head bound'
                )
        start = stop
    return template


def sample_template(problem, rng):
    """Draw the stage template of ``problem.family`` and check it.

    ``problem`` is the Hydra problem config. The result also holds ``spec``,
    the settings the family's ``sample_instance`` needs, with
    ``spec['family']`` set. ``spec`` is not stored in HDF5.
    """
    from datagen.families import get_family

    family = str(problem.family)
    T_lo, T_hi = as_range(problem.T, 'T')
    if T_lo < 1:
        raise ValueError(f'T must be >= 1, got {problem.T}')
    template = get_family(family).sample_template(problem, rng)
    template['spec'].update(family=family, T=(T_lo, T_hi))
    return validate_template(template)


def restore_spec(template, problem, seed):
    """Attach ``spec`` to a template loaded from HDF5, by re-sampling it from ``problem``.

    ``seed`` must be the dataset's template seed (the file attribute ``seed``).
    Families keep template-time draws in ``spec``, so a different seed would
    pair the stored matrices with another template's settings. This checks
    that the re-sampled template matches the stored one.
    """
    fresh = sample_template(problem, np.random.RandomState(int(seed) % (2 ** 32)))
    for key in TEMPLATE_KEYS:
        if not np.array_equal(np.asarray(fresh[key]), np.asarray(template[key])):
            raise ValueError(f'template entry {key!r} does not match {problem.family}/'
                             f'{problem.variant} at seed {seed}')
    template['spec'] = fresh['spec']
    return template


def draw_horizon(spec, rng):
    """Horizon ``T`` drawn uniformly from ``spec['T']``. Every family draws it first."""
    T_lo, T_hi = spec['T']
    return int(rng.randint(T_lo, T_hi + 1))


def add_ridge(Q, reg):
    """``Q`` plus ``reg`` on the diagonal of coordinates that have no curvature.

    A coordinate has no curvature when its diagonal entry is 0 (for PSD ``Q``
    its whole row is then 0). The ridge makes the minimizer unique; see rule 5
    in ``docs/problem_families.md``.
    """
    flat = np.diag(Q) == 0.0
    return Q + float(reg) * np.diag(flat.astype(np.float64))


def sample_instance(template, rng):
    """Draw one instance with the sampler of ``template['spec']['family']``.

    Keys: ``T, x0, q, b, e, f, g`` (stage-major, flat) and ``x_ref`` of shape
    ``(T, n_s)``, a feasible point used by the tests and not stored.
    """
    from datagen.families import get_family

    return get_family(template['spec']['family']).sample_instance(template, rng)


# ---------------------------------------------------------------- instance


def _stack(shape, blocks):
    """Sparse matrix of ``shape`` from ``(row, col, dense_block)`` placements."""
    rows, cols, vals = [], [], []
    for r0, c0, M in blocks:
        i, j = np.nonzero(M)
        rows.append(i + r0)
        cols.append(j + c0)
        vals.append(M[i, j])
    if not rows:
        return sp.csc_matrix(shape)
    return sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape,
    ).tocsc()


def assemble(template, inst):
    """Stack one instance into ``P, q, A_in, b_in, A_eq, b_eq, lb, ub`` plus cones.

    Row order is by stage, then the global rows. At ``t = 1`` the ``x_0`` terms
    move to the right-hand side: ``e_1 - C x_0`` and ``f_1 - E x_0``. The
    returned dict has ``n = T n_s``.
    """
    T = int(inst['T'])
    Q, S, A, C, D, E, F, G = (template[k] for k in ('Q', 'S', 'A', 'C', 'D', 'E', 'F', 'G'))
    n_s = Q.shape[0]
    m_loc, m_cpl, m_eq, m_glob = A.shape[0], C.shape[0], E.shape[0], G.shape[0]
    n = T * n_s
    b = np.asarray(inst['b']).reshape(T, m_loc)
    e = np.asarray(inst['e']).reshape(T, m_cpl)
    f = np.asarray(inst['f']).reshape(T, m_eq)
    x0 = np.asarray(inst['x0'])

    p_blocks, in_blocks, eq_blocks, b_in, b_eq = [], [], [], [], []
    m_stage = m_loc + m_cpl
    for t in range(T):
        p_blocks.append((t * n_s, t * n_s, Q))
        if t + 1 < T:
            p_blocks += [(t * n_s, (t + 1) * n_s, S), ((t + 1) * n_s, t * n_s, S.T)]
        r = t * m_stage
        in_blocks += [(r, t * n_s, A), (r + m_loc, t * n_s, D)]
        eq_blocks.append((t * m_eq, t * n_s, F))
        b_in += [b[t], e[t] - (C @ x0 if t == 0 else 0.0)]
        b_eq.append(f[t] - (E @ x0 if t == 0 else 0.0))
        if t:
            in_blocks.append((r + m_loc, (t - 1) * n_s, C))
            eq_blocks.append((t * m_eq, (t - 1) * n_s, E))
    r_glob = T * m_stage
    in_blocks += [(r_glob, t * n_s, G) for t in range(T)]
    b_in.append(np.asarray(inst['g']))

    lb_s, ub_s = np.asarray(template['lb']), np.asarray(template['ub'])
    return {
        'T': T, 'n': n, 'n_s': n_s,
        'P': _stack((n, n), p_blocks).tocsc(),
        'q': np.asarray(inst['q'], dtype=np.float64),
        'A_in': _stack((r_glob + m_glob, n), in_blocks),
        'b_in': np.concatenate(b_in).astype(np.float64),
        'A_eq': _stack((T * m_eq, n), eq_blocks),
        'b_eq': np.concatenate(b_eq).astype(np.float64),
        'lb': np.tile(lb_s, T), 'ub': np.tile(ub_s, T),
        'cone_type': np.tile(template['cone_type'], T),
        'cone_dim': np.tile(template['cone_dim'], T),
    }


def objective(assembled, x):
    """``1/2 x'Px + q'x``."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return 0.5 * float(x @ (assembled['P'] @ x)) + float(assembled['q'] @ x)


def check_feasible(assembled, x, tol=None):
    """Largest absolute violation of each constraint group at ``x``.

    Keys: ``eq``, ``ineq``, ``box``, ``cone`` (nonneg and SOC), and
    ``max``. With ``tol`` the dict also has ``ok = max <= tol``.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)

    def worst(v):
        return float(np.max(v)) if np.size(v) else 0.0

    cone = 0.0
    start = 0
    for t, d in zip(assembled['cone_type'], assembled['cone_dim']):
        block = x[start:start + int(d)]
        if int(t) == NONNEG:
            cone = max(cone, worst(np.maximum(-block, 0.0)))
        elif int(t) == SOC:
            cone = max(cone, max(float(np.linalg.norm(block[1:])) - float(block[0]), 0.0))
        start += int(d)
    res = {
        'eq': worst(np.abs(assembled['A_eq'] @ x - assembled['b_eq'])),
        'ineq': worst(np.maximum(assembled['A_in'] @ x - assembled['b_in'], 0.0)),
        'box': max(worst(np.maximum(assembled['lb'] - x, 0.0)),
                   worst(np.maximum(x - assembled['ub'], 0.0))),
        'cone': cone,
    }
    res['max'] = max(res.values())
    if tol is not None:
        res['ok'] = res['max'] <= float(tol)
    return res
