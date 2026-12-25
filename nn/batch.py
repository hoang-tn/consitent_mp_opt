"""Padded batches of continuous multi-period instances in lifted equality form.

``datagen.problems.assemble`` gives, per instance,

    min 1/2 x'Px + q'x  s.t.  A_in x <= b_in,  A_eq x = b_eq,  x in K,  lb <= x <= ub.

The projector works on equalities, so the inequalities get slacks::

    z = (x, s),   a_i'x + ||a_i|| s_i = b_i,   A_eq x = b_eq,
    x in K ∩ box,  s >= 0.

Scaling each slack by its row norm makes ``s_i`` the Euclidean distance from
``x`` to the hyperplane ``a_i'x = b_i``, in the units of ``x``. The feasible
set in ``x`` is unchanged, but Douglas-Rachford converges much faster than
with unit slacks.

Every batch is padded to one horizon ``t_max`` with a fixed layout, so all
positions are static under jit (``Layout``)::

    columns  [x (t_max n_s) | s_stage (t_max m_stage) | s_glob (m_glob)]
    rows     [stage ineq (t_max m_stage) | eq (t_max m_eq) | glob (m_glob)]

Stage ``t`` owns the ``t``-th block of each group. A padded stage (``t >= T``)
turns its rows into pins of its own dummy columns: the stage slacks and the
first ``m_eq`` coordinates of ``x_t``. So ``A`` has full row rank and the
dummies stay at zero.

``(A, P)``, the box, and the cones depend only on ``T``, so ``MPData`` builds
them once per horizon and keeps them on the device, where a batch gathers its
rows by horizon (``_gather_static``). Per instance it stores only ``b``, ``q``,
and the labels, on the host.
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

import nn.precision  # noqa: F401  (x64 on before the float64 tables go to the device)
from datagen.problems import assemble, validate_template
from nn.cones import FREE, NONNEG, SOC, expand_cones, variable_cones


class Layout(NamedTuple):
    """Static sizes of one stage template. Hashable, so jitted closures can hold it."""

    n_s: int # total number of variables in one stage
    m_stage: int
    m_eq: int
    m_glob: int
    lb: tuple[float, ...]
    ub: tuple[float, ...]

    @classmethod
    def from_template(cls, template: Mapping[str, Any]) -> 'Layout':
        lb, ub = template['lb'], template['ub']
        return cls(
            n_s=int(template['Q'].shape[0]),
            m_stage=int(template['A'].shape[0] + template['C'].shape[0]),
            m_eq=int(template['E'].shape[0]),
            m_glob=int(template['G'].shape[0]),
            lb=tuple(float(v) for v in lb),
            ub=tuple(float(v) for v in ub),
        )

    @property
    def stage_dim(self) -> int:
        """Width of one stage token ``[b_t, e_t, f_t, q_t]``."""
        return self.m_stage + self.m_eq + self.n_s

    @property
    def global_dim(self) -> int:
        """Width of the global token ``[g, 1/T]``."""
        return self.m_glob + 1

    def n_x(self, t_max: int) -> int:
        return t_max * self.n_s

    def n_var(self, t_max: int) -> int:
        return t_max * (self.n_s + self.m_stage) + self.m_glob

    def n_row(self, t_max: int) -> int:
        return t_max * (self.m_stage + self.m_eq) + self.m_glob

    def rows(self, t_max: int) -> dict[str, slice]:
        """Row groups: ``stage`` inequalities, ``eq``, ``glob``."""
        a = t_max * self.m_stage
        b = a + t_max * self.m_eq
        return {'stage': slice(0, a), 'eq': slice(a, b), 'glob': slice(b, b + self.m_glob)}


class PaddedBatch(NamedTuple):
    """Dense lifted batch. ``N = layout.n_var(t_max)``, ``M = layout.n_row(t_max)``.

    From ``MPData.batch`` the static fields (``_STATIC``) are device arrays
    and the rest are numpy. ``x_solution`` is ``(B, t_max n_s)``, zero on
    padded stages and on unlabeled rows. ``soc_mask`` only carries the static
    SOC count.
    """

    T: np.ndarray            # (B,)
    stage_mask: np.ndarray   # (B, t_max)
    a_mat: np.ndarray        # (B, M, N)
    b: np.ndarray            # (B, M)
    p_mat: np.ndarray        # (B, N, N)
    q: np.ndarray            # (B, N)
    lb: np.ndarray           # (B, N)
    ub: np.ndarray           # (B, N)
    var_mask: np.ndarray     # (B, N)
    cons_mask: np.ndarray    # (B, M)
    cone_of: np.ndarray      # (B, N)
    var_type: np.ndarray     # (B, N)
    cone_pos: np.ndarray     # (B, N)
    cone_type: np.ndarray    # (B, N), one slot per possible cone
    soc_mask: np.ndarray     # (B, t_max * n_soc_stage)
    obj_solution: np.ndarray
    x_solution: np.ndarray
    solve_time: np.ndarray
    has_label: np.ndarray


_STATIC = ('a_mat', 'p_mat', 'lb', 'ub', 'var_mask', 'cons_mask',
           'cone_of', 'var_type', 'cone_pos', 'cone_type', 'soc_mask')


def _zero_instance(template, T: int) -> dict:
    """An instance with zero data, so ``assemble`` gives just the matrices for horizon ``T``."""
    n_s = template['Q'].shape[0]
    zeros = lambda k: np.zeros(k)
    return {'T': T, 'x0': zeros(n_s), 'q': zeros(T * n_s),
            'b': zeros(T * template['A'].shape[0]), 'e': zeros(T * template['C'].shape[0]),
            'f': zeros(T * template['E'].shape[0]), 'g': zeros(template['G'].shape[0])}


def _slack_scale(rows: np.ndarray) -> np.ndarray:
    """Slack coefficient ``||a_i||_2`` per inequality row (1 on an all-zero row)."""
    norm = np.linalg.norm(rows, axis=1)
    return np.where(norm > 0.0, norm, 1.0)


def static_arrays(template, layout: Layout, T: int, t_max: int) -> dict[str, np.ndarray]:
    """``(A, P)``, box, masks, and cones of horizon ``T`` padded to ``t_max``."""
    if not 1 <= T <= t_max:
        raise ValueError(f'T={T} is outside 1..t_max={t_max}')
    L = layout
    asm = assemble(template, _zero_instance(template, T))
    N, M, nx = L.n_var(t_max), L.n_row(t_max), L.n_x(t_max)
    s0 = nx                        # first stage slack column
    sg0 = nx + t_max * L.m_stage   # first global slack column
    rows = L.rows(t_max)
    r_stage, r_eq, r_glob = (rows[k].start for k in ('stage', 'eq', 'glob'))
    A = np.zeros((M, N))
    cons_mask = np.zeros(M, dtype=bool)
    A_in = asm['A_in'].toarray()
    A_eq = asm['A_eq'].toarray()
    Tn = T * L.n_s

    for t in range(t_max):
        real = t < T
        stage_rows = slice(r_stage + t * L.m_stage, r_stage + (t + 1) * L.m_stage)
        slack_cols = np.arange(s0 + t * L.m_stage, s0 + (t + 1) * L.m_stage)
        eq_rows = slice(r_eq + t * L.m_eq, r_eq + (t + 1) * L.m_eq)
        if real:
            block = A_in[t * L.m_stage:(t + 1) * L.m_stage]
            A[stage_rows, :Tn] = block
            A[np.arange(stage_rows.start, stage_rows.stop), slack_cols] = _slack_scale(block)
            A[eq_rows, :Tn] = A_eq[t * L.m_eq:(t + 1) * L.m_eq]
            cons_mask[stage_rows] = True
            cons_mask[eq_rows] = True
        else:
            A[np.arange(stage_rows.start, stage_rows.stop), slack_cols] = 1.0
            pins = t * L.n_s + np.arange(L.m_eq)
            A[np.arange(eq_rows.start, eq_rows.stop), pins] = 1.0
    block = A_in[T * L.m_stage:]
    A[r_glob:r_glob + L.m_glob, :Tn] = block
    A[np.arange(r_glob, r_glob + L.m_glob), np.arange(sg0, sg0 + L.m_glob)] = _slack_scale(block)
    cons_mask[r_glob:r_glob + L.m_glob] = True

    P = np.zeros((N, N))
    P[:Tn, :Tn] = asm['P'].toarray()

    pad_x = (t_max - T) * L.n_s
    pad_s = (t_max - T) * L.m_stage
    real_s = T * L.m_stage
    lb = np.concatenate([asm['lb'], np.full(pad_x, -np.inf), np.zeros(real_s),
                         np.full(pad_s, -np.inf), np.zeros(L.m_glob)])
    ub = np.full(N, np.inf)
    ub[:Tn] = asm['ub']
    var_mask = np.concatenate([np.ones(Tn, bool), np.zeros(pad_x, bool), np.ones(real_s, bool),
                               np.zeros(pad_s, bool), np.ones(L.m_glob, bool)])

    stage_type, stage_dim = expand_cones(template['cone_type'], template['cone_dim'])
    cone_type = np.concatenate([
        np.tile(stage_type, T), np.full(pad_x, FREE), np.full(real_s, NONNEG),
        np.full(pad_s, FREE), np.full(L.m_glob, NONNEG),
    ]).astype(np.int32)
    cone_dim = np.concatenate([
        np.tile(stage_dim, T), np.ones(pad_x + real_s + pad_s + L.m_glob, dtype=np.int32),
    ]).astype(np.int32)
    part = variable_cones(cone_type, cone_dim)
    cone_type_padded = np.full(N, FREE, dtype=np.int32)
    cone_type_padded[:cone_type.shape[0]] = cone_type
    n_soc_stage = int((stage_type == SOC).sum())
    soc_mask = np.zeros(t_max * n_soc_stage, dtype=bool)
    soc_mask[:T * n_soc_stage] = True
    return {
        'a_mat': A, 'p_mat': P, 'lb': lb, 'ub': ub, 'var_mask': var_mask,
        'cons_mask': cons_mask, 'cone_of': part['cone_of'], 'var_type': part['var_type'],
        'cone_pos': part['cone_pos'], 'cone_type': cone_type_padded, 'soc_mask': soc_mask,
    }


def instance_vectors(template, layout: Layout, inst, t_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Lifted ``b`` and ``q`` of one instance."""
    L = layout
    T = int(inst['T'])
    asm = assemble(template, inst)
    rows = L.rows(t_max)
    b = np.zeros(L.n_row(t_max))
    b[rows['stage'].start:rows['stage'].start + T * L.m_stage] = asm['b_in'][:T * L.m_stage]
    b[rows['eq'].start:rows['eq'].start + T * L.m_eq] = asm['b_eq']
    b[rows['glob']] = asm['b_in'][T * L.m_stage:]
    q = np.zeros(L.n_var(t_max))
    q[:T * L.n_s] = asm['q']
    return b, q


class MPData:
    """One split of a dataset, ready to cut into ``PaddedBatch``es.

    ``t_max`` defaults to the largest horizon in ``items``. Every batch uses the
    same ``t_max``, so the jitted steps compile once per batch size.
    """

    def __init__(self, template: Mapping[str, Any], items: Sequence[Mapping[str, Any]],
                 t_max: int | None = None):
        if not items:
            raise ValueError('MPData needs at least one instance')
        # The template may come from HDF5, so check the contract here too
        # (``project_cone`` enforces only the head bound on SOC blocks, for one).
        validate_template(template)
        self.template = template
        self.layout = Layout.from_template(template)
        self.T = np.asarray([int(i['T']) for i in items], dtype=np.int32)
        self.t_max = int(self.T.max()) if t_max is None else int(t_max)
        if self.T.max() > self.t_max:
            raise ValueError(f'an instance has T={self.T.max()} > t_max={self.t_max}')
        vecs = [instance_vectors(template, self.layout, i, self.t_max) for i in items]
        self.b = np.stack([v[0] for v in vecs])
        self.q = np.stack([v[1] for v in vecs])
        nx = self.layout.n_x(self.t_max)
        self.has_label = np.asarray([bool(i.get('has_label')) for i in items])
        self.obj_solution = np.zeros(len(items))
        self.x_solution = np.zeros((len(items), nx))
        self.solve_time = np.zeros(len(items))
        for k, inst in enumerate(items):
            if self.has_label[k]:
                x = np.asarray(inst['x_solution'], dtype=np.float64)
                self.x_solution[k, :x.shape[0]] = x
                self.obj_solution[k] = float(inst['obj_solution'])
                self.solve_time[k] = float(inst['solve_time'])
        # One slot per horizon; a batch gathers its rows on the device, so the
        # (B, M, N) and (B, N, N) stacks are never built on the host or copied.
        horizons = np.unique(self.T)
        self._slot = np.zeros(self.t_max + 1, dtype=np.int32)
        self._slot[horizons] = np.arange(horizons.size)
        per_T = [static_arrays(template, self.layout, int(T), self.t_max) for T in horizons]
        self._static = jax.device_put({k: np.stack([s[k] for s in per_T]) for k in _STATIC})

    def __len__(self) -> int:
        return int(self.T.shape[0])

    def batch(self, idx) -> PaddedBatch:
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        Ts = self.T[idx]
        static = _gather_static(self._static, self._slot[Ts])
        stage_mask = np.arange(self.t_max)[None, :] < Ts[:, None]
        return PaddedBatch(
            T=Ts, stage_mask=stage_mask, b=self.b[idx], q=self.q[idx],
            obj_solution=self.obj_solution[idx], x_solution=self.x_solution[idx],
            solve_time=self.solve_time[idx],
            has_label=self.has_label[idx].astype(np.float64), **static,
        )


@jax.jit
def _gather_static(table: dict, slots) -> dict:
    """Rows ``slots`` ``(B,)`` of the per-horizon tables ``(n_T, ...)``."""
    return {k: v[slots] for k, v in table.items()}


# --- Device-side helpers (jit-safe; ``layout`` is static) -------------------

def _row_norms(batch: PaddedBatch, layout: Layout, group: str) -> jnp.ndarray:
    """``||a_i||`` of the rows of ``group`` (``'stage'``, ``'eq'`` or ``'glob'``), ``(B, rows)``.

    For inequality rows this is the slack coefficient of the lift, so
    ``b_i / ||a_i||`` is the signed distance from the origin to the row's
    hyperplane, in the units of ``x``. A padded stage has unit pins, and an
    all-zero row counts as 1.
    """
    L = layout
    rows = L.rows(batch.stage_mask.shape[1])[group]
    a = jnp.asarray(batch.a_mat)[:, rows, :L.n_x(batch.stage_mask.shape[1])]
    norm = jnp.linalg.norm(a, axis=-1)
    return jnp.where(norm > 0.0, norm, 1.0)


def stage_tokens(batch: PaddedBatch, layout: Layout) -> jnp.ndarray:
    """``(B, t_max, stage_dim)`` tokens ``[b_t, e_t, f_t, q_t]``; zero on padded stages.

    The right-hand sides already have ``x_0`` folded into stage 1, and each row
    is divided by its norm (``_row_norms``). So every right-hand side is a
    distance in the units of ``x``, the scale of the box, whatever the row
    coefficients are. The cost ``q_t`` is left as is.
    """
    L = layout
    stage_mask = jnp.asarray(batch.stage_mask)
    bsz, t_max = stage_mask.shape
    rows = L.rows(t_max)
    b = jnp.asarray(batch.b)
    ineq = b[:, rows['stage']] / _row_norms(batch, L, 'stage')
    eq = b[:, rows['eq']] / _row_norms(batch, L, 'eq')
    q = jnp.asarray(batch.q)[:, :L.n_x(t_max)].reshape(bsz, t_max, L.n_s)
    tokens = jnp.concatenate([ineq.reshape(bsz, t_max, L.m_stage),
                              eq.reshape(bsz, t_max, L.m_eq), q], axis=-1)
    return tokens * stage_mask[..., None].astype(tokens.dtype)


def global_token(batch: PaddedBatch, layout: Layout) -> jnp.ndarray:
    """``(B, global_dim)`` token ``[g / ||a_glob||, 1/T]`` of the horizon-wide rows and the horizon."""
    b = jnp.asarray(batch.b)
    g = b[:, layout.rows(batch.stage_mask.shape[1])['glob']] / _row_norms(batch, layout, 'glob')
    return jnp.concatenate([g, 1.0 / jnp.asarray(batch.T, dtype=g.dtype)[:, None]], axis=-1)


def lift(x: jnp.ndarray, batch: PaddedBatch, layout: Layout) -> jnp.ndarray:
    """``x`` ``(B, t_max n_s)`` -> lifted anchor ``z`` ``(B, N)``.

    The slacks of the anchor are ``(b_i - a_i'x) / ||a_i||``, so ``z`` meets the
    lifted inequality rows with equality. A violated row has a negative slack.
    """
    L = layout
    t_max = batch.stage_mask.shape[1]
    rows = L.rows(t_max)
    nx = L.n_x(t_max)
    x = jnp.asarray(x)
    a_mat = jnp.asarray(batch.a_mat, dtype=x.dtype)
    b = jnp.asarray(batch.b, dtype=x.dtype)

    def slack(r, cols):
        scale = jnp.diagonal(a_mat[:, r, cols], axis1=1, axis2=2)
        return (b[:, r] - jnp.einsum('bmn,bn->bm', a_mat[:, r, :nx], x)) / scale

    n_s_stage = t_max * L.m_stage
    return jnp.concatenate([
        x,
        slack(rows['stage'], slice(nx, nx + n_s_stage)),
        slack(rows['glob'], slice(nx + n_s_stage, nx + n_s_stage + L.m_glob)),
    ], axis=1)
