"""Dense Euclidean projection onto ``{Ax = b} ∩ K`` by Douglas-Rachford.

``K`` is the cone partition of ``nn.cones`` (free / nonneg / soc blocks)
intersected with the per-variable box. ``nn.batch`` builds the lifted,
pin-padded ``A`` so this projector and the network see one shape.

Iteration (state ``s``, point ``y``; all ``(B, N)``)::

    z = Π_aff(s) = s - A⁺ (A s - b)
    t = Π_K((2 z - s + 2 σ y) / (1 + 2 σ))
    s ← s + ω (t - z)

started at ``s = 0`` and returning ``Π_aff(s)`` after ``n_iter`` steps, so
``Ax = b`` holds to roundoff and only the cone residual is approximate.  The
shrink step is ``prox_{σ‖·-y‖² + ι_K}`` and stays exact for any closed convex
``K``, so one code path serves QP and SOCP.  Before ``A⁺`` is formed, ``(A, b)``
is row-equilibrated when ``proj.row_equilibrate`` is on — a positive row
scaling leaves ``{Ax = b}`` and the projection unchanged but conditions the
normal equations (see ``prepare_projection``).  The backward pass
differentiates the fixed point implicitly: ``(I - J_sᵀ) v = Π_affᵀ g`` is
solved either with BiCGSTAB (``dr_bwd='bicgstab'``) or exactly by assembling
``I - J_sᵀ`` in closed form and batched-LU solving it (``dr_bwd='dense'``, see
``_dense_vjp``).  The cotangents are ``J_yᵀ v`` for the anchor ``y`` and
``∂_bF ᵀ v + A⁺ᵀ g`` for ``b``.

Padding rows are pins ``x_dummy = 0`` on unused columns, never ``0 = 0``,
so ``A`` keeps full row rank.  Dummy columns are ``FREE`` with an infinite
box (``var_mask=False``).

Algorithm is inspired by: https://github.com/antonioterpin/pinet
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from nn.batch import PaddedBatch
from nn.cones import ConeOps, project_cone
from nn.precision import projection_dtype

PINV_SVD = 'svd'
PINV_LU = 'lu'
PINV_CHOL = 'chol'

PROJ_N_ITER = 100
PROJ_N_ITER_BWD = 10
PROJ_SIGMA = 0.03
PROJ_OMEGA = 1.95

# Implicit-backward solvers of the DR path ('bicgstab' default keeps every
# existing caller on the current behavior; 'dense' is the assembled exact
# solve of _dense_vjp).
DR_BWD_BICGSTAB = 'bicgstab'
DR_BWD_DENSE = 'dense'
DR_BWD = DR_BWD_BICGSTAB
# Basis-cotangent columns per _jtT_matrix materialization block.
DR_DENSE_CHUNK = 128
# Relative eigenvalue cutoff on MᵀM in the dense adjoint solve (_min_norm_solve).
DR_DENSE_RTOL = 1e-12


def compute_pinv(a_mat, method: str = PINV_LU) -> jnp.ndarray:
    """Compute the batched pseudoinverse ``A+`` of a full-row-rank ``(B, M, N)`` matrix.

    LU and Chol use the normal equations ``A+ = ((AAᵀ)⁻¹A)ᵀ`` solved in
    float64.  SVD uses ``jnp.linalg.pinv``.  Returns ``A+`` of shape
    ``(B, N, M)``.
    """
    if method not in (PINV_SVD, PINV_LU, PINV_CHOL):
        raise ValueError(
            f'pinv_method must be {PINV_SVD!r}, {PINV_LU!r}, or {PINV_CHOL!r}, '
            f'got {method!r}'
        )
    if method == PINV_SVD:
        return jnp.linalg.pinv(a_mat)

    if not jax.config.read('jax_enable_x64'):
        raise ValueError(
            f'pinv_method={method!r} requires jax_enable_x64=True because the '
            'normal equations square the condition number; float64 keeps the '
            'factorization stable. Set jax.config.update("jax_enable_x64", True) '
            'or use pinv_method="svd".'
        )

    a64 = jnp.asarray(a_mat, dtype=jnp.float64)
    aat = a64 @ jnp.transpose(a64, (0, 2, 1))
    if method == PINV_LU:
        w = jax.scipy.linalg.solve(aat, a64)
        return jnp.transpose(w, (0, 2, 1))
    L = jnp.linalg.cholesky(aat)
    w1 = jax.scipy.linalg.solve_triangular(L, a64, lower=True)
    w = jax.scipy.linalg.solve_triangular(L, w1, lower=True, trans='T')
    return jnp.transpose(w, (0, 2, 1))


def _row_scale(a_mat, row_equilibrate: bool):
    """Per-row factors ``(B, M)`` applied to ``(A, b)`` before ``A⁺``.

    ``True``: ``r_i = 1 / ‖A_i:‖_inf`` (empty rows stay 1).  ``False``: ones.
    """
    if not row_equilibrate:
        return jnp.ones(a_mat.shape[:2], dtype=a_mat.dtype)
    row_inf = jnp.max(jnp.abs(a_mat), axis=-1)
    return 1.0 / jnp.where(row_inf == 0.0, jnp.ones_like(row_inf), row_inf)


def prepare_projection(
    batch: PaddedBatch,
    pinv_method: str = PINV_LU,
    *,
    row_equilibrate: bool = True,
):
    """Point-independent projector data: ``(A, A⁺, b)`` and cones.

    ``b`` is taken from ``batch.b`` and is differentiable; ``A⁺`` is treated
    as data.  With x64 enabled the factor is float64 even when the network
    prediction is float32, so Douglas-Rachford never downcasts the
    normal-equation factor.

    ``row_equilibrate=True`` applies ``r_i = 1 / ‖A_i:‖_inf`` to ``(A, b)``.
    ``{Ax = b} = {RAx = Rb}`` for a positive ``R``, so the projection is the
    same map, while the normal-equation matrix ``R A Aᵀ R`` that
    ``compute_pinv`` factorizes loses the ``‖row scales‖²`` inflation of
    ``A Aᵀ``.  Pin rows have inf-norm 1 and stay unscaled.
    """
    dtype = projection_dtype()
    a_raw = jnp.asarray(batch.a_mat, dtype=dtype)
    b_raw = jnp.asarray(batch.b, dtype=dtype)
    r = jax.lax.stop_gradient(_row_scale(a_raw, row_equilibrate))
    a_mat = jax.lax.stop_gradient(a_raw * r[:, :, None])
    b = b_raw * r
    a_pinv = jax.lax.stop_gradient(
        jnp.asarray(compute_pinv(a_mat, pinv_method), dtype=dtype)
    )
    cone_arrays = _cone_arrays(ConeOps.from_batch(batch))
    return a_mat, a_pinv, b, cone_arrays


def _point_from_pred(pred, a_mat):
    """Cast ``pred`` to the projector dtype and check it matches dense ``(B, N)``."""
    y = jnp.asarray(pred, dtype=a_mat.dtype)
    if y.ndim == 3:
        y = y[..., 0]
    if y.shape != a_mat.shape[:1] + a_mat.shape[2:]:
        raise ValueError(
            f'pred shape {tuple(y.shape)} does not match dense (B, N) '
            f'{(a_mat.shape[0], a_mat.shape[2])}'
        )
    return y


# ``ConeOps`` fields that are arrays. The two static ints travel as the
# shapes of the ``cone_slots`` and ``soc_slots`` carriers.
_CONE_ARRAY_FIELDS = ('cone_of', 'var_type', 'cone_pos', 'var_mask', 'lb', 'ub')


def _cone_arrays(cones: ConeOps) -> dict[str, jnp.ndarray]:
    """The pytree of ``ConeOps`` arrays (safe to pass through ``custom_vjp``)."""
    out = {name: getattr(cones, name) for name in _CONE_ARRAY_FIELDS}
    bsz = cones.var_type.shape[0]
    out['cone_slots'] = jnp.zeros((bsz, cones.n_cone_max), dtype=bool)
    out['soc_slots'] = jnp.zeros((bsz, cones.n_soc_max), dtype=bool)
    return out


def _cone_ops(arrays: dict[str, jnp.ndarray]) -> ConeOps:
    """Rebuild ``ConeOps`` from its arrays; the two ints come from the carrier shapes."""
    return ConeOps(
        **{name: arrays[name] for name in _CONE_ARRAY_FIELDS},
        n_cone_max=int(arrays['cone_slots'].shape[1]),
        n_soc_max=int(arrays['soc_slots'].shape[1]),
    )


def _pi_aff(v, a_mat, a_pinv, b):
    """Projection ``v - A⁺(A v - b)`` onto ``{Ax = b}``; ``v`` and ``b`` are ``(B, ·)``."""
    r = jnp.einsum('bmn,bn->bm', a_mat, v) - b
    return v - jnp.einsum('bnm,bm->bn', a_pinv, r)


def _dr_step(s, y, a_mat, a_pinv, b, cones: ConeOps, sigma: float, omega: float):
    """One relaxed Douglas-Rachford step on the governing sequence ``s``."""
    z = _pi_aff(s, a_mat, a_pinv, b)
    t = project_cone((2.0 * z - s + 2.0 * sigma * y) / (1.0 + 2.0 * sigma), cones)
    return s + omega * (t - z)


def _jtT_matrix(vjp_cone, bsz, n, chunk=DR_DENSE_CHUNK):
    """Dense ``(B, N, N)`` matrix of ``Jₜᵀ = Π_K'(w)ᵀ`` at the fixed point.

    Column ``j`` is the VJP applied to the ``j``-th basis cotangent, so the
    kink branches (``relu`` ties, ``‖u‖ = 0``, the SOC boundary) are exactly
    the ones autodiff picks.  Columns are materialized in blocks of
    ``chunk`` stacked basis cotangents to bound the transient; the final
    partial block is zero-padded (a zero cotangent maps to zero).
    """
    chunk = int(chunk)
    if chunk <= 0:
        raise ValueError(f'chunk must be positive, got {chunk}')
    dtype = vjp_cone(jnp.zeros((bsz, n)))[0].dtype
    n_chunks = -(-n // chunk)
    eye = jnp.eye(n_chunks * chunk, n, dtype=dtype)
    out = jnp.zeros((bsz, n_chunks * chunk, n), dtype=dtype)

    def body(mat, i):
        cols = jax.lax.dynamic_slice(eye, (i * chunk, 0), (chunk, n))
        e = jnp.broadcast_to(cols, (bsz, chunk, n))
        block = jax.vmap(lambda u: vjp_cone(u)[0], in_axes=1, out_axes=1)(e)
        return jax.lax.dynamic_update_slice(mat, block, (0, i * chunk, 0)), None

    out, _ = jax.lax.scan(body, out, jnp.arange(n_chunks))
    return out[:, :n, :n]


def _min_norm_solve(m_mat, rhs, rtol: float = DR_DENSE_RTOL):
    """Minimum-norm solution of the batched ``M v = rhs``.

    With ``MᵀM = V Λ Vᵀ``, ``v = V Λ⁺ Vᵀ Mᵀ rhs``, dropping eigenvalues below
    ``rtol`` times the largest. That is the exact solve when ``M`` is
    nonsingular and the minimum-norm solution when it is singular along the
    drift of an infeasible problem. ``eigh`` of the Gram matrix replaces an
    SVD of ``M`` because batched GPU SVD is ~150x slower here (141 ms against
    0.8 ms for ``(64, 73, 73)`` on an H200). Squaring puts the numerically
    null eigenvalues at ~eps·λ_max, so ``rtol`` sits well above that (1e-12,
    i.e. singular values below 1e-6 of the largest) and well below the
    smallest eigenvalue of a feasible ``M`` (σ ≳ 0.05).
    """
    gram = jnp.swapaxes(m_mat, 1, 2) @ m_mat
    lam, vecs = jnp.linalg.eigh(gram)
    keep = lam > rtol * lam[:, -1:]
    inv = jnp.where(keep, 1.0 / jnp.where(keep, lam, 1.0), 0.0)
    mt_rhs = jnp.einsum('bnm,bn->bm', m_mat, rhs)
    return jnp.einsum('bij,bj->bi', vecs, inv * jnp.einsum('bji,bj->bi', vecs, mt_rhs))


def _dense_vjp(
    s, y, a_mat, a_pinv, b, cones: ConeOps, g, *, sigma: float, omega: float,
    chunk=DR_DENSE_CHUNK,
):
    """Exact VJP of the DR fixed point in ``(y, b)``: assemble ``M = I − Jₛᵀ`` and LU-solve.

    At the fixed point ``s*`` (``z = Π_aff(s*)``, ``w = (2z − s* + 2σy)/(1+2σ)``,
    ``t = Π_K(w)``) the DR step ``F(s) = s + ω(t − z)`` has, with the symmetric
    projector ``P = I − A⁺A`` of ``Π_aff`` and ``Jₜ = Π_K'(w)``::

        Jₛ = I + ω( Jₜ (2P − I)/(1+2σ) − P )
        ⟹  I − Jₛᵀ = ω/(1+2σ) · [ (1+2σ) P − (2P − I) Jₜᵀ ]  =: M

    The returned point is ``Π_aff(s*)``, whose VJP is ``P g``, so the adjoint
    iterate is ``v = M⁻¹ P g`` and the cotangent in ``y`` (only ``w`` sees
    ``y``, through ``∂w/∂y = 2σ/(1+2σ)``) is::

        g_y = ω · 2σ/(1+2σ) · Jₜᵀ v

    ``b`` enters through ``z`` (``∂z/∂b = A⁺``, so ``∂w/∂b = 2A⁺/(1+2σ)``)
    and directly through the returned ``Π_aff(s*)``.  With
    ``∂F/∂b = ω (2 Jₜ/(1+2σ) − I) A⁺``::

        g_b = A⁺ᵀ ( g + ω (2/(1+2σ) Jₜᵀ v − v) )

    ``Jₜᵀ`` comes from the VJP of ``project_cone`` itself, so every kink
    branch is autodiff-exact.  ``(2P − I) Jₜᵀ`` is built per batch:

    - QP-only pads (``Jₜᵀ`` diagonal): a column scaling by ``diag(Jₜᵀ)``.
    - SOC pads: ``(2P − I) Jₜᵀ = Jₜᵀ − 2 A⁺ (A Jₜᵀ)``, where ``A Jₜᵀ`` is the
      forward-mode JVP of ``project_cone`` applied to the rows of ``A``
      (``Jₜ`` is symmetric — ``Π_K`` is a projection), computed with one
      row-vmapped JVP, no packed-index machinery.

    When the problem is feasible, ``M`` is well conditioned (measured
    ``|eig| ∈ [0.09, 1.8]`` on the small problem families). When the
    problem is infeasible, DR has no fixed point: ``s_k ≈ u + k d``
    drifts along the gap vector ``d``, and ``M`` is exactly singular along it
    (singular values ~1e-17 and below). The system stays consistent: ``d`` is
    normal to the affine set, so ``P d = 0`` and ``dᵀ (P g) = 0``. The shadow
    ``Π_aff(s_k)`` still converges, and the minimum-norm solve
    (``_min_norm_solve``) matches autodiff through the unrolled iterations
    on such instances (``tests/test_project.py``). On a nonsingular
    ``M`` it is the exact solve.
    """
    bsz, n = s.shape
    eye = jnp.eye(n, dtype=s.dtype)
    z = _pi_aff(s, a_mat, a_pinv, b)
    w = (2.0 * z - s + 2.0 * sigma * y) / (1.0 + 2.0 * sigma)
    _, vjp_cone = jax.vjp(lambda ww: project_cone(ww, cones), w)

    p_mat = eye - jnp.einsum('bnm,bmp->bnp', a_pinv, a_mat)
    rhs = g - jnp.einsum('bnm,bm->bn', a_pinv, jnp.einsum('bmn,bn->bm', a_mat, g))

    jtT = _jtT_matrix(vjp_cone, bsz, n, chunk)
    if cones.n_soc_max == 0:
        # Diagonal Jₜᵀ: (2P − I) Jₜᵀ scales the columns of (2P − I).
        prod = (2.0 * p_mat - eye) * jnp.diagonal(jtT, axis1=-2, axis2=-1)[:, None, :]
    else:
        def _jvp_row(t_row):
            return jax.jvp(lambda ww: project_cone(ww, cones), (w,), (t_row,))[1]

        # a_jtT[b, m] = Jₜ · A[b, m, :]ᵀ, i.e. row m of A Jₜᵀ.
        a_jtT = jax.vmap(_jvp_row, in_axes=1, out_axes=1)(a_mat)
        prod = jtT - 2.0 * jnp.einsum('bnm,bmk->bnk', a_pinv, a_jtT)

    m_mat = omega * ((1.0 + 2.0 * sigma) * p_mat - prod) / (1.0 + 2.0 * sigma)
    v = _min_norm_solve(m_mat, rhs)
    jt_v = vjp_cone(v)[0]
    g_y = omega * 2.0 * sigma / (1.0 + 2.0 * sigma) * jt_v
    g_b = jnp.einsum(
        'bnm,bn->bm', a_pinv, g + omega * (2.0 / (1.0 + 2.0 * sigma) * jt_v - v),
    )
    return g_y, g_b


def make_dr_projector(
    *,
    n_iter: int = PROJ_N_ITER,
    n_iter_bwd: int = PROJ_N_ITER_BWD,
    sigma: float = PROJ_SIGMA,
    omega: float = PROJ_OMEGA,
    pinv_method: str = PINV_LU,
    dr_bwd: str = DR_BWD,
    row_equilibrate: bool = True,
):
    """Build ``project(pred, batch) -> (B, N)`` with fixed DR settings.

    ``n_iter`` forward steps from ``s = 0``; the backward pass solves the
    implicit fixed-point equation and returns cotangents for the anchor
    ``pred`` and for ``batch.b``.  ``dr_bwd`` selects its solver:
    ``'bicgstab'`` runs at most ``n_iter_bwd`` BiCGSTAB iterations,
    ``'dense'`` assembles ``I − Jₛᵀ`` in closed form and batched-LU solves
    it exactly (``n_iter_bwd`` then ignored; see ``_dense_vjp``).  ``A⁺`` is
    computed from ``batch.a_mat`` with ``pinv_method`` and treated as data.
    Pass ``factors=prepare_projection(batch, row_equilibrate=...)`` to reuse
    one factor across several calls on the same batch.  The iteration runs
    in ``projection_dtype()``, independent of ``pred``'s dtype.
    """
    if n_iter <= 0:
        raise ValueError(f'n_iter must be positive, got {n_iter}')
    if n_iter_bwd <= 0:
        raise ValueError(f'n_iter_bwd must be positive, got {n_iter_bwd}')
    if dr_bwd not in (DR_BWD_BICGSTAB, DR_BWD_DENSE):
        raise ValueError(
            f'dr_bwd must be one of {DR_BWD_BICGSTAB!r}, {DR_BWD_DENSE!r}, '
            f'got {dr_bwd!r}'
        )

    def _run(y, a_mat, a_pinv, b, cones):
        def body(s, _):
            return _dr_step(s, y, a_mat, a_pinv, b, cones, sigma, omega), None

        s, _ = jax.lax.scan(body, jnp.zeros_like(y), None, length=n_iter)
        return s

    @jax.custom_vjp
    def _dr_fixed_point(y, a_mat, a_pinv, b, cone_arrays):
        cones = _cone_ops(cone_arrays)
        return _pi_aff(_run(y, a_mat, a_pinv, b, cones), a_mat, a_pinv, b)

    def _fwd(y, a_mat, a_pinv, b, cone_arrays):
        cones = _cone_ops(cone_arrays)
        s = _run(y, a_mat, a_pinv, b, cones)
        x = _pi_aff(s, a_mat, a_pinv, b)
        return x, (s, y, a_mat, a_pinv, b, cone_arrays)

    def _bwd(res, g):
        s, y, a_mat, a_pinv, b, cone_arrays = res
        cones = _cone_ops(cone_arrays)
        if dr_bwd == DR_BWD_DENSE:
            g_y, g_b = _dense_vjp(s, y, a_mat, a_pinv, b, cones, g, sigma=sigma, omega=omega)
            return g_y, None, None, g_b, None
        _, vjp_s = jax.vjp(
            lambda ss: _dr_step(ss, y, a_mat, a_pinv, b, cones, sigma, omega), s
        )
        _, vjp_yb = jax.vjp(
            lambda yy, bb: _dr_step(s, yy, a_mat, a_pinv, bb, cones, sigma, omega), y, b
        )
        _, vjp_final = jax.vjp(lambda ss, bb: _pi_aff(ss, a_mat, a_pinv, bb), s, b)
        rhs, g_b_direct = vjp_final(g)
        # Solve (I - J_sᵀ) v = rhs, the adjoint of the fixed point s = step(s, y, b).
        v, _ = jax.scipy.sparse.linalg.bicgstab(
            lambda u: u - vjp_s(u)[0], rhs, maxiter=n_iter_bwd
        )
        g_y, g_b = vjp_yb(v)
        # Zero cotangents for the data inputs (a_mat, a_pinv, cone arrays).
        return g_y, None, None, g_b + g_b_direct, None

    _dr_fixed_point.defvjp(_fwd, _bwd)

    def project(pred, batch: PaddedBatch, factors=None) -> jnp.ndarray:
        """Project ``pred`` ``(B, N)`` onto ``{Ax = b} ∩ K ∩ box`` of ``batch``.

        ``factors`` is the 4-tuple from ``prepare_projection`` (optional).
        """
        if factors is None:
            factors = prepare_projection(
                batch, pinv_method, row_equilibrate=row_equilibrate
            )
        a_mat, a_pinv, b, cone_arrays = factors
        y = _point_from_pred(pred, a_mat)
        return _dr_fixed_point(y, a_mat, a_pinv, b, cone_arrays)

    project.pinv_method = pinv_method
    project.row_equilibrate = row_equilibrate
    return project
