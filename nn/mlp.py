"""Shared linear maps and MLPs (dtype follows ``nn.precision``)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from nn.precision import default_float_dtype


def _linear(
    in_features: int,
    out_features: int,
    rngs: nnx.Rngs,
    *,
    use_bias: bool = True,
    kernel_init=None,
) -> nnx.Linear:
    """``nnx.Linear`` whose parameter dtype follows ``default_float_dtype``."""
    kwargs = {} if kernel_init is None else {'kernel_init': kernel_init}
    return nnx.Linear(
        in_features,
        out_features,
        use_bias=use_bias,
        param_dtype=default_float_dtype(),
        rngs=rngs,
        **kwargs,
    )


class MLP(nnx.Module):
    """ReLU MLP; ``plain_last=True`` skips activation on the last layer."""

    def __init__(self, widths, *, rngs: nnx.Rngs, plain_last: bool = True) -> None:
        self.plain_last = plain_last
        self.linears = nnx.List(
            [_linear(w_in, w_out, rngs) for w_in, w_out in zip(widths[:-1], widths[1:])]
        )

    def __call__(self, x) -> jnp.ndarray:
        n = len(self.linears)
        for i, linear in enumerate(self.linears):
            x = linear(x)
            extra = (i < n - 1) or (not self.plain_last)
            if extra:
                x = jax.nn.relu(x) # may try different activation functions, e.g leaky relu, Gelu
        return x


class HomogeneousMLP(nnx.Module):
    """Bias-free ReLU MLP: positively 1-homogeneous in its input.

    ``out_var_scale`` is the ``variance_scaling`` scale of the last layer
    (variance ``out_var_scale / fan_in``).  The layers are used as residual
    updates, so a small last layer keeps the unrolled iteration close to the
    identity at initialization without the dead-gradient problem of an
    exactly-zero initialization.

    F2 feeds ``A'x / sqrt(n)``, ``A'^T lam / sqrt(n)``, and ``P'x`` divided
    by the mean row L1 of ``P'``, so the operator channel does not grow
    with ``n``.  Callers with ``L`` residual
    steps should pass about ``0.1 / L``: ``out_var_scale=0.1`` with ``L=8``
    leaves the identity regime.
    """

    def __init__(self, widths, *, rngs: nnx.Rngs, out_var_scale: float = 0.01) -> None:
        n_layers = len(widths) - 1
        linears = []
        for i, (w_in, w_out) in enumerate(zip(widths[:-1], widths[1:])):
            if i == n_layers - 1:
                init = nnx.initializers.variance_scaling(
                    out_var_scale, 'fan_in', 'truncated_normal'
                )
            else:
                # init = nnx.initializers.he_normal()
                init = nnx.initializers.variance_scaling(
                    0.2, 'fan_in', 'truncated_normal') #TODO: remember to mention this in the paper. This is important to stability and convergence speed.
            linears.append(_linear(w_in, w_out, rngs, use_bias=False, kernel_init=init))
        self.linears = nnx.List(linears)

    def __call__(self, x) -> jnp.ndarray:
        n = len(self.linears)
        for i, linear in enumerate(self.linears):
            x = linear(x)
            if i < n - 1:
                x = jax.nn.relu(x)
        return x
