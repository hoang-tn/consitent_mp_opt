"""Compute vs projection dtypes.

This module owns ``jax_enable_x64``: importing it (directly or through any
``nn`` module) turns x64 on so the Douglas-Rachford projector can factor
``AAᵀ`` in float64.  ``configure_precision(mixed=True)`` (the
``mixed_precision`` config flag) then builds the network in float32 and
upcasts only at the projection boundary.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

jax.config.update('jax_enable_x64', True)

_mixed = False


def _x64_float() -> DTypeLike:
    """Float64 when x64 is on (always, once this module is imported)."""
    return jnp.float64 if jax.config.read('jax_enable_x64') else jnp.float32


def configure_precision(*, mixed: bool) -> None:
    """Select network precision: float32 iff ``mixed``, else float64.

    Call before building models or tracing: the dtype helpers are read at
    construction / trace time, and ``_mixed`` is not part of JAX's jit
    cache key, so changing it mid-session also needs ``jax.clear_caches()``.
    ``nn.checkpoint.load_model`` calls this with the sidecar's
    ``mixed_precision`` before rebuilding the model.
    """
    global _mixed
    jax.config.update('jax_enable_x64', True)
    _mixed = bool(mixed)


def default_float_dtype() -> DTypeLike:
    """Network / PD-layer compute dtype."""
    if _mixed:
        return jnp.float32
    return _x64_float()


def projection_dtype() -> DTypeLike:
    """Projector dtype: float64 whenever x64 is enabled."""
    return _x64_float()
