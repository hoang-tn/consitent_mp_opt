"""Save and load a ``StageTransformer`` with Orbax.

Checkpoints live at ``results/proposed/<family>/<variant>/seed_<s>/models/last/``::

    config.json
    params/
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import orbax.checkpoint as ocp
from flax import nnx

from nn.precision import configure_precision
from nn.stage import StageTransformer

PARAMS_DIRNAME = 'params'
CONFIG_FILENAME = 'config.json'
ARCH_KEYS = ('hid', 'num_heads', 'num_layers', 'stage_dim', 'global_dim', 'n_s')


def _resolve(ckpt_dir: str | Path) -> Path:
    return Path(ckpt_dir).expanduser().resolve()


def save_model(ckpt_dir: str | Path, model: nnx.Module, config: dict[str, Any]) -> Path:
    """Write ``config.json`` and the parameter pytree. Overwrites an existing tree."""
    ckpt_dir = _resolve(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arch = config.get('arch', {})
    missing = [key for key in ARCH_KEYS if key not in arch]
    if missing:
        raise ValueError(f'config["arch"] missing keys {missing}')
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(config, indent=2, default=str))
    _, state = nnx.split(model)
    with ocp.StandardCheckpointer() as checkpointer:
        checkpointer.save(ckpt_dir / PARAMS_DIRNAME, nnx.to_pure_dict(state), force=True)
    return ckpt_dir


def load_config(ckpt_dir: str | Path) -> dict[str, Any]:
    path = _resolve(ckpt_dir) / CONFIG_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f'no checkpoint config at {path}')
    return json.loads(path.read_text())


def load_model(ckpt_dir: str | Path) -> tuple[StageTransformer, dict]:
    """Rebuild the module from the sidecar and restore its parameters."""
    ckpt_dir = _resolve(ckpt_dir)
    config = load_config(ckpt_dir)
    configure_precision(mixed=bool(config.get('mixed_precision', False)))
    arch = config.get('arch')
    if not isinstance(arch, dict):
        raise ValueError(f'{ckpt_dir / CONFIG_FILENAME} has no "arch" object')
    missing = [key for key in ARCH_KEYS if key not in arch]
    if missing:
        raise ValueError(f'config["arch"] missing keys {missing}')
    params_dir = ckpt_dir / PARAMS_DIRNAME
    if not params_dir.exists():
        raise FileNotFoundError(f'no parameter checkpoint at {params_dir}')

    def _build():
        return StageTransformer(
            stage_dim=int(arch['stage_dim']),
            global_dim=int(arch['global_dim']),
            n_s=int(arch['n_s']),
            hid=int(arch['hid']),
            num_heads=int(arch['num_heads']),
            num_layers=int(arch['num_layers']),
            rngs=nnx.Rngs(0),
        )

    abstract = nnx.eval_shape(_build)
    graphdef, abstract_state = nnx.split(abstract)
    # Restore onto the current device instead of requiring the topology used
    # when saving (for example, a GPU checkpoint opened in a CPU notebook).
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    target = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding),
        nnx.to_pure_dict(abstract_state),
    )
    with ocp.StandardCheckpointer() as checkpointer:
        restored = checkpointer.restore(params_dir, target=target)
    nnx.replace_by_pure_dict(abstract_state, restored)
    return nnx.merge(graphdef, abstract_state), config
