"""Hydra helpers for ``training.train``."""
from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from datagen.h5io import resolve_dataset_path
from nn.precision import configure_precision

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'
METHOD = 'proposed'


def datasets_root_from_cfg(cfg) -> Path:
    root = cfg.get('datasets_root') if cfg is not None else None
    if root is None:
        return Path('datasets')
    return Path(str(root)).expanduser()


def apply_dataset_paths(cfg) -> None:
    """Join a relative ``data.dataset`` onto ``datasets_root``."""
    data = cfg.get('data') if cfg is not None else None
    if data is None or not data.get('dataset'):
        return
    data.dataset = str(resolve_dataset_path(data.dataset, datasets_root_from_cfg(cfg)))


def apply_precision(cfg) -> None:
    configure_precision(mixed=bool(cfg.get('mixed_precision', False)))


def dataset_family_variant(dataset: str, datasets_root: Path) -> tuple[str, str]:
    """``family, variant`` from ``<root>/<family>/<variant>/data_train.h5``."""
    path = Path(dataset).expanduser().resolve()
    root = datasets_root.expanduser().resolve()
    try:
        rel = path.parent.relative_to(root)
    except ValueError:
        rel = Path(path.parent.name)
    parts = rel.parts
    if len(parts) < 2:
        raise ValueError(
            f'dataset {dataset} is not <datasets_root>/<family>/<variant>/data_*.h5'
        )
    return parts[-2], parts[-1]


def checkpoint_dir(cfg) -> Path:
    family, variant = dataset_family_variant(cfg.data.dataset, datasets_root_from_cfg(cfg))
    seed = int(cfg.data.seed)
    results = Path(str(cfg.run.results_dir)).expanduser()
    return results / METHOD / family / variant / f'seed_{seed}' / 'models' / 'last'


def seed_results_dir(cfg) -> Path:
    """``results/proposed/<family>/<variant>/seed_<s>``, parent of the checkpoint."""
    return checkpoint_dir(cfg).parent.parent


def test_batch_sizes(cfg, n_instances: int) -> list[int]:
    """Timed-test batch sizes from ``test.batch_sizes``, each clipped to ``n_instances``.

    A single int is accepted as well as a list. Default ``[1]``. Duplicates
    after clipping are dropped, preserving order.
    """
    if n_instances < 1:
        raise ValueError(f'n_instances must be >= 1, got {n_instances}')
    test_cfg = None if cfg is None else cfg.get('test')
    raw = [1] if test_cfg is None else test_cfg.get('batch_sizes', [1])
    if raw is None:
        raw = [1]
    if OmegaConf.is_config(raw):
        values = OmegaConf.to_container(raw, resolve=True)
        values = list(values) if isinstance(values, (list, tuple)) else [values]
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        values = [raw]
    if not values:
        raise ValueError('test.batch_sizes must be a non-empty list')
    out: list[int] = []
    seen: set[int] = set()
    for item in values:
        size = int(item)
        if size < 1:
            raise ValueError(f'test.batch_sizes entries must be >= 1, got {size}')
        size = min(size, n_instances)
        if size not in seen:
            seen.add(size)
            out.append(size)
    return out


def checkpoint_sidecar(cfg, layout) -> dict:
    """JSON written next to the parameters. Stage sizes come from the data."""
    arch = OmegaConf.to_container(cfg.arch, resolve=True)
    arch.update({'stage_dim': int(layout.stage_dim), 'global_dim': int(layout.global_dim),
                 'n_s': int(layout.n_s)})
    return {
        'arch': arch,
        'layout': layout._asdict(),
        'loss': OmegaConf.to_container(cfg.loss, resolve=True),
        'proj': OmegaConf.to_container(cfg.proj, resolve=True),
        'data': OmegaConf.to_container(cfg.data, resolve=True),
        'optim': OmegaConf.to_container(cfg.optim, resolve=True),
        **{key: OmegaConf.to_container(cfg[key], resolve=True)
           for key in ('pos_offset', 'consistency') if cfg.get(key) is not None},
        'val': OmegaConf.to_container(cfg.val, resolve=True) if cfg.get('val') is not None else None,
        'method': METHOD,
        'mixed_precision': bool(cfg.get('mixed_precision', False)),
    }
