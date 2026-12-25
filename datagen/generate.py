"""Generate continuous multi-period QP and SOCP datasets with Gurobi labels.

Hydra entry is ``configs/problem/generate.yaml``. One run writes one split:

    module load gurobi/13.0.2
    python -m datagen.generate split=train num=32
    python -m datagen.generate split=val num=8
    python -m datagen.generate split=test num=8
    python -m datagen.generate split=train label_train=true num=32
    python -m datagen.generate problem=multiperiod/tiny_qp split=test num=8

The stage template (matrices, cones, box) is drawn once from
``seed`` and stored once in the file. Each instance draws its horizon ``T``,
``x_0``, ``q``, and right-hand sides (see ``datagen.problems``). The same
``seed`` therefore gives every split the same template. The per-instance
stream is offset by ``2**28`` for train, ``2**29`` for val, and ``2**30`` for
test, so no split replays another split or the template draws.

``split=val`` and ``split=test`` always solve and store labels.
``split=train`` solves only when ``label_train=true``. The file attribute
``solver`` is ``none`` when the split is unlabeled. Only ``OPTIMAL`` Gurobi
solves are kept. An instance whose solve
hits the time limit, or ends in another non-optimal status, is dropped and a new
one is drawn, up to ``max_iter``. The drop counts are logged, split by cause.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from datagen.families import get_family
from datagen.h5io import (
    SPLITS,
    append_instances,
    clear_data_file,
    create_data_file,
    data_path,
    n_instances,
    path_component,
)
from datagen.problems import assemble, check_feasible, sample_instance, sample_template

_CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'
# No split has offset 0: the template is drawn from the plain ``seed``.
_SPLIT_SEED_OFFSET = {'train': 2 ** 28, 'val': 2 ** 29, 'test': 2 ** 30}


def _say(msg, *args, warning=False):
    text = msg % args if args else msg
    if warning:
        text = f'warning: {text}'
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'{stamp}  {text}', flush=True)


def split_rng_seed(seed, split) -> int:
    """Instance seed: ``seed`` plus ``2**28`` (train), ``2**29`` (val), or ``2**30`` (test).

    The template uses ``seed`` itself, so all four streams are different.
    """
    split = str(split)
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}, got {split!r}')
    return (int(seed) + _SPLIT_SEED_OFFSET[split]) % (2 ** 32)


def wants_labels(cfg: DictConfig) -> bool:
    """Val and test are always labeled. Train is labeled only when ``label_train`` is true."""
    split = str(cfg.split)
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}, got {split!r}')
    if split in ('val', 'test'):
        return True
    return bool(cfg.label_train)


def problem_id(problem) -> str:
    family = path_component(str(problem.family), what='family')
    variant = path_component(str(problem.variant), what='variant')
    return f'{family}/{variant}'


class LabelError(RuntimeError):
    """A solved label failed our own feasibility check."""


def _label(template, inst, gurobi_cfg, attempt):
    """Solve one instance and return it with the label keys added."""
    from datagen.gurobi import solve

    assembled = assemble(template, inst)
    res = solve(
        assembled, time_limit=float(gurobi_cfg.time_limit),
        seed=attempt, threads=int(gurobi_cfg.threads),
    )
    check = check_feasible(assembled, res['x'], tol=float(gurobi_cfg.feas_tol))
    if not check['ok']:
        raise LabelError(f'label violates constraints: {check}')
    return {
        **inst, 'x_solution': res['x'], 'obj_solution': res['obj'],
        'status': res['status'], 'solve_time': res['solve_time'],
    }


def run_generate(cfg: DictConfig) -> int:
    """Sample ``cfg.num`` instances into ``data_{split}.h5``. Return how many were written."""
    split = str(cfg.split)
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}, got {split!r}')
    get_family(str(cfg.problem.family))  # fail on an unknown family before touching any file
    labeled = wants_labels(cfg)
    if labeled and str(cfg.solver).lower() != 'gurobi':
        raise ValueError(f'labels need solver=gurobi, got {cfg.solver!r}')
    write_every = int(cfg.write_every)
    if write_every < 1:
        raise ValueError(f'write_every must be >= 1, got {write_every}')
    num = int(cfg.num)
    max_iter = int(cfg.max_iter)
    if num < 1 or max_iter < 1:
        raise ValueError(f'num and max_iter must be >= 1, got {num}, {max_iter}')

    root = Path(str(cfg.root)).expanduser()
    os.makedirs(root, exist_ok=True)
    clear_data_file(root, split)
    OmegaConf.save(cfg, root / 'config.yaml')

    # The template follows the Hydra seed. Only the instances use the
    # split-offset stream, so train, val, and test keep the same template.
    template = sample_template(cfg.problem, np.random.RandomState(int(cfg.seed) % (2 ** 32)))
    rng = np.random.RandomState(split_rng_seed(cfg.seed, split))
    h5_path = data_path(root, split)
    name = problem_id(cfg.problem)
    _say(
        'generating %d %s %s %s instances -> %s (seed=%d)',
        num, 'labeled' if labeled else 'unlabeled', split, name, h5_path, int(cfg.seed),
    )

    buffer = []
    success = 0
    dropped = {'time_limit': 0, 'other_status': 0, 'bad_label': 0}
    attempt = 0
    t_start = time.perf_counter()
    f = create_data_file(
        h5_path, template, problem=name, seed=int(cfg.seed),
        solver=str(cfg.solver) if labeled else 'none', labeled=labeled, split=split,
    )
    try:
        for attempt in range(1, max_iter + 1):
            inst = sample_instance(template, rng)
            inst.pop('x_ref')
            if labeled:
                from datagen.gurobi import GurobiSolveError
                try:
                    inst = _label(template, inst, cfg.gurobi, attempt)
                except GurobiSolveError as exc:
                    key = 'time_limit' if exc.is_time_limit else 'other_status'
                    dropped[key] += 1
                    _say('dropped an instance (T=%d): %s', inst['T'], exc, warning=True)
                    continue
                except LabelError as exc:
                    dropped['bad_label'] += 1
                    _say('dropped an instance (T=%d): %s', inst['T'], exc, warning=True)
                    continue
            buffer.append(inst)
            success += 1
            if len(buffer) >= write_every:
                append_instances(f, buffer)
                buffer = []
            if success % int(cfg.log_every) == 0:
                _say('%d/%d written (attempts=%d)', success, num, attempt)
            if success >= num:
                break
        else:
            _say(
                'hit max_iter=%d with only %d/%d successes', max_iter, success, num,
                warning=True,
            )
        if buffer:
            append_instances(f, buffer)
        written = n_instances(f)
        if written != success:
            raise RuntimeError(
                f'{h5_path.name} has {written} instances but generation succeeded on {success}'
            )
        if success:
            _say('wrote %s (%d instances)', h5_path, written)
    finally:
        f.close()

    elapsed = time.perf_counter() - t_start
    _say(
        'done: %d %s instances in %.1fs | attempts=%d dropped: time_limit=%d '
        'other_status=%d bad_label=%d | root=%s',
        success, split, elapsed, attempt, dropped['time_limit'], dropped['other_status'],
        dropped['bad_label'], root,
    )
    return success


@hydra.main(config_path=str(_CONFIG_DIR), config_name='problem/generate')
def main(cfg: DictConfig):
    run_generate(cfg)


if __name__ == '__main__':
    main()
