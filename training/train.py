"""Train the stage transformer on one continuous multi-period family.

    python -m training.train
    python -m training.train data.dataset=multiperiod/tiny_qp/data_train.h5
    python -m training.train optim.steps=5 proj.n_iter=20
    python -m training.train --config-name train/socp data.dataset=multiperiod/tiny_socp/data_train.h5

Self-supervised: the loss never reads the Gurobi labels. The network reads
the stage tokens and predicts a solution inside the box. Douglas-Rachford
projects it onto the feasible set, and the loss is the projected objective
plus a prox and a violation penalty (``nn.loss``).

After training, the labeled test split is timed (network, DR, speedup
against Gurobi) and compared with the labels: gap, feasible fraction, and
violations. ``test.batch_sizes`` (default ``[1]``) runs the timed test once
per size; each writes under ``testing/test/``.

During training, ``val.every`` steps also score a fixed prefix of the labeled
sibling ``data_val.h5``. The relative gap and feasible fraction are appended
to ``validation/metrics.jsonl``. Timing stays at the end. ``val.every: 0``, or
a missing val file, skips the check.

Two options, both off by default, aim at horizons longer than the training ones:
``pos_offset.max`` shifts the stage indices of each instance at random, and
``consistency.weight`` adds a loss that ties the solution of a random tail of
the horizon to the tail of the full solution (``nn.chunk``), either projected
or raw (``consistency.target``). ``consistency.chunk_loss_weight`` also trains on
that tail as a problem of its own, with the same loss as the full horizon.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import hydra
import jax
import numpy as np
from flax import nnx
from omegaconf import DictConfig

from datagen.h5io import data_test_path, data_val_path, load_instances
from datagen.problems import TEMPLATE_KEYS
from nn.batch import MPData
from nn.checkpoint import save_model
from nn.chunk import horizon_table
from nn.stage import StageTransformer, fit_input_stats
from training.config import (
    CONFIG_DIR,
    apply_dataset_paths,
    apply_precision,
    checkpoint_dir,
    checkpoint_sidecar,
    seed_results_dir,
    test_batch_sizes,
)
from training.loop import (
    evaluate,
    make_loss_fn,
    make_optimizer,
    make_project_fn,
    make_test_quality_fn,
    make_timed_forward,
    make_train_step,
    validate,
)
from training.results import (
    append_jsonl,
    print_timed_test_metrics,
    print_val_metrics,
    save_variant_test_metrics,
)



def load_split(path: Path):
    """``(template, instances)`` of one HDF5 file."""
    if not path.is_file():
        raise FileNotFoundError(
            f'no dataset at {path}. Generate one with python -m datagen.generate'
        )
    with h5py.File(path, 'r') as f:
        template, items = load_instances(f)
    if not items:
        raise ValueError(f'{path} has no instances')
    return template, items


def check_same_template(a, b, what: str) -> None:
    """Train and test must share the stage template the network was trained on."""
    for key in TEMPLATE_KEYS:
        if not np.array_equal(np.asarray(a[key]), np.asarray(b[key])):
            raise ValueError(f'{what}: template entry {key!r} differs from the training data')


class ValidationSplit(NamedTuple):
    """Fixed labeled prefix scored during training."""

    data: MPData
    every: int
    batch_size: int
    path: Path


def load_validation(cfg, train_template) -> ValidationSplit | None:
    """The labeled val split, or ``None`` when the check is off or the file is absent.

    ``val.every: 0`` turns it off. A missing ``data_val.h5`` prints a line and
    returns ``None``. An unlabeled file, or a template that differs from
    training, raises. ``val.num: 0`` keeps every instance; otherwise the first
    ``val.num``, in file order.
    """
    val_cfg = None if cfg is None else cfg.get('val')
    every = 0 if val_cfg is None else int(val_cfg.get('every', 0))
    if every < 0:
        raise ValueError(f'val.every must be >= 0, got {every}')
    if every == 0:
        return None
    num = int(val_cfg.get('num', 0))
    batch_size = int(val_cfg.get('batch_size', 1))
    if num < 0:
        raise ValueError(f'val.num must be >= 0, got {num}')
    if batch_size < 1:
        raise ValueError(f'val.batch_size must be >= 1, got {batch_size}')
    path = data_val_path(cfg.data.dataset)
    if not path.is_file():
        print(
            f'no validation file at {path}; skipping the check. '
            f'Generate one with python -m datagen.generate split=val',
            flush=True,
        )
        return None
    template, items = load_split(path)
    check_same_template(train_template, template, str(path))
    if not all(bool(item.get('has_label')) for item in items):
        raise ValueError(f'{path} has no solver labels. Generate it with split=val.')
    if num:
        items = items[:num]
    if not items:
        raise ValueError(f'{path} has no instances')
    return ValidationSplit(MPData(template, items), every, batch_size, path)


def _val_due(step: int, steps: int, every: int) -> bool:
    """True on the first step, the last step, and every ``every`` steps."""
    return step == 1 or step == steps or step % every == 0


def build_model(cfg, layout, seed: int) -> StageTransformer:
    return StageTransformer(
        stage_dim=layout.stage_dim,
        global_dim=layout.global_dim,
        n_s=layout.n_s,
        hid=int(cfg.arch.hid),
        num_heads=int(cfg.arch.num_heads),
        num_layers=int(cfg.arch.num_layers),
        rngs=nnx.Rngs(seed),
    )


def chunks(data: MPData, batch_size: int):
    """Every instance, in order, including a short final batch."""
    for start in range(0, len(data), batch_size):
        yield data.batch(np.arange(start, min(start + batch_size, len(data))))


def minibatches(data: MPData, batch_size: int, rng):
    """Fixed-size shuffled minibatches. The remainder of an epoch is dropped."""
    num = len(data)
    if num < batch_size:
        raise ValueError(f'batch_size={batch_size} is larger than the dataset ({num} instances)')
    order = rng.permutation(num)
    for start in range(0, num - batch_size + 1, batch_size):
        yield data.batch(order[start:start + batch_size])


class HorizonDraws:
    """Random stage offsets and chunk starts of each training step.

    They have their own stream, so the minibatches do not depend on these options.
    """

    def __init__(self, cfg):
        pos, cons = cfg.get('pos_offset') or {}, cfg.get('consistency') or {}
        self.max_offset = int(pos.get('max', 0))
        self.weight = float(cons.get('weight', 0.0))
        self.start_step = int(cons.get('start_step', 0))
        self.min_chunk = int(cons.get('min_chunk', 1))
        self.target = str(cons.get('target', 'projected'))
        self.chunk_weight = float(cons.get('chunk_loss_weight', 0.0))
        if min(self.max_offset, self.weight, self.chunk_weight) < 0 or self.min_chunk < 1:
            raise ValueError(
                'need pos_offset.max, consistency.weight, and consistency.chunk_loss_weight >= 0, '
                f'and consistency.min_chunk >= 1, got {self.max_offset}, {self.weight}, '
                f'{self.chunk_weight}, {self.min_chunk}'
            )
        self.rng = np.random.RandomState(int(cfg.data.seed) + 2)

    @property
    def uses_chunks(self) -> bool:
        return self.weight > 0.0 or self.chunk_weight > 0.0

    def consistency_on(self, step: int) -> bool:
        return self.uses_chunks and step > self.start_step

    def __call__(self, step: int, T) -> dict:
        """Draws for a batch with horizons ``T``. Empty when both options are off."""
        T = np.asarray(T)
        out = {}
        if self.max_offset:
            out['offset'] = self.rng.randint(0, self.max_offset + 1, size=T.shape)
        if self.consistency_on(step):
            # Uniform on 1..T - min_chunk; 0 (no chunk) when the horizon is too short.
            last = np.maximum(T - self.min_chunk, 0)
            out['start'] = np.where(last > 0, self.rng.randint(0, np.maximum(last, 1)) + 1, 0)
            if self.max_offset:
                out['chunk_offset'] = self.rng.randint(0, self.max_offset + 1, size=T.shape)
        return out


def run_train(cfg: DictConfig) -> StageTransformer:
    """Train, save the checkpoint (``run.save``), run the timed test, and return the model."""
    apply_precision(cfg)
    apply_dataset_paths(cfg)
    template, items = load_split(Path(str(cfg.data.dataset)))
    data = MPData(template, items)
    layout = data.layout
    held = load_validation(cfg, template)
    steps = int(cfg.optim.steps)
    batch_size = int(cfg.data.batch_size)
    model = build_model(cfg, layout, int(cfg.data.seed))
    fit_input_stats(model, chunks(data, batch_size), layout)
    optimizer = make_optimizer(cfg, model, steps)
    graphdef, state = nnx.split((model, optimizer))
    state = jax.device_put(state, jax.devices()[0])
    draws = HorizonDraws(cfg)
    if draws.uses_chunks and draws.min_chunk >= data.t_max:
        raise ValueError(
            f'consistency.min_chunk={draws.min_chunk} leaves no chunk: '
            f'the longest horizon is {data.t_max}'
        )
    table = horizon_table(template, layout, data.t_max) if draws.chunk_weight > 0.0 else None
    base_step, consistency_step = (
        make_train_step(make_project_fn(cfg), make_loss_fn(cfg, layout), layout, weight,
                        draws.target, chunk_weight, table)
        for weight, chunk_weight in ((0.0, 0.0), (draws.weight, draws.chunk_weight))
    )
    rng = np.random.RandomState(int(cfg.data.seed) + 1)
    log_every = int(cfg.optim.log_every)
    val_nn = val_proj = val_quality = None
    val_log = None
    if held is not None:
        val_log = seed_results_dir(cfg) / 'validation' / 'metrics.jsonl'
        if val_log.is_file():
            val_log.unlink()
        val_nn, val_proj = make_timed_forward(make_project_fn(cfg), layout)
        val_quality = make_test_quality_fn(
            make_loss_fn(cfg, layout), layout, float(cfg.test.feas_tol),
        )
    print(
        f'training {len(data)} instances from {cfg.data.dataset} for {steps} steps '
        f'(batch_size={batch_size}, n_s={layout.n_s}, T <= {data.t_max})',
        flush=True,
    )
    if held is not None:
        print(
            f'validation every {held.every} steps on {len(held.data)} instances from {held.path}',
            flush=True,
        )
    step = 0
    while step < steps:
        for batch in minibatches(data, batch_size, rng):
            step += 1
            train_step = consistency_step if draws.consistency_on(step) else base_step
            loss, aux, grad_norm, state = train_step(graphdef, state, batch, draws(step, batch.T))
            if step % log_every == 0 or step == 1 or step == steps:
                skipped = ' skipped' if int(aux['skipped']) else ''
                cons = f'cons={float(aux["consistency"]):.3g}  ' if 'consistency' in aux else ''
                if 'chunk_obj' in aux:
                    cons += (f'chunk_obj={float(aux["chunk_obj"]):.5g}  '
                             f'chunk_viol={float(aux["chunk_viol"]):.3g}  ')
                print(
                    f'step {step:5d}/{steps}  loss={float(loss):.5g}  '
                    f'obj={float(aux["obj"]):.5g}  viol_l1={float(aux["viol_l1"]):.3g}  '
                    f'prox={float(aux["prox"]):.3g}  {cons}grad={float(grad_norm):.3g}{skipped}',
                    flush=True,
                )
            if held is not None and _val_due(step, steps, held.every):
                metrics = validate(
                    graphdef, state, lambda b=held.batch_size: chunks(held.data, b),
                    nn_fn=val_nn, proj_fn=val_proj, quality_fn=val_quality,
                )
                record = {'step': step, **metrics}
                append_jsonl(val_log, record)
                print_val_metrics(step, steps, record)
            if step >= steps:
                break
    model, _ = nnx.merge(graphdef, state)
    if bool(cfg.run.save):
        ckpt = checkpoint_dir(cfg)
        save_model(ckpt, model, checkpoint_sidecar(cfg, layout))
        print(f'wrote {ckpt}', flush=True)
    report_test(cfg, graphdef, state, template)
    return model


def report_test(cfg, graphdef, state, train_template):
    """Time the labeled test split and write the JSON summary.

    Each entry of ``test.batch_sizes`` writes its own summary.
    """
    test_path = data_test_path(cfg.data.dataset)
    template, items = load_split(test_path)
    check_same_template(train_template, template, str(test_path))
    if not all(bool(item.get('has_label')) for item in items):
        raise ValueError(f'{test_path} has no solver labels. Generate it with split=test.')
    data = MPData(template, items)
    layout = data.layout
    quality_fn = make_test_quality_fn(make_loss_fn(cfg, layout), layout, float(cfg.test.feas_tol))
    nn_fn, proj_fn = make_timed_forward(make_project_fn(cfg), layout)
    print(f'\ntest {test_path}  n={len(data)}', flush=True)
    reports = {}
    for batch_size in test_batch_sizes(cfg, len(data)):
        print(f'  batch_size={batch_size}', flush=True)
        metrics = evaluate(
            graphdef, state, lambda b=batch_size: chunks(data, b), batch_size,
            nn_fn=nn_fn, proj_fn=proj_fn, quality_fn=quality_fn,
        )
        print_timed_test_metrics(metrics)
        summary_path, details_path = save_variant_test_metrics(
            seed_results_dir(cfg) / 'testing' / 'test', batch_size, metrics,
        )
        print(f'    Summary results saved to {summary_path}', flush=True)
        if details_path is not None:
            print(f'    Per-batch details saved to {details_path}', flush=True)
        reports[batch_size] = metrics
    return reports


@hydra.main(config_path=str(CONFIG_DIR), config_name='train/qp')
def main(cfg: DictConfig):
    run_train(cfg)


if __name__ == '__main__':
    main()
