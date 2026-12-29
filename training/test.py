"""Run the timed, labeled test of a saved checkpoint on any test file, without training.

    python -m training.test \
        --ckpt results/proposed/multiperiod/tiny_qp/seed_0/models/last \
        --data datasets/multiperiod/tiny_qp_longer/data_test.h5
    python -m training.test --ckpt ... --data ... --batch-sizes 1 64 --n-iter 300

The horizons may differ from training, but the stage template must be the same.
The projection and loss settings come from the checkpoint. Results go to
``<seed dir>/testing/<dataset folder>/``. ``_val`` is appended to the folder for
a ``data_val.h5``, and ``_iter<N>`` when ``--n-iter`` is given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import jax
from flax import nnx
from omegaconf import OmegaConf

from datagen.h5io import load_template
from nn.batch import MPData
from nn.checkpoint import load_model
from training.loop import evaluate, make_loss_fn, make_project_fn, make_test_quality_fn, make_timed_forward
from training.results import print_timed_test_metrics, save_variant_test_metrics
from training.train import check_same_template, chunks, load_split


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', type=Path, required=True, help='checkpoint folder (.../models/last)')
    p.add_argument('--data', type=Path, required=True, help='labeled data_test.h5 or data_val.h5')
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[1])
    p.add_argument('--n-iter', type=int, help='Douglas-Rachford iterations (default: as trained)')
    p.add_argument('--feas-tol', type=float, default=1e-5)
    args = p.parse_args()
    if min(args.batch_sizes) < 1:
        p.error('--batch-sizes must be >= 1')
    if args.n_iter is not None and args.n_iter < 1:
        p.error('--n-iter must be >= 1')
    return args


def main():
    args = parse_args()
    model, config = load_model(args.ckpt)
    cfg = OmegaConf.create(config)
    if args.n_iter is not None:
        cfg.proj.n_iter = args.n_iter

    template, items = load_split(args.data)
    if not all(bool(item.get('has_label')) for item in items):
        raise ValueError(f'{args.data} has no solver labels. Generate it with split=test.')
    train_path = Path(str(cfg.data.dataset))
    if train_path.is_file():
        with h5py.File(train_path, 'r') as f:
            check_same_template(load_template(f), template, str(args.data))
    else:
        print(f'warning: no training file at {train_path}; template not checked', flush=True)

    data = MPData(template, items)
    layout = data.layout
    # The timed forward expects a (model, optimizer) pair.
    graphdef, state = nnx.split((model, None))
    nn_fn, proj_fn = make_timed_forward(make_project_fn(cfg), layout)
    quality_fn = make_test_quality_fn(make_loss_fn(cfg, layout), layout, args.feas_tol)

    folder = args.data.resolve().parent.name
    if args.data.name == 'data_val.h5':
        folder += '_val'
    if args.n_iter is not None:
        folder += f'_iter{args.n_iter}'
    out_dir = args.ckpt.resolve().parents[1] / 'testing' / folder
    print(
        f'test {args.data}  n={len(data)}  T={data.T.min()}..{data.T.max()}  '
        f'n_iter={cfg.proj.n_iter}  device={jax.devices()[0]}', flush=True,
    )
    for batch_size in dict.fromkeys(min(b, len(data)) for b in args.batch_sizes):
        print(f'  batch_size={batch_size}', flush=True)
        metrics = evaluate(
            graphdef, state, lambda b=batch_size: chunks(data, b), batch_size,
            nn_fn=nn_fn, proj_fn=proj_fn, quality_fn=quality_fn,
        )
        print_timed_test_metrics(metrics)
        path, _ = save_variant_test_metrics(out_dir, batch_size, metrics)
        print(f'    Summary results saved to {path}', flush=True)


if __name__ == '__main__':
    main()
