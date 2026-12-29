"""Tail chunks: tokens match a hand-built instance, and the tail of an optimum is optimal.

    python -m pytest tests/test_chunk.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datagen.problems import sample_instance, sample_template
from nn.batch import MPData, global_token, stage_tokens
from nn.chunk import consistency_loss, horizon_table, tail_batch, tail_chunk
from training.train import HorizonDraws


def tail_instance(template, inst, x, s):
    """Stages ``s..T-1`` as an instance of their own, with ``x_{s-1}`` as initial state."""
    T, n_s = inst['T'], template['Q'].shape[0]
    x = x.reshape(T, n_s)
    if s == 0:
        return inst
    part = {k: np.asarray(inst[k]).reshape(T, -1)[s:].copy() for k in ('q', 'b', 'e', 'f')}
    part['q'][0] += template['S'].T @ x[s - 1]
    return {'T': T - s, 'x0': x[s - 1], 'g': inst['g'] - template['G'] @ x[:s].sum(0),
            **{k: v.reshape(-1) for k, v in part.items()}}


@pytest.fixture(params=['tiny_qp', 'tiny_socp'])
def problem(request):
    cfg = OmegaConf.load(ROOT / f'configs/problem/multiperiod/{request.param}.yaml')
    template = sample_template(cfg, np.random.RandomState(0))
    rng = np.random.RandomState(1)
    return template, [sample_instance(template, rng) for _ in range(12)]


def test_tokens_match_hand_built_instance(problem):
    template, items = problem
    data = MPData(template, items, t_max=12)
    n_s = data.layout.n_s
    rng = np.random.RandomState(2)
    start = np.array([rng.randint(0, i['T']) for i in items])
    start[0] = 0
    x = np.zeros((len(items), 12 * n_s))
    for k, inst in enumerate(items):
        x[k, :inst['T'] * n_s] = rng.uniform(-1, 1, inst['T'] * n_s)
    batch = data.batch(np.arange(len(items)))
    chunk = tail_chunk(batch, data.layout, x, start)

    tails = [tail_instance(template, i, x[k, :i['T'] * n_s], start[k]) for k, i in enumerate(items)]
    expect = MPData(template, tails, t_max=12).batch(np.arange(len(items)))
    np.testing.assert_array_equal(chunk.stage_mask, expect.stage_mask)
    np.testing.assert_allclose(chunk.stage_tok, stage_tokens(expect, data.layout), atol=1e-10)
    np.testing.assert_allclose(chunk.global_tok, global_token(expect, data.layout), atol=1e-10)

    # The same problem as a batch: every field the projector and the loss read.
    sub = tail_batch(batch, data.layout, x, start, horizon_table(template, data.layout, 12))
    for name in sub._fields:
        np.testing.assert_allclose(np.asarray(getattr(sub, name), dtype=float),
                                   np.asarray(getattr(expect, name), dtype=float),
                                   atol=1e-9, err_msg=name)


def test_consistency_loss_is_zero_on_the_tail_and_skips_start_zero():
    x = np.random.RandomState(0).normal(size=(2, 5, 3))
    start = np.array([2, 0])
    mask = np.arange(5)[None] < (5 - start)[:, None]
    chunk = np.zeros_like(x)
    chunk[0, :3] = x[0, 2:]
    chunk[1] = 100.0   # start = 0: must not count
    assert float(consistency_loss(chunk, x, start, mask)) == 0.0
    chunk[0, 0, 0] += 3.0
    assert float(consistency_loss(chunk, x, start, mask)) == pytest.approx(1.0)  # 9 / (3 * 3)


def test_draws_respect_bounds_and_defaults():
    cfg = OmegaConf.create({'data': {'seed': 0}, 'pos_offset': {'max': 4},
                            'consistency': {'weight': 0.1, 'start_step': 10, 'min_chunk': 3}})
    draws, T = HorizonDraws(cfg), np.repeat([3, 6, 12], 500)
    assert set(draws(10, T)) == {'offset'}
    out = draws(11, T)
    assert out['offset'].min() == 0 and out['offset'].max() == 4
    assert np.all(out['start'][T == 3] == 0)
    for horizon in (6, 12):
        s = out['start'][T == horizon]
        assert s.min() == 1 and s.max() == horizon - 3
    assert HorizonDraws(OmegaConf.create({'data': {'seed': 0}}))(5000, T) == {}


def test_tail_of_optimum_is_optimal():
    """On the stored Gurobi labels (skipped when the dataset or the solver is missing)."""
    pytest.importorskip('gurobipy')
    from datagen.gurobi import get_env, solve
    from datagen.problems import assemble, objective
    from training.train import load_split

    path = ROOT / 'datasets/multiperiod/tiny_socp/data_test.h5'
    if not path.is_file():
        pytest.skip(f'no {path}')
    try:
        get_env()
    except Exception as exc:
        pytest.skip(f'no Gurobi license: {exc}')
    template, items = load_split(path)
    for inst in items[:5]:
        s = inst['T'] // 2
        x = np.asarray(inst['x_solution'])
        tail = assemble(template, tail_instance(template, inst, x, s))
        best = solve(tail, time_limit=30)['obj']
        assert objective(tail, x[s * tail['n_s']:]) == pytest.approx(best, abs=1e-3)


def test_raw_target_ties_the_chunk_to_the_network_output():
    """The logged term equals a direct computation, for both targets."""
    import optax
    from flax import nnx

    from nn.stage import StageTransformer, predict
    from training.loop import make_train_step

    cfg = OmegaConf.load(ROOT / 'configs/problem/multiperiod/tiny_socp.yaml')
    template = sample_template(cfg, np.random.RandomState(0))
    rng = np.random.RandomState(1)
    data = MPData(template, [sample_instance(template, rng) for _ in range(4)], t_max=12)
    L, batch, start = data.layout, data.batch(np.arange(4)), np.array([1, 2, 3, 0])
    model = StageTransformer(stage_dim=L.stage_dim, global_dim=L.global_dim, n_s=L.n_s, hid=16,
                             num_heads=2, num_layers=1, rngs=nnx.Rngs(0))
    shape = (4, 12, L.n_s)
    raw = predict(model, batch, L)
    # A stand-in projection that is easy to tell apart from the raw output.
    project = lambda z, _batch: 0.5 * z
    solution = 0.5 * raw
    chunk = tail_chunk(batch, L, solution, start)
    x_chunk = model(*chunk, np.asarray(L.lb), np.asarray(L.ub))
    loss_fn = lambda z, x_hat, _batch: ((x_hat ** 2).mean(), {})
    graphdef, state = nnx.split((model, nnx.Optimizer(model, optax.sgd(1e-3), wrt=nnx.Param)))
    seen = {}
    for name, target in (('raw', raw), ('projected', solution)):
        step = make_train_step(project, loss_fn, L, 2.0, name)
        loss, aux, _, _ = step(graphdef, state, batch, {'start': start})
        expect = float(consistency_loss(x_chunk, target.reshape(shape), start, chunk.stage_mask))
        assert float(aux['consistency']) == pytest.approx(expect, rel=1e-4)
        assert float(loss) == pytest.approx(float((raw ** 2).mean()) + 2.0 * expect, rel=1e-4)
        seen[name] = expect
    assert seen['raw'] != pytest.approx(seen['projected'], rel=1e-2)
    with pytest.raises(ValueError, match='consistency.target'):
        make_train_step(project, loss_fn, L, 1.0, 'typo')


def test_chunk_loss_is_the_loss_of_the_tail_problem():
    """The step adds the weighted loss of the projected chunk, with a finite gradient."""
    import optax
    from flax import nnx

    from nn.stage import StageTransformer, predict
    from training.loop import lift_and_project, make_loss_fn, make_project_fn, make_train_step

    cfg = OmegaConf.load(ROOT / 'configs/problem/multiperiod/tiny_socp.yaml')
    train_cfg = OmegaConf.load(ROOT / 'configs/train/default.yaml')
    template = sample_template(cfg, np.random.RandomState(0))
    rng = np.random.RandomState(1)
    data = MPData(template, [sample_instance(template, rng) for _ in range(4)], t_max=12)
    L, batch, start = data.layout, data.batch(np.arange(4)), np.array([1, 2, 3, 3])
    model = StageTransformer(stage_dim=L.stage_dim, global_dim=L.global_dim, n_s=L.n_s, hid=16,
                             num_heads=2, num_layers=1, rngs=nnx.Rngs(0))
    project, loss_fn = make_project_fn(train_cfg), make_loss_fn(train_cfg, L)
    table = horizon_table(template, L, 12)
    x_hat = predict(model, batch, L)
    z = lift_and_project(project, x_hat, batch, L)
    sub = tail_batch(batch, L, z[:, :x_hat.shape[1]], start, table)
    x_sub = predict(model, sub, L)
    sub_loss, _ = loss_fn(lift_and_project(project, x_sub, sub, L), x_sub, sub)
    expect = float(loss_fn(z, x_hat, batch)[0]) + 0.5 * float(sub_loss)
    graphdef, state = nnx.split((model, nnx.Optimizer(model, optax.sgd(1e-3), wrt=nnx.Param)))
    step = make_train_step(project, loss_fn, L, 0.0, 'raw', 0.5, table)
    loss, aux, _, _ = step(graphdef, state, batch, {'start': start})
    assert float(loss) == pytest.approx(expect, rel=1e-4)
    assert int(aux['skipped']) == 0
