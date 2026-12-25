"""Solve an assembled continuous multi-period QP or SOCP with Gurobi.

    min  1/2 x'Px + q'x
    s.t. A_in x <= b_in,  A_eq x = b_eq,  lb <= x <= ub,
         SOC blocks.

Each SOC block ``||x_tail|| <= x_head`` becomes the quadratic constraint
``x_tail'x_tail <= x_head^2`` with ``lb[head] >= 0``. Gurobi recognizes that as a
convex second-order cone. All variables are continuous.
"""
from __future__ import annotations

import os
from pathlib import Path

import gurobipy as gp
import numpy as np

from datagen.problems import SOC, check_feasible, objective  # noqa: F401  (check_feasible is re-exported)

_ENV = None
# MIT cluster token server license, the same file `module load gurobi/13.0.2` points to.
LICENSE_FILE = Path('/orcd/software/community/001/pkg/gurobi/gurobi.lic')


class GurobiSolveError(RuntimeError):
    """The solve did not end ``OPTIMAL``. ``status`` is the Gurobi status code."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = int(status)

    @property
    def is_time_limit(self):
        return self.status == gp.GRB.TIME_LIMIT


def get_env():
    """One ``gp.Env`` per process. It holds a license token, so it is created once and reused.

    The license is the MIT cluster one, ``LICENSE_FILE``. That path is written into
    ``GRB_LICENSE_FILE`` before ``env.start()``, which is when Gurobi reads it, so a
    personal license set in the shell is not used.
    """
    global _ENV
    if _ENV is None:
        os.environ['GRB_LICENSE_FILE'] = str(LICENSE_FILE)
        env = gp.Env(empty=True)
        env.setParam('OutputFlag', 0)
        env.start()
        _ENV = env
    return _ENV


def build_model(assembled, env):
    """Gurobi model and its variable vector for an assembled instance."""
    m = gp.Model(env=env)
    x = m.addMVar(assembled['n'], lb=assembled['lb'], ub=assembled['ub'])
    m.setObjective(0.5 * (x @ assembled['P'] @ x) + assembled['q'] @ x)
    if assembled['A_in'].shape[0]:
        m.addConstr(assembled['A_in'] @ x <= assembled['b_in'])
    if assembled['A_eq'].shape[0]:
        m.addConstr(assembled['A_eq'] @ x == assembled['b_eq'])
    start = 0
    for kind, dim in zip(assembled['cone_type'], assembled['cone_dim']):
        if int(kind) == SOC:
            tail = x[start + 1:start + int(dim)]
            m.addConstr(tail @ tail <= x[start] * x[start])
        start += int(dim)
    return m, x


def solve(assembled, *, time_limit, seed=0, threads=1, env=None):
    """Solve to optimality and return ``x``, ``obj``, ``status``, ``solve_time``, and ``obj_gurobi``.

    ``obj`` is recomputed from ``x``. Raises ``GurobiSolveError`` unless the
    status is ``OPTIMAL``.
    """
    m, x = build_model(assembled, get_env() if env is None else env)
    try:
        m.Params.Threads = int(threads)
        m.Params.TimeLimit = float(time_limit)
        m.Params.Seed = int(seed) % (2 ** 31 - 1)
        m.optimize()
        if m.Status != gp.GRB.OPTIMAL:
            raise GurobiSolveError(f'Gurobi status {m.Status}', m.Status)
        sol = np.array(x.X, dtype=np.float64)
        return {
            'x': sol,
            'obj': objective(assembled, sol),
            'status': int(m.Status),
            'solve_time': float(m.Runtime),
            'obj_gurobi': float(m.ObjVal),
        }
    finally:
        m.dispose()
