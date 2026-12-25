"""JSON dumps and the stdout summary of the timed test.

A finished run writes, under ``results/proposed/<family>/<variant>/seed_<s>/``::

    testing/test/testing_results_batch_<B>.json
    testing/test/testing_batch_details_batch_<B>.json
    validation/metrics.jsonl

The summary holds dataset-level means (and maxes for the violations and the
gap). Per-batch times and a few stats live in the details file. Each line of
the validation log is one mid-training check (step, gap, feasible
fraction).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np


def to_json_serializable(obj: Any) -> Any:
    """Convert JAX/NumPy scalars and arrays into JSON-compatible Python values."""
    if isinstance(obj, dict):
        return {key: to_json_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_serializable(item) for item in obj]
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        if obj.ndim == 0:
            return obj.item()
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(to_json_serializable(obj), indent=2))


def save_variant_test_metrics(
    variant_results_dir: Path,
    batch_size: int,
    test_metrics: dict[str, Any],
) -> tuple[Path, Path | None]:
    """Write summary JSON and optional per-batch details for one variant and batch size."""
    variant_results_dir.mkdir(parents=True, exist_ok=True)
    metrics = dict(test_metrics)
    batch_metrics = metrics.pop('batch_metrics', None)

    summary_path = variant_results_dir / f'testing_results_batch_{batch_size}.json'
    _write_json(summary_path, metrics)

    details_path = None
    if batch_metrics is not None:
        details_path = variant_results_dir / f'testing_batch_details_batch_{batch_size}.json'
        _write_json(details_path, batch_metrics)
    return summary_path, details_path


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON object as a line. Creates parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(to_json_serializable(record)) + '\n')


def print_val_metrics(step: int, steps: int, m: dict[str, Any]) -> None:
    """Stdout line for one ``training.loop.validate`` check."""
    print(
        f"val  step {step:5d}/{steps}  n={m['num_labeled']}  "
        f"gap={m['obj_gap']:+.4e}  |gap|={m['obj_gap_abs']:.4e}  "
        f"feasible={m['feasible']:.1%}",
        flush=True,
    )


def print_timed_test_metrics(m: dict[str, Any]) -> None:
    """Stdout summary of ``training.loop.evaluate``."""
    print(
        f"    Samples: {m['num_samples']} ({m['num_labeled']} labeled) | "
        f"Batch size: {m['batch_size']} | Num batches: {m['num_batches']}",
        flush=True,
    )
    print(
        f"    Per sample: NN {m['avg_nn_time_per_sample']:.3e}s | "
        f"DR {m['avg_proj_time_per_sample']:.3e}s | "
        f"NN+DR {m['avg_prediction_time_per_sample']:.3e}s",
        flush=True,
    )
    print(
        f"    Feasible: {m['feasible']:.1%} | Max violation mean {m['max_violation']:.3e}, "
        f"max {m['max_violation_max']:.3e} "
        f"(ineq {m['ineq_violation_max']:.1e}, eq {m['eq_violation_max']:.1e}, "
        f"box {m['box_violation_max']:.1e}, cone {m['cone_violation_max']:.1e})",
        flush=True,
    )
    if 'obj_gap' in m:
        feasible_gap = m.get('obj_gap_feasible', float('nan'))
        print(
            f"    Cost {m['obj']:.6f} vs Gurobi {m['obj_solver']:.6f} | "
            f"Gap {m['obj_gap']:+.4e} (|gap| {m['obj_gap_abs']:.4e}, "
            f"max {m['obj_gap_max']:+.4e}, feasible rows {feasible_gap:+.4e})",
            flush=True,
        )
        print(
            f"    x vs x*: L1 {m['x_l1']:.3e}, L2 {m['x_l2']:.3e}, Linf max {m['x_linf_max']:.3e}",
            flush=True,
        )
        print(
            f"    Speedup (NN+DR) {m['speedup']:.2f}x | NN only {m['raw_speedup']:.2f}x | "
            f"Gurobi total {m['total_solve_time']:.4f}s vs "
            f"prediction {m['total_prediction_time']:.4f}s",
            flush=True,
        )
