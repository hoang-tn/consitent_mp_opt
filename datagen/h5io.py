"""HDF5 I/O for the continuous multi-period datasets (``multiperiod``).

Files live at ``<datasets_root>/<family>/<variant>/data_{train,val,test}.h5``
(``datasets_root`` defaults to ``datasets``). ``datagen.generate`` writes each
split as its own file (``data_path``). Val and test files carry Gurobi labels;
train files do unless generated with ``label_train``.

The matrices are shared by every instance, so they are stored once. The file
attribute ``format`` is ``"mp_template_v1"``. The group ``/template`` holds the
dense stage matrices
``Q, S, A, C, D, E, F, G`` (shape ``(rows, n_s)``), ``q_bar``, the stage
``cone_type`` / ``cone_dim``, and the stage box ``lb``, ``ub`` (length ``n_s``).

Per instance (index ``i``): ``T`` (int32) and the vlen float arrays ``x0``
(``n_s``), ``q`` (``T n_s``), ``b`` (``T m_loc``), ``e`` (``T m_cpl``), ``f``
(``T m_eq``), ``g`` (``m_glob``), all stage-major. Labeled files add
``x_solution`` (vlen), ``obj_solution``, ``solve_time`` (float64), and
``status`` (int32).
``datagen.problems.assemble`` turns a loaded template and instance into the
stacked matrices, and ``nn.batch.MPData`` into training batches.

File attributes: ``format``, ``n_instances``, ``problem`` (``family/variant``),
``seed``, ``solver``, ``dtype``, ``labeled``, and ``split``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np

SPLITS = ('train', 'val', 'test')
DATA_FILENAMES = {
    'train': 'data_train.h5',
    'val': 'data_val.h5',
    'test': 'data_test.h5',
}
FLOAT_DTYPE = np.float64
INDEX_DTYPE = np.int32

_CHUNK_INST = 256
_VLEN_CONE = ('cone_type', 'cone_dim')
VLEN_FLOAT = h5py.vlen_dtype(np.dtype(FLOAT_DTYPE))


def _check_split(split: str) -> str:
    split = str(split)
    if split not in DATA_FILENAMES:
        raise ValueError(f'split must be one of {SPLITS}, got {split!r}')
    return split


def data_path(root: str | os.PathLike, split: str) -> Path:
    """``<root>/data_train.h5``, ``data_val.h5``, or ``data_test.h5``."""
    return Path(root).expanduser() / DATA_FILENAMES[_check_split(split)]


def resolve_dataset_path(
    dataset: str | os.PathLike,
    datasets_root: str | os.PathLike = 'datasets',
) -> Path:
    """HDF5 path, joining a relative path onto ``datasets_root``.

    Absolute paths and paths under ``~`` are returned as written (``~``
    expanded). A relative path is ``<datasets_root>/<dataset>`` when that
    file exists, or when no file exists at the path from the current
    directory. If only the current-directory file exists, that path is kept,
    so ``datasets/<family>/<variant>/data_train.h5`` still works when
    ``datasets_root`` is the repo-local ``datasets``.
    """
    path = Path(dataset).expanduser()
    if path.is_absolute():
        return path
    rooted = Path(datasets_root).expanduser() / path
    if rooted.is_file() or not path.is_file():
        return rooted
    return path


def data_test_path(train_path: str | os.PathLike) -> Path:
    """Sibling ``data_test.h5`` next to a train HDF5 path."""
    return data_path(Path(train_path).expanduser().parent, 'test')


def data_val_path(train_path: str | os.PathLike) -> Path:
    """Sibling ``data_val.h5`` next to a train HDF5 path."""
    return data_path(Path(train_path).expanduser().parent, 'val')


def path_component(value: str, *, what: str) -> str:
    """A single directory name: nonempty, no slashes, not ``.`` or ``..``."""
    text = str(value).strip()
    if not text or text in {'.', '..'} or '/' in text or '\\' in text:
        raise ValueError(f'{what} must be a single path component, got {value!r}')
    return text


def clear_data_file(root: str | os.PathLike, split: str) -> None:
    """Remove the HDF5 file for ``split`` so a re-run cannot mix with a previous set."""
    path = data_path(root, split)
    if path.is_file():
        path.unlink()


def n_instances(f: h5py.File) -> int:
    """Instance count from the ``n_instances`` file attribute."""
    return int(f.attrs['n_instances'])


def has_labels(f: h5py.File) -> bool:
    """Whether the file stores Gurobi labels (the ``labeled`` attribute)."""
    return bool(f.attrs['labeled'])


def _as_1d(value, dtype) -> np.ndarray:
    return np.asarray(value, dtype=dtype).reshape(-1)


def _instance_len(inst: Mapping, key: str) -> int:
    return int(np.asarray(inst[key]).reshape(-1).shape[0])


def _append_scalar(ds: h5py.Dataset, arr: np.ndarray) -> None:
    arr = np.asarray(arr)
    if arr.size == 0:
        return
    old = ds.shape[0]
    ds.resize((old + arr.shape[0],))
    ds[old:] = arr


def _append_vlen(ds: h5py.Dataset, arrays: Sequence, dtype) -> None:
    """Write one vlen slot at a time.

    Slice-assigning an object array fails when every inner array has the same
    length (NumPy stacks them to 2-d) or when there is only one instance.
    """
    if not arrays:
        return
    old = ds.shape[0]
    ds.resize((old + len(arrays),))
    for i, a in enumerate(arrays):
        ds[old + i] = _as_1d(a, dtype)


def _vlen_rows(raw, n: int, dtype) -> list[np.ndarray]:
    """Turn one dataset slice into ``n`` 1-d arrays.

    h5py vlen reads usually come back as an object array of shape ``(n,)``.
    Equal-length rows can stack to ``(n, length)``, and a length-1 slice can
    be the inner vector with no outer axis.  Empty ``n`` is ``[]``.
    """
    if n == 0:
        return []
    raw = np.asarray(raw)
    if raw.dtype == object:
        if raw.shape != (n,):
            raise ValueError(f'vlen object slice expected shape {(n,)}, got {raw.shape}')
        return [np.asarray(row, dtype=dtype).reshape(-1) for row in raw]
    if n == 1 and raw.ndim == 1:
        return [np.asarray(raw, dtype=dtype).reshape(-1)]
    if raw.ndim == 2 and raw.shape[0] == n:
        return [np.asarray(raw[i], dtype=dtype).reshape(-1) for i in range(n)]
    raise ValueError(
        f'vlen slice expected {n} rows, got array shape {raw.shape} dtype {raw.dtype}'
    )


FORMAT = 'mp_template_v1'
_MATRICES = ('Q', 'S', 'A', 'C', 'D', 'E', 'F', 'G')
_VLEN = ('x0', 'q', 'b', 'e', 'f', 'g')
_LABEL_FLOAT = ('obj_solution', 'solve_time')
_LABEL_INT = ('status',)
_LABEL_KEYS = _LABEL_FLOAT + _LABEL_INT + ('x_solution',)


def _template_dims(template) -> dict[str, int]:
    return {
        'n_s': int(template['Q'].shape[0]),
        'm_loc': int(template['A'].shape[0]),
        'm_cpl': int(template['C'].shape[0]),
        'm_eq': int(template['E'].shape[0]),
        'm_glob': int(template['G'].shape[0]),
    }


def _instance_lengths(dims, T: int) -> dict[str, int]:
    """Expected length of each per-instance vlen array for horizon ``T``."""
    return {
        'x0': dims['n_s'], 'q': T * dims['n_s'], 'b': T * dims['m_loc'],
        'e': T * dims['m_cpl'], 'f': T * dims['m_eq'], 'g': dims['m_glob'],
        'x_solution': T * dims['n_s'],
    }


def is_data_file(f: h5py.File) -> bool:
    return f.attrs.get('format', None) == FORMAT


def create_data_file(
    path: str | os.PathLike,
    template: Mapping[str, Any],
    *,
    problem: str,
    seed: int,
    solver: str,
    labeled: bool,
    split: str | None = None,
) -> h5py.File:
    """Create an empty dataset file and write ``/template`` (overwrites)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = h5py.File(path, 'w')
    f.attrs['format'] = FORMAT
    f.attrs['n_instances'] = 0
    f.attrs['problem'] = str(problem)
    f.attrs['seed'] = int(seed)
    f.attrs['solver'] = str(solver)
    f.attrs['dtype'] = 'float64'
    f.attrs['labeled'] = bool(labeled)
    if split is not None:
        f.attrs['split'] = _check_split(split)

    g = f.create_group('template')
    for name in _MATRICES:
        g.create_dataset(name, data=np.asarray(template[name], dtype=FLOAT_DTYPE))
    g.create_dataset('q_bar', data=np.asarray(template['q_bar'], dtype=FLOAT_DTYPE))
    for name in _VLEN_CONE:
        g.create_dataset(name, data=np.asarray(template[name], dtype=INDEX_DTYPE))
    g.create_dataset('lb', data=np.asarray(template['lb'], dtype=FLOAT_DTYPE))
    g.create_dataset('ub', data=np.asarray(template['ub'], dtype=FLOAT_DTYPE))

    def resizable(name, dtype):
        f.create_dataset(name, shape=(0,), maxshape=(None,), chunks=(_CHUNK_INST,), dtype=dtype)

    resizable('T', INDEX_DTYPE)
    for name in _VLEN + (('x_solution',) if labeled else ()):
        resizable(name, VLEN_FLOAT)
    if labeled:
        for name in _LABEL_FLOAT:
            resizable(name, FLOAT_DTYPE)
        for name in _LABEL_INT:
            resizable(name, INDEX_DTYPE)
    return f


def load_template(f: h5py.File) -> dict[str, Any]:
    """``/template`` as a dict that ``datagen.problems.assemble`` accepts (no ``spec``)."""
    if not is_data_file(f):
        raise ValueError(f'{getattr(f, "filename", "file")} is not a {FORMAT} file')
    g = f['template']
    out: dict[str, Any] = {
        name: np.asarray(g[name][()], dtype=FLOAT_DTYPE)
        for name in _MATRICES + ('q_bar', 'lb', 'ub')
    }
    for name in _VLEN_CONE:
        out[name] = np.asarray(g[name][()], dtype=INDEX_DTYPE)
    return out


def append_instances(f: h5py.File, instances: Sequence[Mapping[str, Any]]) -> None:
    """Append instance dicts (``T, x0, q, b, e, f, g`` and, if labeled, the label keys).

    Every array length is checked against the file's template. Extra keys are
    ignored, so a labeled dict can go into an unlabeled file.
    """
    if not instances:
        return
    labeled = has_labels(f)
    dims = _template_dims(load_template(f))
    for inst in instances:
        T = int(inst['T'])
        if T < 1:
            raise ValueError(f'T must be >= 1, got {T}')
        need = _VLEN + (_LABEL_KEYS if labeled else ())
        missing = [k for k in need if k not in inst]
        if missing:
            raise ValueError(f'instance is missing {missing}')
        for name, length in _instance_lengths(dims, T).items():
            if name in inst and _instance_len(inst, name) != length:
                raise ValueError(
                    f'{name} has length {_instance_len(inst, name)}, expected {length} for T={T}'
                )
    _append_scalar(f['T'], np.array([int(i['T']) for i in instances], dtype=INDEX_DTYPE))
    for name in _VLEN + (('x_solution',) if labeled else ()):
        _append_vlen(f[name], [i[name] for i in instances], FLOAT_DTYPE)
    if labeled:
        for name in _LABEL_FLOAT:
            _append_scalar(f[name], np.array([i[name] for i in instances], dtype=FLOAT_DTYPE))
        for name in _LABEL_INT:
            _append_scalar(f[name], np.array([i[name] for i in instances], dtype=INDEX_DTYPE))
    f.attrs['n_instances'] = n_instances(f) + len(instances)


def load_instances(
    f: h5py.File, start: int = 0, stop: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(template, instances[start:stop])``.

    Instances hold ``T, x0, q, b, e, f, g``, ``has_label``, and the label keys
    (``None`` on an unlabeled file). Pair each one with the template in
    ``datagen.problems.assemble``.
    """
    template = load_template(f)
    n_all = n_instances(f)
    stop = n_all if stop is None else int(stop)
    start = int(start)
    if start < 0 or stop < start or stop > n_all:
        raise IndexError(f'instance slice [{start}, {stop}) is out of range [0, {n_all})')
    n = stop - start
    if n == 0:
        return template, []
    sl = slice(start, stop)
    labeled = has_labels(f)
    Ts = np.asarray(f['T'][sl], dtype=INDEX_DTYPE).reshape(-1)
    vlen = {
        name: _vlen_rows(f[name][sl], n, FLOAT_DTYPE)
        for name in _VLEN + (('x_solution',) if labeled else ())
    }
    scalars = {
        name: np.asarray(f[name][sl]).reshape(-1)
        for name in (_LABEL_FLOAT + _LABEL_INT if labeled else ())
    }
    out = []
    for i in range(n):
        inst: dict[str, Any] = {'T': int(Ts[i]), 'has_label': bool(labeled)}
        for name in _VLEN:
            inst[name] = vlen[name][i]
        for name in _LABEL_KEYS:
            if not labeled:
                inst[name] = None
            elif name == 'x_solution':
                inst[name] = vlen[name][i]
            else:
                inst[name] = scalars[name][i].item()
        out.append(inst)
    return template, out
