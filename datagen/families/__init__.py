"""Problem families. Each module provides ``sample_template`` and ``sample_instance``.

The family name is ``problem.family`` in the config and the first part of the
dataset path ``<datasets_root>/<family>/<variant>``. Modules load lazily, so a
family's imports cost nothing until it is used. ``docs/problem_families.md``
states the contract every family must meet.
"""
from __future__ import annotations

import importlib

FAMILIES = {
    'multiperiod': 'datagen.families.synthetic',
}


def get_family(name: str):
    """The sampler module of family ``name``."""
    if name not in FAMILIES:
        raise ValueError(f'unknown problem family {name!r}; expected one of {sorted(FAMILIES)}')
    return importlib.import_module(FAMILIES[name])
