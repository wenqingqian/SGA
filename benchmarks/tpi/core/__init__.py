# Copyright (c) 2026, SGA framework contributors.
"""Versioned sparse-allreduce choreographies under one interface.

Each ``torch_pipeline_index_N.py`` module exposes
``torch_pipeline_index_N(args) -> backend`` with the production-mirroring
interface (``prepare(comm_group, device)`` +
``allreduce_sparse(grad, support, group, factor, op, key)``), so the bench
can compare versions with identical supports, kernels and buffers:

  V0  naive slice=1 (pack -> allreduce -> scatter)
  V1  corrected slice=2 overlap (twin PG + side-stream pack + event join)
  V2  concurrent dual-PG slices (two high-priority twins)

The comparison is V0 (slice=1 baseline) vs VN (slice>1 overlap candidates).
"""

from core.torch_pipeline_index_0 import torch_pipeline_index_0
from core.torch_pipeline_index_1 import torch_pipeline_index_1
from core.torch_pipeline_index_2 import torch_pipeline_index_2

REGISTRY = {
    0: torch_pipeline_index_0,
    1: torch_pipeline_index_1,
    2: torch_pipeline_index_2,
}


def get(version, args):
    if version not in REGISTRY:
        raise KeyError(f"unknown version {version}; have {sorted(REGISTRY)}")
    return REGISTRY[version](args)
