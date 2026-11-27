# Copyright (c) 2026, SGA framework contributors.
"""CPU tests for the compact sync's schedule resolution and aligned ranges.

- ``schedule_request`` / ``resolved_schedule``: which backend state
  selects ``concurrent`` and which falls back to ``serial``;
- ``launch_compact`` without a device: the serial launch, the empty
  launch, the refusals, and equality with ``allreduce_sparse``;
- ``build_aligned_ranges`` / ``validate_aligned_ranges``: cut placement,
  coverage, slice dependencies and the refusal cases.

The concurrent launch itself needs CUDA streams and live twins; the
2-rank dist suite covers it.

Run: python -m pytest tests/test_backend_schedule.py
"""

import dataclasses
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sga.backends.aligned_ranges import (RANGE_BLOCK, AlignedRange,
                                         build_aligned_ranges,
                                         validate_aligned_ranges)
from sga.backends.torch_pipelined_index import TorchPipelinedIndexBackend
from sga.config import set_args
from sga.config.validation import sga_defaults
from sga.support import BucketSupport

SUM = torch.distributed.ReduceOp.SUM


def _seed(**over):
    """Seed the sga singleton with the declared defaults plus ``over``."""
    set_args(SimpleNamespace(**{**sga_defaults(), **over}))


def _twin_backend(**over):
    """A backend in the transport mode ``prepare()`` builds the pair in."""
    _seed(sga_backend_high_priority_group=True, **over)
    return TorchPipelinedIndexBackend()


def _arm(backend, alt=True, streams=True, group=None):
    """Give ``backend`` the state ``prepare()`` leaves behind on ``group``
    and return the group."""
    group = object() if group is None else group
    backend._twins[group] = object()
    if alt:
        backend._twin_alt[group] = object()
    if streams:
        backend._ar_streams = (object(), object())
        backend._side = object()
    return group


class _ReplicaWorld:
    """Mocked allreduce over ``world`` equal replicas: SUM multiplies by
    ``world``, every other op leaves the tensor alone."""

    def __init__(self, world=2):
        self.world = world
        self.saved = torch.distributed.all_reduce

    def __enter__(self):
        torch.distributed.all_reduce = self._allreduce
        return self

    def __exit__(self, *exc):
        torch.distributed.all_reduce = self.saved

    def _allreduce(self, tensor, op=None, group=None, async_op=False):
        if op == SUM:
            tensor.mul_(self.world)
        return SimpleNamespace(wait=lambda: None)


def _support(coords, n):
    mask = torch.zeros(n, dtype=torch.uint8)
    mask[torch.tensor(coords, dtype=torch.long)] = 1
    return BucketSupport(mask)


# ------------------------------------------------------------ schedule

def test_schedule_defaults_to_serial_and_reads_the_request():
    _seed()
    backend = TorchPipelinedIndexBackend()
    assert backend.schedule_request == "serial"
    assert backend.resolved_schedule == "serial"
    _seed(sga_backend_schedule=None)
    assert TorchPipelinedIndexBackend().schedule_request == "serial"
    # the request alone does not select the schedule
    _seed(sga_backend_schedule="concurrent")
    backend = TorchPipelinedIndexBackend()
    assert backend.schedule_request == "concurrent"
    assert backend.resolve_schedule() == "serial"
    assert backend.resolved_schedule == "serial"
    _seed(sga_backend_schedule="bogus")
    with pytest.raises(ValueError, match="serial.concurrent.*'bogus'"):
        TorchPipelinedIndexBackend()


def test_schedule_names_are_plain_attributes():
    """Harness subclasses assign their own ``schedule``: the base class
    keeps its state under other, settable names."""
    backend = _twin_backend(sga_backend_schedule="concurrent")
    backend.schedule = "harness-own-name"
    assert backend.schedule == "harness-own-name"
    assert backend.schedule_request == "concurrent"
    assert backend.resolved_schedule == "serial"
    backend.resolved_schedule = "serial"


def test_schedule_concurrent_needs_the_config_prerequisites():
    group = object()

    def resolved(**over):
        backend = _twin_backend(**{"sga_backend_layout": "er", **over})
        _arm(backend, group=group)
        assert backend.resolved_schedule == "serial"   # not re-evaluated yet
        assert backend.resolve_schedule() == backend.resolved_schedule
        return backend.resolved_schedule

    assert resolved() == "serial"                          # not requested
    assert resolved(sga_backend_schedule="concurrent") == "concurrent"
    for emission in ("compact", "writeback"):
        assert resolved(sga_backend_schedule="concurrent",
                        sga_backend_emission=emission) == (
            "concurrent" if emission == "compact" else "serial")
    assert resolved(sga_backend_schedule="concurrent",
                    sga_backend_emission="auto") == "concurrent"
    for layout in ("er", "eb"):
        assert resolved(sga_backend_schedule="concurrent",
                        sga_backend_layout=layout) == "concurrent"
    for layout in ("bb", "auto"):
        assert resolved(sga_backend_schedule="concurrent",
                        sga_backend_layout=layout) == "serial"
    for slices in (1, 3, 4):
        assert resolved(sga_backend_schedule="concurrent",
                        sga_backend_index_slices=slices) == "serial"


def test_schedule_concurrent_needs_pair_and_streams():
    _seed(sga_backend_high_priority_group=True,
          sga_backend_schedule="concurrent", sga_backend_layout="er")
    backend = TorchPipelinedIndexBackend()
    assert backend.resolve_schedule() == "serial"        # nothing prepared
    group = _arm(backend, alt=False, streams=False)
    assert backend.resolve_schedule() == "serial"        # one twin only
    backend._ar_streams = (object(), object())
    assert backend.resolve_schedule() == "serial"        # no second twin
    backend._twin_alt[group] = object()
    backend._ar_streams = None
    assert backend.resolve_schedule() == "serial"        # no streams
    backend._ar_streams = (object(), object())
    backend._side = None
    assert backend.resolve_schedule() == "serial"        # no side stream
    backend._side = object()
    assert backend.resolve_schedule() == "concurrent"
    # each evaluation reads the current state
    del backend._twin_alt[group]
    assert backend.resolve_schedule() == "serial"
    assert backend.resolved_schedule == "serial"


# ------------------------------------------------------- launch_compact

def test_launch_compact_without_a_device_runs_serial():
    torch.manual_seed(0)
    n, world, factor = 4096, 4, 0.125
    mask = (torch.rand(n) < 0.3).to(torch.uint8)
    support = BucketSupport(mask)
    base = torch.randn(n)
    active = mask > 0
    backend = _twin_backend(sga_backend_schedule="concurrent",
                            sga_backend_layout="er")
    _arm(backend)
    assert backend.resolve_schedule() == "concurrent"

    with _ReplicaWorld(world):
        g_launch = base.clone()
        handle = backend.launch_compact(g_launch, support, None, factor,
                                        SUM, key=0)
        g_call = base.clone()
        out = backend.allreduce_sparse(g_call, support, None, factor, SUM,
                                       key=1)
    # events need a device: the launch carries none and joins for free
    assert handle.ar_done == (None, None) and handle.side_done is None
    assert handle.join() is handle.values
    k = support.idx.numel()
    assert handle.bounds == ((0, k // 2), (k // 2, k))
    assert torch.equal(handle.values, out)
    assert torch.equal(handle.values, base[active] * world * factor)
    assert torch.equal(g_launch, g_call)
    assert torch.equal(g_call[~active], base[~active])
    assert torch.equal(g_call[active], torch.zeros_like(base[active]))
    assert handle.ranges == build_aligned_ranges(support, handle.bounds)
    validate_aligned_ranges(handle.ranges, support, handle.bounds)


def test_launch_compact_empty_launch():
    torch.manual_seed(1)
    n = 2048
    support = BucketSupport(torch.zeros(n, dtype=torch.uint8))
    base = torch.randn(n)
    backend = _twin_backend(sga_backend_schedule="concurrent")
    _arm(backend)

    with _ReplicaWorld():
        grad = base.clone()
        handle = backend.launch_compact(grad, support, None, 1.0, SUM, key=0)
        out = backend.allreduce_sparse(base.clone(), support, None, 1.0, SUM,
                                       key=1)
    assert isinstance(handle.values, torch.Tensor)
    assert handle.values.numel() == 0
    assert handle.bounds == () and handle.ar_done == ()
    assert handle.side_done is None and handle.join() is handle.values
    assert torch.equal(grad, base)
    # one dependency-free range: an empty selection still owns the bucket
    assert handle.ranges == (AlignedRange(0, 0, 0, n, ()),)
    # the joined call keeps the compact zero-selection signature
    assert isinstance(out, torch.Tensor) and out.numel() == 0


def test_launch_compact_refuses_writeback_and_block_transport():
    torch.manual_seed(2)
    n = 4096
    grad = torch.randn(n)
    element = BucketSupport((torch.rand(n) < 0.3).to(torch.uint8))

    _seed(sga_backend_emission="writeback")
    with pytest.raises(ValueError, match="compact emission"):
        TorchPipelinedIndexBackend().launch_compact(
            grad, element, None, 1.0, SUM, key=0)

    # a block support under the auto layout rides the block path
    _seed()
    bmask = torch.zeros(n, dtype=torch.uint8)
    bmask[:64] = 1
    block = BucketSupport(bmask, block_size=16, block_spans=[(0, n)])
    with pytest.raises(ValueError, match="element path"):
        TorchPipelinedIndexBackend().launch_compact(
            grad, block, None, 1.0, SUM, key=0)
    _seed(sga_backend_layout="bb")
    with pytest.raises(ValueError, match="element path"):
        TorchPipelinedIndexBackend().launch_compact(
            grad, element, None, 1.0, SUM, key=0)


# ---------------------------------------------------- aligned ranges

def test_aligned_ranges_cut_before_each_slice_and_depend_on_neighbors():
    n = 10000
    support = _support([5, 2500, 4095, 8200, 9500, 9999], n)
    bounds = ((0, 3), (3, 6))
    r0, r1 = build_aligned_ranges(support, bounds)
    # the cut is the block floor of slice 1's first selected coordinate
    assert r0 == AlignedRange(0, 3, 0, 8192, (0,))
    assert r1 == AlignedRange(3, 6, 8192, n, (0, 1))
    assert (r0.width, r1.width) == (8192, n - 8192)
    assert r0.dense_lo == 0 and r1.dense_hi == n and r0.dense_hi == r1.dense_lo
    assert all(r.dense_lo % RANGE_BLOCK == 0 for r in (r0, r1))
    assert validate_aligned_ranges((r0, r1), support, bounds)


def test_aligned_ranges_cover_the_bucket_for_random_supports():
    gen = torch.Generator().manual_seed(3)
    cases = []
    for n, k, slices in ((1 << 16, 5000, 2), (1 << 16, 4097, 2),
                         (1 << 14, 3000, 3), (1 << 14, 2048, 4)):
        picked = torch.randperm(n, generator=gen)[:k].sort().values
        cases.append((picked.tolist(), n, slices))
    # one and two coordinates per slice
    cases += [([10, 3000], 4096, 2), ([10, 1500, 3500], 4096, 2),
              ([10, 1100, 2200, 3300], 4096, 4)]
    for coords, n, slices in cases:
        k = len(coords)
        support = _support(coords, n)
        idx = support.idx
        bounds = tuple((i * k // slices, (i + 1) * k // slices)
                       for i in range(slices))
        ranges = build_aligned_ranges(support, bounds)
        assert len(ranges) == slices
        assert ranges[0].dense_lo == 0 and ranges[-1].dense_hi == n
        assert sum(r.width for r in ranges) == n
        for i, r in enumerate(ranges):
            assert (r.lo, r.hi) == bounds[i]
            assert r.dense_lo % RANGE_BLOCK == 0 and r.dense_lo < r.dense_hi
            assert r.wait_slices == ((0,) if i == 0 else (i - 1, i))
            # every range is adjacent: the previous one ends where it starts
            assert i == 0 or ranges[i - 1].dense_hi == r.dense_lo
            if i:
                first = int(idx[bounds[i][0]])
                assert r.dense_lo <= first < r.dense_lo + RANGE_BLOCK
            # the range's selected coordinates all come from its
            # contributing slices: none of an older or a later slice
            inside = (idx >= r.dense_lo) & (idx < r.dense_hi)
            assert not bool(inside[:0 if i == 0 else bounds[i - 1][0]].any())
            assert not bool(inside[bounds[i][1]:].any())


def test_aligned_ranges_single_slice_and_empty_selection():
    n = 10000
    support = _support([5, 2500, 9999], n)
    assert build_aligned_ranges(support, ((0, 3),)) == (
        AlignedRange(0, 3, 0, n, (0,)),)
    # no slices: the whole bucket is one dependency-free range
    empty = BucketSupport(torch.zeros(n, dtype=torch.uint8))
    whole = (AlignedRange(0, 0, 0, n, ()),)
    assert build_aligned_ranges(empty, ()) == whole
    assert validate_aligned_ranges(whole, empty, ())
    with pytest.raises(ValueError, match="dependency mismatch"):
        validate_aligned_ranges((AlignedRange(0, 0, 0, n, (0,)),), empty, ())


def test_aligned_ranges_refuse_empty_slices_and_ranges():
    n = 10000
    # slice 1 starts inside the first block: range 0 would be empty
    support = _support([3, 7, 900, 5000], n)
    with pytest.raises(ValueError, match="empty or unaligned"):
        build_aligned_ranges(support, ((0, 2), (2, 4)))
    # an empty slice has no completion event to depend on
    support = _support([5000, 7000], n)
    for bounds in (((0, 0), (0, 2)), ((0, 2), (2, 2)), ((0, 3), (3, 2))):
        with pytest.raises(ValueError, match="at least one selected"):
            build_aligned_ranges(support, bounds)
    # k == 1 under the equal-k split leaves slice 0 empty
    with pytest.raises(ValueError, match="at least one selected"):
        build_aligned_ranges(_support([5000], n), ((0, 0), (0, 1)))


def test_validate_aligned_ranges_rejects_tampering():
    n = 10000
    support = _support([5, 2500, 4095, 8200, 9500, 9999], n)
    bounds = ((0, 3), (3, 6))
    r0, r1 = build_aligned_ranges(support, bounds)

    def refused(ranges, msg, bnds=bounds):
        with pytest.raises(ValueError, match=msg):
            validate_aligned_ranges(tuple(ranges), support, bnds)

    replace = dataclasses.replace
    refused((), "must not be empty")
    refused((r0,), "one aligned range per slice")
    refused((r0, r1, r1), "one aligned range per slice")
    refused((r0, replace(r1, wait_slices=(1,))), "dependency mismatch")
    refused((r0, replace(r1, wait_slices=())), "dependency mismatch")
    refused((replace(r0, wait_slices=(0, 1)), r1), "dependency mismatch")
    refused((replace(r0, lo=1), r1), "dependency mismatch")
    refused((r0, replace(r1, hi=5)), "dependency mismatch")
    refused((r0, r1), "dependency mismatch", bnds=((0, 2), (2, 6)))
    refused((replace(r0, dense_hi=8191), replace(r1, dense_lo=8191)),
            "empty or unaligned")
    refused((replace(r0, dense_hi=0), replace(r1, dense_lo=0)),
            "empty or unaligned")
    refused((r0, replace(r1, dense_hi=n - RANGE_BLOCK)),
            "do not cover the complete bucket")
    refused((replace(r0, dense_hi=4096), r1), "widths do not sum")
