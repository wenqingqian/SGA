# Copyright (c) 2026, SGA framework contributors.
"""CPU tests for compact schedule resolution and aligned ranges.

The concurrent launch requires CUDA streams and live process groups.
"""

import dataclasses
import os
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sga import backend_timer
from sga.backends.aligned_ranges import (RANGE_BLOCK, AlignedRange,
                                         build_aligned_ranges,
                                         validate_aligned_ranges)
from sga.backends.torch_pipelined_index import (CompactLaunch,
                                                TorchPipelinedIndexBackend)
from sga.config import set_args
from sga.config.validation import sga_defaults, validate_sga_args
from sga.plugins.optimizer import adamw
from sga.support import BucketSupport

SUM = torch.distributed.ReduceOp.SUM


def _seed(**over):
    """Seed the sga singleton with the declared defaults plus ``over``."""
    set_args(SimpleNamespace(**{**sga_defaults(),
        "sga_backend_schedule": "serial", "sga_backend_join": "eager", **over}))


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

def test_schedule_defaults_to_concurrent_and_reads_the_request():
    set_args(SimpleNamespace(**sga_defaults()))
    backend = TorchPipelinedIndexBackend()
    assert backend.schedule_request == "concurrent"
    assert backend.resolved_schedule == "serial"
    _seed(sga_backend_schedule=None)
    assert TorchPipelinedIndexBackend().schedule_request == "concurrent"
    # the request alone does not select the schedule: nothing is prepared
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="concurrent")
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
    assert resolved(sga_backend_schedule="concurrent",
                    sga_backend_emission="auto") == "concurrent"
    for layout in ("er", "eb"):
        assert resolved(sga_backend_schedule="concurrent",
                        sga_backend_layout=layout) == "concurrent"
    # the pack/comm-overlap level: writeback rides the same twin pair (the
    # emit-to-dense arm of the concurrent schedule)
    assert resolved(sga_backend_schedule="concurrent",
                    sga_backend_emission="writeback") == "concurrent"
    # a prerequisite lost after construction is read at the next evaluation
    backend = _twin_backend(sga_backend_schedule="concurrent",
                            sga_backend_layout="er")
    assert _arm(backend, group=group)
    assert backend.resolve_schedule() == "concurrent"
    for attr, value in (("layout", "bb"), ("layout", "auto"), ("_slices", 3)):
        kept = getattr(backend, attr)
        setattr(backend, attr, value)
        assert backend.resolve_schedule() == "serial", attr
        setattr(backend, attr, kept)
    assert backend.resolve_schedule() == "concurrent"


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


def test_step_join_needs_the_deferred_request_and_the_concurrent_schedule():
    group = object()

    def resolved(**over):
        backend = _twin_backend(**{"sga_backend_layout": "er", **over})
        _arm(backend, group=group)
        assert backend.step_join is False              # not re-evaluated yet
        backend.resolve_schedule()
        return backend.resolved_schedule, backend.step_join

    # the schedule comes first: without it no join is deferred
    assert resolved() == ("serial", False)
    assert resolved(sga_backend_schedule="concurrent") == ("concurrent", False)
    assert resolved(sga_backend_schedule="concurrent",
                    sga_backend_join="eager") == ("concurrent", False)
    assert resolved(sga_backend_schedule="concurrent",
                    sga_backend_join="deferred") == ("concurrent", True)
    # a prerequisite lost after construction drops the join with the schedule
    backend = _twin_backend(sga_backend_schedule="concurrent",
                            sga_backend_layout="er",
                            sga_backend_join="deferred")
    assert _arm(backend, group=group)
    assert (backend.resolve_schedule(), backend.step_join) == \
        ("concurrent", True)
    for attr, value in (("_slices", 3), ("layout", "bb")):
        kept = getattr(backend, attr)
        setattr(backend, attr, value)
        assert (backend.resolve_schedule(), backend.step_join) == \
            ("serial", False), attr
        setattr(backend, attr, kept)
    # the schedule survives a writeback mutation, the deferred join does
    # not: writeback must be complete at the call's return
    backend.emission = "writeback"
    assert (backend.resolve_schedule(), backend.step_join) == \
        ("concurrent", False)
    backend.emission = "compact"
    assert (backend.resolve_schedule(), backend.step_join) == \
        ("concurrent", True)
    # with the pair gone the join goes with the schedule
    backend._twin_alt.clear()
    assert backend.resolve_schedule() == "serial"
    assert backend.step_join is False

    # nothing prepared: the request alone selects neither
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="concurrent", sga_backend_join="deferred")
    backend = TorchPipelinedIndexBackend()
    assert backend.join_request == "deferred"
    assert backend.resolve_schedule() == "serial"
    assert backend.step_join is False
    _seed(sga_backend_join=None, sga_backend_schedule="concurrent")
    assert TorchPipelinedIndexBackend().join_request == "optimizer"
    _seed(sga_backend_join="bogus")
    with pytest.raises(ValueError, match="eager.deferred.*'bogus'"):
        TorchPipelinedIndexBackend()


def test_allreduce_sparse_deferred_refused_without_the_join():
    torch.manual_seed(4)
    support = BucketSupport((torch.rand(4096) < 0.3).to(torch.uint8))
    grad = torch.randn(4096)
    # concurrent and deferred, but the call's group holds no pair
    backend = _twin_backend(sga_backend_schedule="concurrent",
                            sga_backend_layout="er",
                            sga_backend_join="deferred")
    prepared = _arm(backend)
    assert backend.resolve_schedule() == "concurrent"
    assert backend.step_join is True
    with pytest.raises(ValueError, match="deferred join"):
        backend.allreduce_sparse_deferred(grad, support, None, 1.0, SUM, key=0)
    # eager join: refused even on the prepared group
    eager = _twin_backend(sga_backend_schedule="concurrent",
                          sga_backend_layout="er", sga_backend_join="eager")
    assert _arm(eager) and eager.resolve_schedule() == "concurrent"
    with pytest.raises(ValueError, match="deferred join"):
        eager.allreduce_sparse_deferred(grad, support, prepared, 1.0, SUM,
                                        key=0)
    assert backend._pending == [] and eager._pending == []
    # accepted on the prepared group: without a device the launch records
    # no event, so nothing is withheld and the values are final
    active = support.mask_u8 > 0
    with _ReplicaWorld(world=2):
        g = grad.clone()
        out = backend.allreduce_sparse_deferred(g, support, prepared, 0.125,
                                                SUM, key=0)
    assert len(backend.pending_handles) == 1
    assert torch.equal(out, grad[active] * 2 * 0.125)
    assert torch.equal(g[active], torch.zeros_like(g[active]))
    assert torch.equal(g[~active], grad[~active])
    # nothing pending: the join is a no-op and needs no device
    backend.join_pending()
    backend.join_pending()


# ------------------------------------------ requests and their dependencies

_CONCURRENT = {"sga_backend_high_priority_group": True,
               "sga_backend_schedule": "concurrent"}
_DEFERRED = {**_CONCURRENT, "sga_backend_join": "deferred"}


def _namespace(**over):
    """Declared defaults plus ``over``, enabled on torch_pipelined_index,
    with the topology keys validate_runtime reads."""
    return SimpleNamespace(**{
        **sga_defaults(), "sga_enabled": True, "sga_score": "update",
        "sga_selection_method": "histogram",
        "sga_selection_histogram_mode": "balanced",
        "sga_selection_ratio_percent": 10.0,
        "sga_backend": "torch_pipelined_index", "train_iters": 1000,
        "pipeline_model_parallel_size": 1, "tensor_model_parallel_size": 1,
        "context_parallel_size": 1, "expert_model_parallel_size": 1,
        **over})


def _validated(**over):
    """``_namespace`` after the real config pass (layout 'auto' resolves)."""
    ns = _namespace(**over)
    validate_sga_args(ns)
    return ns


def _refused_both_ways(ns, needles):
    """The constructor belt and ``validate_runtime`` refuse the
    configuration ``ns`` carries, with one message; return it."""
    with pytest.raises(ValueError) as belt:
        set_args(ns)
        TorchPipelinedIndexBackend()
    mute = pytest.MonkeyPatch()
    mute.setattr(TorchPipelinedIndexBackend, "_require_supported",
                 lambda self: None)
    try:
        set_args(ns)
        backend = TorchPipelinedIndexBackend()        # built without the belt
    finally:
        mute.undo()
    with pytest.raises(ValueError) as hook:
        backend.validate_runtime(ns)
    assert str(hook.value) == str(belt.value)
    for needle in needles:
        assert needle in str(belt.value), needle
    return str(belt.value)


def test_concurrent_schedule_refused_without_its_dependencies():
    """``concurrent`` needs the high-priority group, two slices and an
    er/eb layout: each missing dependency refuses at construction and again
    in validate_runtime — plain mode included — naming the dependency, what
    was got, and sga_backend_schedule: serial. Compact is the
    validated-optimal emission, not a prerequisite: the writeback arm rides
    the same schedule (it is the pack/comm-overlap level)."""
    ns = _validated(**_CONCURRENT)
    set_args(ns)
    TorchPipelinedIndexBackend().validate_runtime(ns)       # accepted
    for over, got in (
            ({"sga_backend_high_priority_group": False},
             "sga_backend_high_priority_group=False"),
            ({"sga_backend_index_slices": 3}, "sga_backend_index_slices=3")):
        message = _refused_both_ways(_validated(**{**_CONCURRENT, **over}),
                                     ["element layout",
                                      got,
                                      "sga_backend_schedule: serial"])
        assert message.index("element layout") < \
            message.index(got) < message.index("sga_backend_schedule: serial")
    wb = _validated(**{**_CONCURRENT,
                       "sga_backend_emission": "writeback",
                       "sga_backend_join": "eager"})
    set_args(wb)
    TorchPipelinedIndexBackend().validate_runtime(wb)
    # the block layout never reaches the backend with compact emission
    # through validation: its refusal is the direct-construction belt
    _refused_both_ways(_namespace(**_CONCURRENT, sga_backend_layout="bb"),
                       ["sga_backend_layout='bb'",
                        "sga_backend_schedule: serial"])
    # plain transport with the serial request imposes nothing more
    ns = _validated(sga_backend_schedule="serial", sga_backend_join="eager")
    set_args(ns)
    TorchPipelinedIndexBackend().validate_runtime(ns)


def test_deferred_join_needs_compact_emission():
    """The deferred join is a compact-handoff contract: writeback scatters
    its values back and must be complete at the call's return."""
    _refused_both_ways(
        _validated(**{**_CONCURRENT, "sga_backend_emission": "writeback",
                      "sga_backend_join": "deferred"}),
        ["needs compact emission", "sga_backend_join: eager"])


def test_deferred_join_refused_without_its_dependencies():
    """``deferred`` needs the concurrent schedule and no backend timer;
    a timer configured after construction is caught by validate_runtime."""
    ns = _validated(**_DEFERRED)
    set_args(ns)
    TorchPipelinedIndexBackend().validate_runtime(ns)       # accepted
    _refused_both_ways(_validated(**{**_DEFERRED,
                                     "sga_backend_schedule": "serial"}),
                       ["needs sga_backend_schedule: concurrent",
                        "sga_backend_schedule='serial'",
                        "sga_backend_join: eager"])
    set_args(ns)
    backend = TorchPipelinedIndexBackend()                  # belt: no timer yet
    with tempfile.TemporaryDirectory() as td:
        backend_timer.configure(td, rank=0)
        try:
            with pytest.raises(ValueError, match="no sga_backend_timer") as e:
                backend.validate_runtime(ns)
            assert "sga_backend_timer active=True" in str(e.value)
            with pytest.raises(ValueError, match="no sga_backend_timer"):
                TorchPipelinedIndexBackend()
        finally:
            backend_timer.reset()
    backend.validate_runtime(ns)                            # timer off again


def test_validated_optimum_configuration_is_accepted():
    """The validated-optimal configuration through the real config pass:
    concurrent rides the high-priority twin transport with two slices,
    compact emission and the resolved er layout."""
    ns = _validated(**_CONCURRENT)
    assert (ns.sga_backend_layout, ns.sga_backend_index_slices,
            ns.sga_backend_join) == ("er", 2, "optimizer")
    set_args(ns)
    backend = TorchPipelinedIndexBackend()
    backend.validate_runtime(ns)
    assert backend.schedule_request == "concurrent"
    assert backend.resolved_schedule == "serial"            # nothing prepared
    assert backend.step_join is False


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


def test_writeback_concurrent_without_a_device_runs_serial():
    """The writeback arm's CUDA-only dispatch: a CPU bucket on a prepared
    pair takes the serial choreography to the same end state."""
    torch.manual_seed(7)
    n, world, factor = 4096, 3, 0.5
    mask = (torch.rand(n) < 0.3).to(torch.uint8)
    support = BucketSupport(mask)
    base = torch.randn(n)
    active = mask > 0
    backend = _twin_backend(sga_backend_schedule="concurrent",
                            sga_backend_layout="er",
                            sga_backend_emission="writeback",
                            sga_backend_join="eager")
    group = _arm(backend)
    assert backend.resolve_schedule() == "concurrent"
    with _ReplicaWorld(world):
        g = base.clone()
        out = backend.allreduce_sparse(g, support, group, factor, SUM, key=0)
    assert out is None
    assert torch.equal(g[active], base[active] * world * factor)
    assert torch.equal(g[~active], base[~active])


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

def test_range_block_is_the_compact_optimizer_block():
    assert RANGE_BLOCK == adamw._BLOCK_SIZE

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


def test_aligned_ranges_geometric_compact_bounds_cross_slice_boundaries():
    n = 10000
    support = _support([5, 2500, 8500, 9000, 9500, 9999], n)
    bounds = ((0, 3), (3, 6))
    r0, r1 = build_aligned_ranges(support, bounds, include_compact=True)
    # Coordinate 8500 belongs to communication slice 0 but dense range 1.
    assert r0 == AlignedRange(0, 3, 0, 8192, (0,), 0, 2)
    assert r1 == AlignedRange(3, 6, 8192, n, (0, 1), 2, 6)
    assert support.idx[r0.compact_lo:r0.compact_hi].tolist() == [5, 2500]
    assert support.idx[r1.compact_lo:r1.compact_hi].tolist() == [
        8500, 9000, 9500, 9999]
    assert validate_aligned_ranges((r0, r1), support, bounds)

    # A geometric range can be selected-empty even though its communication
    # slice is nonempty: its coefficient is then exactly one.
    empty = _support([1500, 1600], 4096)
    e0, e1 = build_aligned_ranges(empty, ((0, 1), (1, 2)), include_compact=True)
    assert (e0.compact_lo, e0.compact_hi) == (0, 0)
    assert (e1.compact_lo, e1.compact_hi) == (0, 2)
    assert e0.hi > e0.lo  # communication slice 0 still owns index 1500


def test_block_ranges_do_not_build_global_ranges_first(monkeypatch):
    support = _support([5, 2500, 8500, 9000], 10000)
    bounds = ((0, 2), (2, 4))
    handle = CompactLaunch(
        torch.randn(4), bounds, (None, None), None, support)
    ranges = handle.block_ranges
    assert handle._ranges is None
    assert handle._block_ranges is ranges
    assert [(r.compact_lo, r.compact_hi) for r in ranges] == [(0, 2), (2, 4)]

    # Later launches in the same support cycle reuse the immutable geometry.
    # A new support (reselection) or new bounds must compute fresh metadata.
    other = CompactLaunch(
        torch.randn(4), bounds, (None, None), None, support)
    def cache_miss(*_args, **_kwargs):
        raise AssertionError("cache miss")
    monkeypatch.setattr(
        "sga.backends.aligned_ranges.build_aligned_ranges", cache_miss)
    assert other.block_ranges is ranges
    reselected = BucketSupport(support.mask_u8.clone())
    with pytest.raises(AssertionError, match="cache miss"):
        CompactLaunch(
            torch.randn(4), bounds, (None, None), None, reselected).block_ranges
    with pytest.raises(AssertionError, match="cache miss"):
        CompactLaunch(
            torch.randn(4), ((0, 1), (1, 4)), (None, None), None,
            support).block_ranges


def test_block_ranges_reuse_existing_directory_table(monkeypatch):
    support = _support([5, 2500, 8500, 9000], 10000)
    bounds = ((0, 2), (2, 4))
    idx = support.idx
    from sga.plugins.optimizer.adamw import _DIR_STRIDE
    keys = torch.arange(0, 10000 + 2 * _DIR_STRIDE, _DIR_STRIDE,
                        dtype=idx.dtype)
    support._dir_table = torch.searchsorted(idx, keys)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("searchsorted ran despite the cached directory table")
    monkeypatch.setattr(torch, "searchsorted", forbidden)
    ranges = build_aligned_ranges(support, bounds, include_compact=True)
    assert [(r.compact_lo, r.compact_hi) for r in ranges] == [(0, 2), (2, 4)]
    assert validate_aligned_ranges(ranges, support, bounds)


def test_aligned_ranges_single_slice_and_empty_selection_have_compact_bounds():
    n = 10000
    support = _support([5, 2500, 9999], n)
    assert build_aligned_ranges(support, ((0, 3),), include_compact=True) == (
        AlignedRange(0, 3, 0, n, (0,), 0, 3),)
    empty = BucketSupport(torch.zeros(n, dtype=torch.uint8))
    assert build_aligned_ranges(empty, (), include_compact=True) == (
        AlignedRange(0, 0, 0, n, (), 0, 0),)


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
