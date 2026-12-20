#!/usr/bin/env python3
"""Ready-slice compact-optimizer consumption on the reference V2 schedule."""
from dataclasses import dataclass

import torch

from tpi_paths import SGA_ROOT, TPI_ROOT  # noqa: F401 - configures sys.path
from core.torch_pipeline_index_2 import TorchPipelineIndexV2
from sga.kernels import pack_selected
from sga.support import BucketSupport, compact_mask_u8


@dataclass
class SlicePlan:
    """One selected-value segment and its complete local dense update range."""

    lo: int
    hi: int
    dense_lo: int
    dense_hi: int
    support: BucketSupport

    @property
    def width(self):
        return self.dense_hi - self.dense_lo


def selected_bounds(k, slices):
    bounds = [(i * k // slices, (i + 1) * k // slices)
              for i in range(slices)]
    if any(hi <= lo for lo, hi in bounds):
        raise ValueError(f"empty slice for k={k}, slices={slices}: {bounds}")
    return bounds


def build_slice_plans(support, slices, build_tables=True):
    """Build disjoint dense ranges that cover the bucket exactly once.

    A local range starts at its own first selected coordinate and ends at the
    next slice's first selected coordinate.  The first range also owns the
    prefix and the last owns the suffix, so unselected coordinates receive
    the same momentum and weight-decay update as the full compact kernel.
    """
    idx = support.idx
    k = idx.numel()
    n = support.mask_u8.numel()
    bounds = selected_bounds(k, slices)
    first = [int(idx[lo].item()) for lo, _ in bounds]
    plans = []
    for i, (lo, hi) in enumerate(bounds):
        dense_lo = 0 if i == 0 else first[i]
        dense_hi = n if i + 1 == slices else first[i + 1]
        if not 0 <= dense_lo < dense_hi <= n:
            raise ValueError(
                f"invalid dense range [{dense_lo},{dense_hi}) for N={n}")
        local_idx = (idx[lo:hi] - dense_lo).contiguous()
        if local_idx.dtype != torch.int32:
            raise TypeError(f"local idx must be int32, got {local_idx.dtype}")
        local = BucketSupport(
            mask_u8=support.mask_u8[dense_lo:dense_hi], _idx=local_idx)
        if build_tables:
            local.dir_table  # noqa: B018 - lazy construction is setup work
        plans.append(SlicePlan(lo, hi, dense_lo, dense_hi, local))
    validate_slice_plans(plans, support, independent_compact=False)
    return plans


def validate_slice_plans(plans, support, independent_compact=True):
    """Check selected ownership, complete coverage and local mask identity."""
    n = support.mask_u8.numel()
    if not plans or plans[0].dense_lo != 0 or plans[-1].dense_hi != n:
        raise ValueError("dense ranges do not cover the complete bucket")
    for i, plan in enumerate(plans):
        if plan.dense_hi <= plan.dense_lo or plan.hi <= plan.lo:
            raise ValueError(f"empty or inverted plan {i}: {plan}")
        if i and plans[i - 1].dense_hi != plan.dense_lo:
            raise ValueError(f"gap or overlap before plan {i}")
        if plan.support.mask_u8.numel() != plan.width:
            raise ValueError(f"mask width mismatch in plan {i}")
        expected = support.idx[plan.lo:plan.hi] - plan.dense_lo
        if not torch.equal(plan.support.idx, expected):
            raise ValueError(f"selected-index ownership mismatch in plan {i}")
        if independent_compact:
            from_mask = compact_mask_u8(plan.support.mask_u8)
            if not torch.equal(from_mask, plan.support.idx):
                raise ValueError(f"local mask/index mismatch in plan {i}")
    if sum(plan.hi - plan.lo for plan in plans) != support.idx.numel():
        raise ValueError("selected segments do not cover global idx exactly once")
    if sum(plan.width for plan in plans) != n:
        raise ValueError("dense widths do not sum to N")
    return True


class TorchPipelineIndexV2SliceOpt(TorchPipelineIndexV2):
    """Reference V2 with compact AdamW consumption after each AR-ready event.

    The reference ``allreduce_sparse`` method remains inherited and is used by
    the paired control.  Only ``allreduce_sparse_sliceopt`` duplicates the V2
    launch loop so that the optimizer can be inserted after all ARs have been
    enqueued but before the final all-AR join.
    """

    def __init__(self, args):
        super().__init__(args)
        self.last_ar_done = []
        self.last_side_done = None

    def completion_events(self):
        events = list(self.last_ar_done)
        if self.last_side_done is not None:
            events.append(self.last_side_done)
        return events

    def _launch_compact(self, grad_data, support, comm_group,
                        gradient_scaling_factor, reduce_op, key, plans,
                        timing_events):
        if self.emission != "compact":
            raise ValueError("SliceOpt supports compact emission only")
        indices = support.idx
        k = indices.numel()
        buf = self._buf(key, k, grad_data.dtype, grad_data.device)
        factor = (float(gradient_scaling_factor)
                  if (reduce_op == torch.distributed.ReduceOp.SUM
                      and gradient_scaling_factor != 1.0) else 1.0)
        bounds = selected_bounds(k, self.slices)
        if bounds != [(p.lo, p.hi) for p in plans]:
            raise ValueError("slice plans do not match the V2 equal-k bounds")
        twins = self._twins
        if twins is None:
            raise RuntimeError("SliceOpt requires the prepared reference V2 twins")

        # Keep this launch sequence aligned with TorchPipelineIndexV2: pack0
        # on main, pack1 on side, later packs paced by same-parity AR events,
        # and every AR enqueued before any optimizer host work.
        main = torch.cuda.current_stream()
        side = self._side
        if side is None:
            side = self._side = torch.cuda.Stream()
        ar_streams = self._ar_streams
        ar_done = [None] * self.slices
        pack_ready = [None] * self.slices

        def pack(lo, hi):
            pack_selected(grad_data, indices[lo:hi], buf[lo:hi], factor)

        for i, (lo, hi) in enumerate(bounds):
            if i == 0:
                pack(lo, hi)
                event = torch.cuda.Event()
                event.record(main)
                pack_ready[0] = event
            elif i == 1:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    pack(lo, hi)
                    event = torch.cuda.Event()
                    event.record(side)
                pack_ready[1] = event
            else:
                side.wait_event(ar_done[i - 2])
                with torch.cuda.stream(side):
                    pack(lo, hi)
                    event = torch.cuda.Event()
                    event.record(side)
                pack_ready[i] = event
            parity = i % 2
            ar_streams[parity].wait_event(pack_ready[i])
            with torch.cuda.stream(ar_streams[parity]):
                work = torch.distributed.all_reduce(
                    buf[lo:hi], op=reduce_op, group=twins[parity],
                    async_op=True)
                work.wait()
                event = torch.cuda.Event(enable_timing=timing_events)
                event.record(ar_streams[parity])
            ar_done[i] = event

        side_done = torch.cuda.Event()
        side_done.record(side)
        self.last_ar_done = ar_done
        self.last_side_done = side_done
        return buf

    def allreduce_sparse_sliceopt(self, grad_data, support, comm_group,
                                  gradient_scaling_factor, reduce_op, key,
                                  plans, opt_slice, timing_events=False):
        if support.idx.numel() == 0:
            raise ValueError("the direct target has non-empty supports")
        if self.slices == 1:
            values = super().allreduce_sparse(
                grad_data, support, comm_group, gradient_scaling_factor,
                reduce_op, key)
            self.last_ar_done = []
            self.last_side_done = None
            opt_slice(plans[0], values)
            return values
        buf = self._launch_compact(
            grad_data, support, comm_group, gradient_scaling_factor,
            reduce_op, key, plans, timing_events)
        main = torch.cuda.current_stream()
        for plan, event in zip(plans, self.last_ar_done):
            main.wait_event(event)
            opt_slice(plan, buf[plan.lo:plan.hi])
        for event in self.last_ar_done:
            main.wait_event(event)
        main.wait_event(self.last_side_done)
        return buf[:support.idx.numel()]


def require_complete(events):
    """Fail if work that must precede the total stop event is still pending."""
    pending = [i for i, event in enumerate(events) if not event.query()]
    if pending:
        raise RuntimeError(f"pending work crossed total stop event: {pending}")
