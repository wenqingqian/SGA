#!/usr/bin/env python3
"""Aligned dense-range optimizer consumption on the unchanged V2 schedule.

Unlike SliceOpt, every optimizer launch keeps the bucket-level idx/values and
directory table.  Dense cuts are aligned to the compact kernel's 1024-element
blocks, so each block executes the same global-coordinate merge-join as the
full sequential call.  A range that straddles an AR boundary explicitly waits
for both contributing slices.
"""
from dataclasses import dataclass

import torch

from sliceopt import (
    TorchPipelineIndexV2SliceOpt, require_complete, selected_bounds)

BLOCK = 1024


@dataclass
class AlignedPlan:
    """A selected segment, its global dense range and AR dependencies."""

    lo: int
    hi: int
    dense_lo: int
    dense_hi: int
    wait_slices: tuple

    @property
    def width(self):
        return self.dense_hi - self.dense_lo


def build_aligned_plans(support, slices):
    """Partition [0,N) at 1024-aligned cuts immediately before AR segments.

    Range zero ends before the first selected coordinate of AR slice one.
    Every later range can contain the preceding slice's tail inside its first
    block plus its own slice, hence the explicit ``(i-1, i)`` dependencies.
    """
    idx = support.idx
    n = support.mask_u8.numel()
    bounds = selected_bounds(idx.numel(), slices)
    cuts = [0]
    cuts.extend((int(idx[lo].item()) // BLOCK) * BLOCK
                for lo, _ in bounds[1:])
    cuts.append(n)
    if any(hi <= lo for lo, hi in zip(cuts, cuts[1:])):
        raise ValueError(
            f"aligned ranges are empty or inverted for N={n}, slices={slices}: "
            f"{cuts}; merge AR slices before using this candidate")
    plans = []
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        if lo % BLOCK:
            raise AssertionError(f"internal unaligned range start: {lo}")
        waits = (0,) if i == 0 else (i - 1, i)
        plans.append(AlignedPlan(bounds[i][0], bounds[i][1], lo, hi, waits))
    validate_aligned_plans(plans, support, bounds)
    return plans


def validate_aligned_plans(plans, support, bounds=None):
    """Prove complete coverage and exact AR dependencies from global indices."""
    idx = support.idx
    n = support.mask_u8.numel()
    if not plans:
        raise ValueError("aligned plans must not be empty")
    if bounds is None:
        bounds = selected_bounds(idx.numel(), len(plans))
    if len(plans) != len(bounds):
        raise ValueError("one aligned optimizer range per AR slice is required")
    cuts = [0]
    cuts.extend((int(idx[lo].item()) // BLOCK) * BLOCK
                for lo, _ in bounds[1:])
    cuts.append(n)
    expected = [
        (bounds[i][0], bounds[i][1], lo, hi,
         (0,) if i == 0 else (i - 1, i))
        for i, (lo, hi) in enumerate(zip(cuts, cuts[1:]))
    ]
    actual = [(p.lo, p.hi, p.dense_lo, p.dense_hi, tuple(p.wait_slices))
              for p in plans]
    if actual != expected:
        raise ValueError(f"aligned plan/AR dependency mismatch: {actual} != {expected}")
    if any(dense_hi <= dense_lo or dense_lo % BLOCK
           for _, _, dense_lo, dense_hi, _ in expected):
        raise ValueError(f"empty or unaligned ranges: {expected}")
    if plans[0].dense_lo != 0 or plans[-1].dense_hi != n:
        raise ValueError("aligned ranges do not cover the complete bucket")
    if sum(plan.width for plan in plans) != n:
        raise ValueError("aligned widths do not sum to N")
    return True


class TorchPipelineIndexV2AlignedOpt(TorchPipelineIndexV2SliceOpt):
    """V2 with global-table compact AdamW launched on aligned dense ranges."""

    def allreduce_sparse_alignedopt(self, grad_data, support, comm_group,
                                    gradient_scaling_factor, reduce_op, key,
                                    plans, opt_range, timing_events=False):
        if support.idx.numel() == 0:
            raise ValueError("the direct target has non-empty supports")
        if len(plans) != self.slices:
            raise ValueError("aligned plans must be built for the frozen slice count")
        bounds = selected_bounds(support.idx.numel(), self.slices)
        buf = self._launch_compact(
            grad_data, support, comm_group, gradient_scaling_factor,
            reduce_op, key, plans, timing_events)
        main = torch.cuda.current_stream()
        for plan in plans:
            for slice_index in plan.wait_slices:
                main.wait_event(self.last_ar_done[slice_index])
            opt_range(plan, buf)
        for event in self.last_ar_done:
            main.wait_event(event)
        main.wait_event(self.last_side_done)
        return buf[:support.idx.numel()]


__all__ = [
    "AlignedPlan", "BLOCK", "TorchPipelineIndexV2AlignedOpt",
    "build_aligned_plans", "require_complete", "validate_aligned_plans",
]
