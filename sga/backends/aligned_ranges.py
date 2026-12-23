# Copyright (c) 2026, SGA framework contributors.
"""1024-aligned dense ranges for slice-wise consumption of a compact sync.

A compact sync reduces the selected coordinates slice by slice (index
bounds into ``idx`` and the values view). A consumer that starts on an
early slice partitions the dense bucket at the block-aligned cut right
before each later slice's first selected coordinate, so every
compact-optimizer block runs the same global-coordinate merge-join as the
whole-bucket call. A cut can share its first block with the preceding
slice's tail, so range i depends on slices (i-1, i) and range 0 on
slice 0.
"""

from dataclasses import dataclass

import torch

# Dense block of the compact optimizer kernel: must equal ``_BLOCK_SIZE``
# in sga/plugins/optimizer/adamw.py.
RANGE_BLOCK = 1024


@dataclass(frozen=True)
class AlignedRange:
    """One dense range, its communication segment and slice dependencies."""

    lo: int  # first index into idx / values of the communication slice
    hi: int  # end of the communication slice's idx / values segment
    dense_lo: int
    dense_hi: int
    wait_slices: tuple  # slices whose completion the range depends on
    compact_lo: int = -1  # geometric norm interval (-1 when not requested)
    compact_hi: int = -1

    @property
    def width(self) -> int:
        return self.dense_hi - self.dense_lo


def _wait_slices(i: int, nslices: int) -> tuple:
    return () if nslices == 0 else ((0,) if i == 0 else (i - 1, i))


def _geometry(support, bounds):
    idx = support.idx
    n = support.mask_u8.numel()
    k = idx.numel()
    if any(not 0 <= lo < hi <= k for lo, hi in bounds):
        raise ValueError(
            f"every slice must hold at least one selected coordinate: "
            f"{bounds} for k={k}")
    return idx, n


def _fields_from_cuts(bounds, cuts, compact_cuts=None):
    segments = bounds or ((0, 0),)
    fields = []
    for i, ((lo, hi), (dense_lo, dense_hi)) in enumerate(
            zip(segments, zip(cuts, cuts[1:]))):
        field = (lo, hi, dense_lo, dense_hi, _wait_slices(i, len(bounds)))
        if compact_cuts is not None:
            field += (compact_cuts[i], compact_cuts[i + 1])
        fields.append(field)
    return fields


def _fields(support, bounds):
    """Communication and dense fields without geometric norm bounds."""
    idx, n = _geometry(support, bounds)
    cuts = ([0]
            + [int(idx[lo].item()) // RANGE_BLOCK * RANGE_BLOCK
               for lo, _ in bounds[1:]]
            + [n])
    return _fields_from_cuts(bounds, cuts)


def _block_fields(support, bounds):
    """Fields with geometric norm bounds from one combined device readback."""
    idx, n = _geometry(support, bounds)
    pivots = [idx[lo] for lo, _ in bounds[1:]]
    if pivots:
        dense = torch.cat((
            idx.new_zeros(1),
            torch.stack(pivots) // RANGE_BLOCK * RANGE_BLOCK,
            idx.new_tensor([n]),
        ))
    else:
        dense = idx.new_tensor([0, n])
    if support._dir_table is not None:
        # The optimizer's fine directory table already caches these lower
        # bounds at stride 1 << _DIR_SHIFT.  Dense cuts are RANGE_BLOCK
        # aligned (1024, a multiple of the table stride), so dividing by the
        # table stride indexes the exact lower_bound entry.  Reuse it when
        # present without forcing table creation on bisection/CPU paths.
        from sga.plugins.optimizer.adamw import _DIR_SHIFT
        compact = support._dir_table[dense >> _DIR_SHIFT]
    else:
        compact = torch.searchsorted(idx, dense)
    cuts, compact_cuts = torch.stack((dense, compact)).cpu().tolist()
    return _fields_from_cuts(bounds, cuts, compact_cuts)


def build_aligned_ranges(support, bounds, include_compact=False) -> tuple:
    """One aligned dense range per slice of ``bounds``, covering the bucket.

    ``bounds[p]`` is slice p's ``[lo, hi)`` segment of ``support.idx``.
    ``include_compact`` adds the geometric value interval used by block
    clipping, while retaining the communication segment in ``lo/hi``.
    Raises ValueError when a slice is empty or a range comes out empty.
    """
    bounds = tuple(bounds)
    if include_compact:
        fields = _block_fields(support, bounds)
        ranges = tuple(AlignedRange(*f) for f in fields)
        return _validate(ranges, support, bounds, fields)
    ranges = tuple(AlignedRange(*f) for f in _fields(support, bounds))
    validate_aligned_ranges(ranges, support, bounds)
    return ranges


def _validate(ranges, support, bounds, expected):
    if not ranges:
        raise ValueError("aligned ranges must not be empty")
    n = support.mask_u8.numel()
    actual = [(r.lo, r.hi, r.dense_lo, r.dense_hi, tuple(r.wait_slices))
              for r in ranges]
    expected_base = [f[:5] for f in expected]
    if len(actual) != len(expected_base):
        raise ValueError(
            f"one aligned range per slice is required: {len(actual)} "
            f"ranges for {len(expected_base)} slices")
    if any(dense_hi <= dense_lo or dense_lo % RANGE_BLOCK
           for _, _, dense_lo, dense_hi, _ in actual):
        raise ValueError(f"empty or unaligned ranges: {actual}")
    if actual[0][2] != 0 or actual[-1][3] != n:
        raise ValueError("aligned ranges do not cover the complete bucket")
    if sum(dense_hi - dense_lo for _, _, dense_lo, dense_hi, _ in actual) != n:
        raise ValueError(f"aligned widths do not sum to N={n}")
    if actual != expected_base:
        raise ValueError(
            f"aligned range/slice dependency mismatch: {actual} != {expected_base}")
    if expected and len(expected[0]) == 7:
        actual_compact = [(r.compact_lo, r.compact_hi) for r in ranges]
        expected_compact = [(f[5], f[6]) for f in expected]
        if actual_compact != expected_compact:
            raise ValueError(
                f"compact range/value mismatch: {actual_compact} != "
                f"{expected_compact}")
    return ranges


def validate_aligned_ranges(ranges, support, bounds) -> bool:
    """Validate dense coverage, dependencies and any present norm bounds."""
    if not ranges:
        raise ValueError("aligned ranges must not be empty")
    bounds = tuple(bounds)
    include_compact = any(r.compact_lo >= 0 or r.compact_hi >= 0
                          for r in ranges)
    expected = (_block_fields(support, bounds) if include_compact
                else _fields(support, bounds))
    _validate(ranges, support, bounds, expected)
    return True
