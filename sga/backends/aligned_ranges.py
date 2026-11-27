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

# Dense block of the compact optimizer kernel: must equal ``_BLOCK_SIZE``
# in sga/plugins/optimizer/adamw.py.
RANGE_BLOCK = 1024


@dataclass(frozen=True)
class AlignedRange:
    """One slice's selected segment, its dense range and slice dependencies."""

    lo: int  # first index into idx / values of the slice
    hi: int  # end of the slice's idx / values segment
    dense_lo: int
    dense_hi: int
    wait_slices: tuple  # slices whose completion the range depends on

    @property
    def width(self) -> int:
        return self.dense_hi - self.dense_lo


def _wait_slices(i: int, nslices: int) -> tuple:
    return () if nslices == 0 else ((0,) if i == 0 else (i - 1, i))


def _fields(support, bounds):
    """``(lo, hi, dense_lo, dense_hi, wait_slices)`` of every range.

    No slices (an empty selection) yields one dependency-free range over
    the whole bucket.
    """
    idx = support.idx
    n = support.mask_u8.numel()
    k = idx.numel()
    if any(not 0 <= lo < hi <= k for lo, hi in bounds):
        raise ValueError(
            f"every slice must hold at least one selected coordinate: "
            f"{bounds} for k={k}")
    cuts = ([0]
            + [int(idx[lo].item()) // RANGE_BLOCK * RANGE_BLOCK
               for lo, _ in bounds[1:]]
            + [n])
    segments = bounds or ((0, 0),)
    return [(lo, hi, dense_lo, dense_hi, _wait_slices(i, len(bounds)))
            for i, ((lo, hi), (dense_lo, dense_hi))
            in enumerate(zip(segments, zip(cuts, cuts[1:])))]


def build_aligned_ranges(support, bounds) -> tuple:
    """One aligned dense range per slice of ``bounds``, covering the bucket.

    ``bounds[p]`` is slice p's ``[lo, hi)`` segment of ``support.idx``.
    Raises ValueError when a slice is empty or a range comes out empty.
    """
    bounds = tuple(bounds)
    ranges = tuple(AlignedRange(*f) for f in _fields(support, bounds))
    validate_aligned_ranges(ranges, support, bounds)
    return ranges


def validate_aligned_ranges(ranges, support, bounds) -> bool:
    """Check ``ranges`` against (support, bounds): one non-empty aligned
    range per slice, covering the bucket exactly once, each depending on
    its contributing slices. Raises ValueError on any violation."""
    if not ranges:
        raise ValueError("aligned ranges must not be empty")
    bounds = tuple(bounds)
    n = support.mask_u8.numel()
    actual = [(r.lo, r.hi, r.dense_lo, r.dense_hi, tuple(r.wait_slices))
              for r in ranges]
    expected = _fields(support, bounds)
    if len(actual) != len(expected):
        raise ValueError(
            f"one aligned range per slice is required: {len(actual)} "
            f"ranges for {len(expected)} slices")
    if any(dense_hi <= dense_lo or dense_lo % RANGE_BLOCK
           for _, _, dense_lo, dense_hi, _ in actual):
        raise ValueError(f"empty or unaligned ranges: {actual}")
    if actual[0][2] != 0 or actual[-1][3] != n:
        raise ValueError("aligned ranges do not cover the complete bucket")
    if sum(dense_hi - dense_lo for _, _, dense_lo, dense_hi, _ in actual) != n:
        raise ValueError(f"aligned widths do not sum to N={n}")
    if actual != expected:
        raise ValueError(
            f"aligned range/slice dependency mismatch: {actual} != {expected}")
    return True
