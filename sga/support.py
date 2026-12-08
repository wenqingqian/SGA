# Copyright (c) 2026, SGA framework contributors.
"""The Support object: which gradient coordinates are communicated this cycle.

The representation is settled: idx and mask are two
forms of the same support; the STORED form is the mask (the selection's
direct output, written into the engine's ping-pong pool), while the
position-sorted index array is derived lazily from it by ``compact_mask_u8``
and pooled on demand. Backends declare which form they consume. The
consistency machinery (layer-1 counts, layer-2 dual checksums) computes
directly from the MASK — chunked count/checksum kernels, no index
materialization — so both what is verified and what is communicated reduce
to the same underlying mask (and under shadow the idx is never materialized
at all).
"""

from dataclasses import dataclass, field
from typing import Optional

import torch

# Mask-compaction granularity: mask bytes processed per nonzero chunk. A
# full-mask nonzero on a 1.2B-element bucket allocates a fresh GB-scale
# int64 output every cycle; under expandable_segments those alloc/free
# cycles hit cuMemMap/cuMemSetAccess ioctl storms (multi-second stalls at
# mask-rebuild cadence). Chunking keeps
# the transient int64 outputs small enough for the caching allocator.
_MASK_COMPACT_CHUNK = 32 << 20
# Index/gather buffer growth granularity: 4M elements (16MB fp32).
_GATHER_BUF_CHUNK = 4 << 20


class IndexPool:
    """Grow-only int32 buffer shared across cycles for one bucket's idx.

    Reallocating the sorted-index array every cycle is the same allocator
    storm the compaction chunking avoids; the capacity only ever grows
    (rounded up to _GATHER_BUF_CHUNK) and consumers take buf[:k] views.

    Lifecycle constraint: growth REPLACES ``buf``, stranding prior
    ``buf[:k]`` views over freed storage — safe only because the engine
    drops a cycle's old Support before compaction can grow the pool, so
    nothing reads a dropped support's idx afterwards.
    """

    def __init__(self):
        self.buf: Optional[torch.Tensor] = None

    def get(self, k: int, device) -> torch.Tensor:
        if self.buf is None or self.buf.numel() < k or self.buf.device != device:
            cap = -(-k // _GATHER_BUF_CHUNK) * _GATHER_BUF_CHUNK
            if self.buf is not None and self.buf.device == device:
                cap = max(cap, self.buf.numel())  # never shrink
            self.buf = torch.empty(cap, dtype=torch.int32, device=device)
        return self.buf


def compact_mask_u8(mask_u8: torch.Tensor, pool: Optional[IndexPool] = None) -> torch.Tensor:
    """Sorted int32 indices of the set positions of ``mask_u8``.

    Bitwise equivalent to ``mask_u8.nonzero(as_tuple=True)[0].to(torch.int32)``
    (chunks are processed in order, so global ordering is preserved). Without
    a pool (small/unit-scale inputs) it is the plain one-shot nonzero; with
    one, counting is chunked (a whole-mask sum(dtype=int64) materializes a
    full int64 copy — 8 bytes/elem) and the result lives in the persistent
    grow-only buffer instead of a fresh allocation per cycle.

    Precondition: mask bytes must be exactly 0/1 (asserted against the
    count/fill agreement below).
    """
    n = mask_u8.numel()
    # int32 canonical indices: refuse oversized masks loudly instead of
    # wrapping silently. Guarded HERE too (eager activation-time compaction
    # runs earlier than any backend's own assert, so wrapped indices could
    # otherwise sit cached through the activate->sync window).
    assert n < 2 ** 31, f"int32 support indices assume < 2^31 elements, got {n}"
    if pool is None and n <= _MASK_COMPACT_CHUNK:
        return mask_u8.nonzero(as_tuple=True)[0].to(torch.int32)
    k = 0
    for s in range(0, n, _MASK_COMPACT_CHUNK):
        k += int(mask_u8[s:s + _MASK_COMPACT_CHUNK].sum().item())
    if pool is not None:
        buf = pool.get(k, mask_u8.device)
    else:
        buf = torch.empty(k, dtype=torch.int32, device=mask_u8.device)
    off = 0
    for s in range(0, n, _MASK_COMPACT_CHUNK):
        sub = mask_u8[s:s + _MASK_COMPACT_CHUNK].nonzero(as_tuple=True)[0]
        m = sub.numel()
        if m:
            buf[off:off + m].copy_(sub.add_(s))
            off += m
    # Count/fill disagreement is the 0/1 precondition failing: the count pass
    # SUMS bytes, so values > 1 would otherwise hand back uninitialized int32
    # slots as indices.
    assert off == k, (
        f"compact_mask_u8: mask bytes must be exactly 0/1 "
        f"(counted {k}, filled {off})"
    )
    return buf[:k]


def block_idx_from_mask(mask_u8: torch.Tensor, spans, x: int) -> torch.Tensor:
    """Block-start indices derived FROM THE MASK (single-source doctrine):
    one int32 entry per x-element block that has ANY set bit, per span.

    ``spans`` are the bucket's (start, end) param element spans, ascending
    and non-overlapping; blocks tile each span independently (a block never
    crosses a param boundary, so the tail block of a span can be short).
    The ANY rule (not ALL) keeps partial-block drift communicable: the
    mask-guarded block kernels transfer exactly the set bits of every
    listed block, so a drifted half-set block still reaches the wire.
    Sorted ascending by construction (spans ascending, blocks ascending
    within a span). With x == 1 the result equals ``compact_mask_u8``.
    """
    # int32 block starts: refuse oversized masks loudly instead of wrapping
    # silently. The element path's own guard (compact_mask_u8) never runs
    # here — block mode materializes block_idx INSTEAD of idx — so wrapped
    # starts would sit cached through the activate->sync window.
    assert mask_u8.numel() < 2 ** 31, (
        f"int32 block-start indices assume < 2^31 elements, "
        f"got {mask_u8.numel()}")
    outs = []
    prev_end = 0
    for start, end in spans:
        assert start >= prev_end, (
            f"spans must be ascending and non-overlapping, got span "
            f"starting at {start} after one ending at {prev_end}")
        prev_end = end
        n = end - start
        nb, rem = divmod(n, x)
        if nb:
            sel = mask_u8[start:start + nb * x].view(nb, x).any(dim=1)
            idx = sel.nonzero(as_tuple=True)[0]
        else:
            idx = torch.empty(0, dtype=torch.int64, device=mask_u8.device)
        if rem and bool(mask_u8[start + nb * x:end].any()):
            idx = torch.cat([idx, idx.new_tensor([nb])])
        if idx.numel():
            outs.append(idx.mul(x).add(start))
    if not outs:
        return torch.empty(0, dtype=torch.int32, device=mask_u8.device)
    return torch.cat(outs).to(torch.int32)


def block_desc_from_mask(mask_u8: torch.Tensor, spans, x: int) -> torch.Tensor:
    """Packed u32 descriptors derived FROM THE MASK (single-source
    doctrine): one int32 entry per selected block, ``head | tail_len``
    with the valid tail length in the low log2(x) bits (0 = complete
    block) — the v16 descriptor contract the nccl-sar fork's
    ``ncclSparseAllReduceBlockIndex`` decodes.

    Representable geometry (belt-asserted here, gated at attach):
    span starts x-aligned (so every head's low bits are free for the
    tail encoding) and every selected block's valid run fully set — a
    whole-run transfer must not put unselected elements on the wire.
    The selection produces exactly this geometry (histogram blocks tile
    each span from its start; a selected block is uniformly selected;
    the span-tail prefix rides its own short block), so the asserts are
    the belt against post-attach layout drift, not the primary gate.
    """
    # Pow2 >= 4 is the descriptor ABI floor: the tail encoding needs the
    # low log2(x) bits and the kernel decode needs blockShift >= 2 — any
    # other x would turn the alignment belt below into a misleading
    # refusal (or garbage descriptors), so refuse it up front.
    assert x & (x - 1) == 0 and x >= 4, (
        f"block_desc: block_size must be a power of two >= 4 "
        f"(the descriptor ABI floor), got {x}")
    heads = block_idx_from_mask(mask_u8, spans, x)
    if heads.numel() == 0:
        return heads
    heads64 = heads.to(torch.int64)
    # Span membership of every head: spans are ascending, and heads lie
    # within them by construction, so searchsorted lands the owning span.
    span_starts = torch.tensor([s for s, _ in spans], dtype=torch.int64,
                               device=mask_u8.device)
    span_ends = torch.tensor([e for _, e in spans], dtype=torch.int64,
                             device=mask_u8.device)
    owner = torch.searchsorted(span_starts, heads64, right=True) - 1
    valid = torch.clamp(span_ends[owner] - heads64, max=x)
    # Belt 1: x-aligned heads (span starts are x-aligned and full blocks
    # tile from them; a misaligned head would collide with the tail bits).
    assert not bool((heads64 & (x - 1)).any()), (
        f"block_desc: head not {x}-aligned (span starts must be "
        f"x-aligned at attach; layout drifted post-attach?)")
    # Belt 2: every selected block's valid run fully set — the descriptor
    # transfers whole runs, so a partial block would communicate
    # unselected elements.
    for start, end in spans:
        n = end - start
        nb = n // x
        if nb:
            full = mask_u8[start:start + nb * x].view(nb, x)
            partial = (full.any(dim=1) & ~full.all(dim=1)).any()
            assert not bool(partial), (
                f"block_desc: partially-selected {x}-block inside span "
                f"[{start}, {end}) — the descriptor contract transfers "
                "whole runs only (layout drifted post-attach?)")
        rem = n - nb * x
        if rem and bool(mask_u8[start + nb * x:end].any()):
            tail_set = bool(mask_u8[start + nb * x:end].all())
            assert tail_set, (
                f"block_desc: partially-selected tail block at span "
                f"[{start}, {end}) — the descriptor contract transfers "
                "whole runs only (layout drifted post-attach?)")
    tail = torch.where(valid < x, valid, torch.zeros_like(valid))
    return (heads64 | tail).to(torch.int32)


@dataclass
class BucketSupport:
    """Support for one gradient bucket, built from a selection decision."""

    # Element-level uint8 mask at bucket granularity (the selection output).
    mask_u8: torch.Tensor
    # Persistent grow-only idx pool for this bucket (engine-owned); None in
    # unit tests / small-scale use falls back to one-shot nonzero.
    idx_pool: Optional[IndexPool] = field(default=None, repr=False)
    # Number of selected elements (host int; derived once and cached — the
    # mask never changes within a cycle, so per-step rescans are pure waste).
    n_selected: Optional[int] = field(default=None, repr=False)
    # Block granularity of this support: 1 = element-level. > 1 means the
    # selection produced x-element contiguous blocks and a block-index form
    # exists (``block_idx``), derived from the mask + ``block_spans``.
    block_size: int = 1
    # (start, end) param element spans the blocks tile; required for the
    # lazy block_idx derivation when block_size > 1 (engine supplies them
    # from BucketState.param_spans).
    block_spans: Optional[list] = field(default=None, repr=False)
    # Canonical sorted int32 indices of the selected elements (derived lazily).
    _idx: torch.Tensor = field(default=None, repr=False)
    # Block-start indices (derived lazily from the mask via
    # ``block_idx_from_mask``); only materialized for idx-consuming backends.
    _block_idx: torch.Tensor = field(default=None, repr=False)
    # Packed u32 descriptors (derived lazily from the mask via
    # ``block_desc_from_mask``); only materialized for the nccl bb path.
    _block_desc: torch.Tensor = field(default=None, repr=False)
    # Midpoint split for two-slice pipelining (derived lazily, cached).
    _split: int = field(default=None, repr=False)
    # Block-idx midpoint split (the block path's ``split`` analog).
    _block_split: int = field(default=None, repr=False)
    # Merge-join directory table (derived lazily): table[j] ==
    # lower_bound(idx, j*1024). Lifetime = this cycle: idx is frozen once
    # built (the mask never changes within a cycle), so the table cannot
    # go stale. Lives HERE rather than in the optimizer so every record
    # of the bucket shares one build, amortized over the cycle's sparse
    # steps.
    _dir_table: torch.Tensor = field(default=None, repr=False)
    # Block-clip aligned ranges (derived lazily per communication bounds).
    # The support itself is the cycle: reselection creates a new object and
    # therefore a new cache, so no cross-cycle invalidation hook is needed.
    _clip_ranges: dict = field(default_factory=dict, repr=False)

    @property
    def count(self) -> int:
        return int(self.mask_u8.numel())

    def num_selected(self) -> int:
        """Number of selected elements (cached host int after first call).

        Counted in chunks: above the chunk size a single count_nonzero
        materializes an int64 copy (8 bytes/elem — GiB-scale on real
        models) on this torch build; below it the kernel stays fused.
        """
        if self.n_selected is None:
            m = self.mask_u8
            n = 0
            chunk = 1 << 26  # 64M
            for lo in range(0, m.numel(), chunk):
                n += int(torch.count_nonzero(m[lo:lo + chunk]).item())
            self.n_selected = n
        return self.n_selected

    @property
    def idx(self) -> torch.Tensor:
        if self._idx is None:
            self._idx = compact_mask_u8(self.mask_u8, self.idx_pool)
        return self._idx

    @property
    def block_idx(self) -> torch.Tensor:
        """Sorted int32 block-start indices (each entry heads a contiguous
        run of ``block_size`` elements, tail-short at span ends).

        Element granularity degenerates honestly: block_size 1 IS the
        element idx. Above 1 the form derives from the mask + the param
        spans (never an independent selection-side channel), so the mask
        stays the single source the consistency layers verify.
        """
        if self.block_size == 1:
            return self.idx
        if self._block_idx is None:
            if self.block_spans is None:
                raise ValueError(
                    "block_idx needs block_spans (param element spans) — "
                    "the engine supplies them at assembly; direct "
                    "construction with block_size > 1 must pass them")
            self._block_idx = block_idx_from_mask(
                self.mask_u8, self.block_spans, self.block_size)
        return self._block_idx

    @property
    def block_desc(self) -> torch.Tensor:
        """Sorted int32 packed descriptors ``head | tail_len`` (low
        log2(block_size) bits), the nccl-sar BlockIndex wire form.

        bb-layout nccl only (config validation refuses the degenerate
        combinations; the raises below are the direct-construction
        belt). Derived once per reselection at activation — never inside
        the hot step — and belt-checked against the v16 contract (x-
        aligned heads, whole-run selection).
        """
        if self.block_size == 1:
            raise ValueError(
                "block_desc needs block_size > 1 (layout bb); the "
                "descriptor form has no element-granular degeneration")
        if self._block_desc is None:
            if self.block_spans is None:
                raise ValueError(
                    "block_desc needs block_spans (param element spans) — "
                    "the engine supplies them at assembly; direct "
                    "construction with block_size > 1 must pass them")
            self._block_desc = block_desc_from_mask(
                self.mask_u8, self.block_spans, self.block_size)
        return self._block_desc

    @property
    def block_split(self) -> int:
        """Index into ``block_idx`` that splits it at the bucket midpoint."""
        if self._block_split is None:
            mid = self.mask_u8.numel() // 2
            self._block_split = int(torch.searchsorted(self.block_idx, mid)
                                    .item())
        return self._block_split

    @property
    def dir_table(self) -> torch.Tensor:
        """Merge-join directory table over ``idx`` (lazy, cached per cycle).

        Built by the optimizer plugin's kernel (lazy import: support must
        stay importable without the plugin package — the engine may run
        mask-path backends that never touch a table).
        """
        if self._dir_table is None:
            from sga.plugins.optimizer.adamw import build_dir_table
            self._dir_table = build_dir_table(self.idx, self.count)
        return self._dir_table

    def clip_ranges(self, bounds):
        """Immutable block-clip ranges for one communication partition.

        The cache key includes the bounds, while this support object supplies
        the cycle identity. Lazy backend import keeps support independent of
        the backend package during module import.
        """
        key = tuple(bounds)
        if key not in self._clip_ranges:
            from sga.backends.aligned_ranges import build_aligned_ranges
            self._clip_ranges[key] = build_aligned_ranges(
                self, key, include_compact=True)
        return self._clip_ranges[key]

    @property
    def split(self) -> int:
        """Index into ``idx`` that splits it at the bucket midpoint."""
        if self._split is None:
            mid = self.mask_u8.numel() // 2
            self._split = int(torch.searchsorted(self.idx, mid).item())
        return self._split


@dataclass
class Support:
    """Per-bucket support snapshot, active for exactly one cycle."""

    buckets: list  # [BucketSupport] aligned with the engine's bucket order
    _total_selected: Optional[int] = field(default=None, repr=False)

    @property
    def total_selected(self) -> int:
        """Total selected elements across buckets (cached; each per-bucket
        count itself caches on its BucketSupport)."""
        if self._total_selected is None:
            self._total_selected = sum(b.num_selected() for b in self.buckets)
        return self._total_selected

    @property
    def total_elements(self) -> int:
        return sum(b.count for b in self.buckets)
