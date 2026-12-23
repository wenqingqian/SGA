# Copyright (c) 2026, SGA framework contributors.
"""The SGA AdamW optimizer template (kernels ported from an earlier
internal scheme).

The AdamW update is split so the weight-update direction can be materialized:

    update = weight_decay * w + (m / bias1) / (sqrt(v / bias2) + eps)

One fused kernel pass per record on EVERY step — m/v update at every
coordinate (sparse steps: masked-out coords contribute a zero gradient,
momentum keeps decaying) and the apply ``w -= lr * update`` ALWAYS fused
(single arithmetic implementation, no Python-side second pass):

- Sparse steps (EMIT_MODE=-1): masked m/v update + fused apply, with the
  clip coeff multiplied in-register. Writeback-emission backends keep the
  selective buffer reset fused post-commit — communicated
  positions store 0, and on the pre-boundary step with ``residual_mean``
  the non-topk positions store their residual times the fp32 host
  reciprocal of the fold window; on all other sparse steps the grad
  buffer outside the mask is untouched so the residual keeps accumulating.
  Compact-emission backends never touch the grad buffer here:
  the pack kernel already zeroed the communicated positions at grad_sync
  time, the commit reads (idx, values) via merge-join, and the fold step
  alone re-reads the residual at inactive coords.
- Full steps (EMIT_MODE>=0, the _TRITON_SCORE_MAP id of the configured score):
  the same pass additionally materializes the score into the fp32 main grads
  (the reselection reads it from there). The grad buffer ALIASES the DDP
  bucket's fp32 grad storage (megatron: main_param.grad =
  model_param.main_grad.float() is an identity view for fp32 buckets), so
  the write lands in the bucket where the residual lives. Safety is purely
  ORDER-based, and the invariant holds: on a full step the residual was just
  fully communicated; the engine reads the score views BEFORE the engine-side
  reset zeroes them; only after that does the selection read the
  still-materialized score (the optimizer->score handoff).

Score math is defined by the score registry (sga/plugins/scores.py); the
kernel branches here are its online materialization, spelled as bare ints
with name comments (Triton takes compile-time ints only) and pinned against
the torch reference by tests/test_kernels_gpu.py. The torch reference path
lives in adamw_torch.py (physical isolation: this file is Triton + dispatch
only); CPU unit tests keep working without Triton.

Reset contract (SgaAdamW.reset): sparse steps do NOTHING to the grad buffer
— the fused kernel already cleared the communicated positions (and folded
the residual when configured); zeroing again would destroy the accumulating
residual. Degenerate mask-less buckets and full steps zero everything.
"""

import math
from collections import OrderedDict
from typing import Optional

import torch

from sga.config import get_args
from sga.plugins.optimizer.adamw_torch import grad_correct_torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False


# Score name -> the kernel's compile-time EMIT_MODE branch. One dict, three
# duties: the name→int mapping for the kernel launch, the loud
# "registered but no kernel branch" refusal (unknown names raise through it
# at optimizer construction — a missing branch would otherwise silently
# skip the score materialization and training would run on wrong numerics),
# and the human-readable branch inventory kept next to the kernel's own
# if-chain (same file, same edit). Adding an online score: registry entry
# (scores.py) + kernel branch + one line here AND in adams.py's twin map
# (every template's map must carry the name).
_TRITON_SCORE_MAP = {
    "update": 0,   # wd*w + U(g), signed — the default topk input
    "abs_g": 1,    # |g| of the committed gradient
    "abs_m": 2,    # |m| of the pre-commit first moment
    "coi": 3,      # |U(g) - U(0)|
}

_BLOCK_SIZE = 1024

# Compact merge-join directory-table granularity. A fine table at stride 16
# bounds each lane's lower_bound to <= 16 sorted indices, so the lane search
# takes only 5 vector rounds instead of 11 over a 1024-element block. This is
# a substantial win on DCU (wave64, Triton/HIP): the 1024-lane gather-search
# loop was the compact kernel's hotspot there. The table is cheap to build
# (~4 ms at 1.2B elements) and lives once per selection cycle.
_DIR_SHIFT = 4
_DIR_STRIDE = 1 << _DIR_SHIFT
_DIR_LB_DEPTH = _DIR_SHIFT + 1

# Per-128-coordinate sub-block local-rank byte lookup for compact AdamW.
# For sub-block sb covering 128 consecutive coordinates, entry `byte[c]` is 0
# when coordinate c is unselected, else (1 + 0-based rank of c among selected
# coordinates in sub-block sb), which fits in uint8 since the rank is <= 127.
# `base_minus1[sb] = lower_bound(idx, sb*128) - 1`, so the global position of c
# in idx/values is exactly `base_minus1[sb] + byte[c]` with no search loop.
_SLOT_SUB_SHIFT = 7
_SLOT_BLOCK_SIZE = 2048
_SLOT_CACHE_MAX = 2
_SLOT_LOOKUP_CACHE = OrderedDict()


if _HAS_TRITON:

    @triton.jit
    def _grad_correct_kernel(
        param_ptr, grad_ptr, m_ptr, v_ptr, mask_ptr,
        lr, beta1, beta2, eps, weight_decay,
        bias_correction1, bias_correction2,
        coeff, inv_interval, lr_inactive,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
        HAS_MASK: tl.constexpr,
        EMIT_MODE: tl.constexpr,
        APPLY_COEFF: tl.constexpr,
        CLEAR: tl.constexpr,
        FOLD: tl.constexpr,
        LR_SPLIT: tl.constexpr,
    ):
        """AdamW m/v update + fused apply, with full-step score emission.

        EMIT_MODE is the _TRITON_SCORE_MAP branch id as a compile-time
        int: -1 = sparse
        (masked commit), >=0 = full step (score materialized into the grad
        buffer). Both paths apply ``w -= lr * update`` in this same pass.

        Sparse-step fusion (CLEAR/APPLY_COEFF/FOLD are sparse-only,
        the dispatch refuses them on full steps; bitwise contract:
        see adamw_grad_correct):
        - APPLY_COEFF: the clip coeff multiplies the loaded grad in-register.
        - CLEAR: active positions store 0 after use; nothing reads the grad
          buffer between this kernel and the next backward's accumulation.
        - FOLD: inactive positions store grad*inv_interval (the host fp32
          reciprocal). Needs the raw grad at inactive positions, so the
          load widens to full-valid only on fold steps (once per period at
          most) — the m/v commit still sees zero there (``grad =
          where(active, raw, 0)``); the residual enters the optimizer only
          via the boundary full step.

        Full-step dual-lr (LR_SPLIT, full steps with a mask only — the
        dispatch refuses the combination otherwise): the boundary commits
        the merged buffer (g + residual) at EVERY coordinate — the load is
        full-valid, the mask never gates the m/v commit or the emitted
        score — and the mask gates only the apply: active coords step at
        ``lr``, inactive coords (the never-communicated tail) at
        ``lr_inactive = lr * full_sync_inactive_lr_scale``. The split
        multiplies OUTSIDE the AdamW normalization, so the tail
        displacement is exactly proportional to the scale (immune to the
        per-coordinate scale invariance that would cancel a prescale).
        """
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offsets < n_elements

        if HAS_MASK:
            mask_val = tl.load(mask_ptr + offsets, mask=valid, other=0)
            active = valid & (mask_val > 0)
        else:
            active = valid

        if FOLD:
            # Fold needs the raw residual at inactive coords for the store,
            # but the m/v commit must still see ZERO there (the residual
            # enters m only at the boundary full step).
            raw = tl.load(grad_ptr + offsets, mask=valid, other=0.0)
            grad = tl.where(active, raw, 0.0)
        elif LR_SPLIT:
            grad = tl.load(grad_ptr + offsets, mask=valid, other=0.0)
        else:
            grad = tl.load(grad_ptr + offsets, mask=active, other=0.0)
        if APPLY_COEFF:
            grad = tl.where(active, grad * coeff, grad)

        param = tl.load(param_ptr + offsets, mask=valid, other=0.0)
        m = tl.load(m_ptr + offsets, mask=valid, other=0.0)
        v = tl.load(v_ptr + offsets, mask=valid, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * grad
        v_new = beta2 * v + (1.0 - beta2) * grad * grad
        m_hat = m_new / bias_correction1
        v_hat = v_new / bias_correction2

        update = weight_decay * param + m_hat / (tl.sqrt(v_hat) + eps)

        if EMIT_MODE == 1:
            # abs_g: |g| of the gradient being committed this step.
            score = tl.abs(grad)
        elif EMIT_MODE == 2:
            # abs_m: |m| of the PRE-commit momentum.
            score = tl.abs(m)
        elif EMIT_MODE == 3:
            # coi: |U(g) - U(0)| with the PRE-commit moments; the weight-decay
            # term cancels in the difference. m/v are read, not yet mutated.
            u_0 = (beta1 * m / bias_correction1) / (
                tl.sqrt(beta2 * v / bias_correction2) + eps
            )
            score = tl.abs(m_hat / (tl.sqrt(v_hat) + eps) - u_0)

        tl.store(m_ptr + offsets, m_new, mask=valid)
        tl.store(v_ptr + offsets, v_new, mask=valid)
        if EMIT_MODE >= 0:
            if EMIT_MODE == 0:
                # update: the signed update itself is the materialized score.
                tl.store(grad_ptr + offsets, update, mask=valid)
            else:
                # Named score: it takes over the grad buffer; the reselection
                # reads it from there exactly like the default update score.
                tl.store(grad_ptr + offsets, score, mask=valid)
        else:
            if CLEAR:
                tl.store(
                    grad_ptr + offsets,
                    tl.zeros([BLOCK_SIZE], tl.float32), mask=active,
                )
            if FOLD:
                inactive = valid & (mask_val == 0)
                tl.store(
                    grad_ptr + offsets, raw * inv_interval, mask=inactive,
                )
        # Fused apply on every path (sparse: masked-out coords loaded grad=0,
        # so their update is the pure weight-decay/momentum drift). LR_SPLIT
        # (full steps only): the never-communicated tail steps at
        # lr_inactive while the communicated coords keep lr. The split
        # multiplies the WHOLE update, weight-decay term included — the
        # tail's decay displacement scales with it (scale 0 freezes the
        # tail entirely, decay included; the test pins this bitwise).
        if LR_SPLIT:
            param = param - tl.where(active, lr, lr_inactive) * update
        else:
            param = param - lr * update
        tl.store(param_ptr + offsets, param, mask=valid)


    @triton.jit
    def _grad_correct_compact_kernel(
        param_ptr, grad_ptr, m_ptr, v_ptr, idx_ptr, val_ptr,
        lr, beta1, beta2, eps, weight_decay,
        bias_correction1, bias_correction2,
        coeff, inv_interval,
        rec_start, n_elements, k_total,
        BLOCK_SIZE: tl.constexpr, SEARCH_DEPTH: tl.constexpr,
        LANE_DEPTH: tl.constexpr,
        APPLY_COEFF: tl.constexpr, FOLD: tl.constexpr,
    ):
        """Compact-emission grad-correct: merge-join against the bucket-level
        sorted idx/values.

        The record's selected positions form a contiguous segment of the
        sorted bucket idx, which is globally sorted AND unique — uniqueness
        comes from idx's producer ``compact_mask_u8`` (sga/support.py: its
        per-chunk ``nonzero`` construction emits each set coordinate once,
        and its count/fill assert pins the mask bytes to exactly 0/1); the
        pack step only consumes idx. Per block (coords [c0, c0+BLOCK)): two
        lower_bounds on the full idx bracket the segment [p, q), and
        q <= min(k_total, p + BLOCK) follows from dedup plus window width
        alone — idx holds at most one entry per coordinate and the window
        [c0, c1) is exactly BLOCK wide, so at most BLOCK entries can lie
        inside it. The per-lane search therefore runs L1-resident and
        the second lower_bound is bounded to [p, min(k, p+BLOCK)] instead
        of [p, k] (the unbounded form walked ~log2(k) dependent
        scalar loads per block and was the merge-join hotspot). All bisection
        midpoints are overflow-safe (a + (b-a)//2): the naive (a+b)//2
        wraps int32 once the sum exceeds 2^31, i.e. k_total > 2^30.
        No CLEAR branch by design: the pack kernel zeroed the communicated
        positions at grad_sync time. FOLD keeps the full sequential grad
        read — the residual it folds lives at inactive coords only, which
        the compact buffer does not carry. The m/v/param arithmetic is
        statement-identical to the masked kernel; ulp-level (FMA
        contraction per compilation), never bitwise, vs it — same binary
        reruns are bitwise-stable.
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < n_elements
        coords = rec_start + offs

        c0 = rec_start + pid * BLOCK_SIZE
        c1 = c0 + BLOCK_SIZE
        a = 0
        b = k_total
        for _ in tl.static_range(SEARCH_DEPTH):
            run = a < b
            mid = a + (b - a) // 2
            mv = tl.load(idx_ptr + mid, mask=run, other=2147483647)
            a = tl.where(run & (mv < c0), mid + 1, a)
            b = tl.where(run & (mv >= c0), mid, b)
        p = a
        a = p
        # Block-subset upper bound: dedup + the BLOCK-wide coordinate window
        # cap q - p at BLOCK, so ~log2(BLOCK) active rounds converge here.
        # Do NOT widen back to k_total — a pure performance regression
        # (the bound cut ~28 active scalar rounds to <= 10) that stays
        # mathematically correct, so no test would catch it.
        b = tl.minimum(k_total, p + BLOCK_SIZE)
        for _ in tl.static_range(SEARCH_DEPTH):
            run = a < b
            mid = a + (b - a) // 2
            mv = tl.load(idx_ptr + mid, mask=run, other=2147483647)
            a = tl.where(run & (mv < c1), mid + 1, a)
            b = tl.where(run & (mv >= c1), mid, b)
        q = a

        la = tl.zeros([BLOCK_SIZE], tl.int32) + p
        lb = tl.zeros([BLOCK_SIZE], tl.int32) + q
        for _ in tl.static_range(LANE_DEPTH):
            run = la < lb
            mid = la + (lb - la) // 2
            mv = tl.load(idx_ptr + mid, mask=run, other=2147483647)
            take = run & (mv < coords)
            la = tl.where(take, mid + 1, la)
            lb = tl.where(run & (~take), mid, lb)
        inseg = la < q
        fidx = tl.load(idx_ptr + la, mask=inseg, other=-1)
        found = valid & inseg & (fidx == coords)
        write_mask = valid
        val = tl.load(val_ptr + la, mask=found, other=0.0)
        grad = tl.where(found, val, 0.0)
        if APPLY_COEFF:
            grad = tl.where(found, grad * coeff, grad)

        if FOLD:
            raw = tl.load(grad_ptr + offs, mask=valid, other=0.0,
                          eviction_policy="evict_first")

        param = tl.load(param_ptr + offs, mask=write_mask, other=0.0,
                        eviction_policy="evict_first")
        m = tl.load(m_ptr + offs, mask=write_mask, other=0.0,
                    eviction_policy="evict_first")
        v = tl.load(v_ptr + offs, mask=write_mask, other=0.0,
                    eviction_policy="evict_first")

        m_new = beta1 * m + (1.0 - beta1) * grad
        v_new = beta2 * v + (1.0 - beta2) * grad * grad
        m_hat = m_new / bias_correction1
        v_hat = v_new / bias_correction2
        update = weight_decay * param + m_hat / (tl.sqrt(v_hat) + eps)

        tl.store(m_ptr + offs, m_new, mask=write_mask,
                 eviction_policy="evict_first")
        tl.store(v_ptr + offs, v_new, mask=write_mask,
                 eviction_policy="evict_first")
        if FOLD:
            tl.store(grad_ptr + offs, raw * inv_interval,
                     mask=valid & (~found), eviction_policy="evict_first")
        param = param - lr * update
        tl.store(param_ptr + offs, param, mask=write_mask,
                 eviction_policy="evict_first")

    @triton.jit
    def _build_dir_table_kernel(
        idx_ptr, table_ptr, k_total, n_table,
        W: tl.constexpr, STRIDE: tl.constexpr, DEPTH: tl.constexpr,
    ):
        """Directory table: table[j] == lower_bound(idx, j*STRIDE).

        Each table entry is an INDEPENDENT per-lane bisection over
        [0, k_total] (no cross-lane reduction, no atomics) — W entries per
        program, DEPTH = bit_length(k_total + 1) rounds, the same
        full-depth formula the plain compact kernel's first search uses.
        Overflow-safe midpoints (a + (b-a)//2) throughout.
        """
        pid = tl.program_id(0)
        j = pid * W + tl.arange(0, W)
        jv = j < n_table
        key = j * STRIDE
        a = tl.zeros([W], dtype=tl.int32)
        b = tl.zeros([W], dtype=tl.int32) + k_total
        for _ in tl.static_range(DEPTH):
            run = a < b
            mid = a + (b - a) // 2
            mv = tl.load(idx_ptr + mid, mask=run & jv, other=2147483647)
            a = tl.where(run & (mv < key), mid + 1, a)
            b = tl.where(run & (mv >= key), mid, b)
        tl.store(table_ptr + j, a, mask=jv)

    @triton.jit
    def _grad_correct_compact_table_kernel(
        param_ptr, grad_ptr, m_ptr, v_ptr, idx_ptr, val_ptr, tab_ptr,
        lr, beta1, beta2, eps, weight_decay,
        bias_correction1, bias_correction2,
        coeff, inv_interval,
        rec_start, n_elements, k_total,
        BLOCK_SIZE: tl.constexpr, SUB_SHIFT: tl.constexpr,
        LB_DEPTH: tl.constexpr,
        APPLY_COEFF: tl.constexpr, FOLD: tl.constexpr,
    ):
        """Fine-table merge-join (compact_search=table).

        Same contract as _grad_correct_compact_kernel — same records, same
        idx/values, same found set — with a fine directory table at stride
        ``1 << SUB_SHIFT``: each lane looks up the bracket for its own
        fine sub-block [j*STRIDE, (j+1)*STRIDE), which holds at most STRIDE
        sorted selected indices. LB_DEPTH = SUB_SHIFT + 1 vector rounds
        then pin the lane's lower_bound exactly (unique fixed point, as in
        the coarser table form) — on DCU wave64 this cuts the compact
        kernel's gather-search rounds from 11 to 5 versus a 1024-block
        table, making compact AdamW faster than the masked path.

        The table is a per-cycle lazy derived field of BucketSupport built
        from frozen idx; entries at keys >= the last coordinate hold k
        (searchsorted 'left' convention) and n_table covers the last
        sub-block's +1 lookup plus one sentinel slot. The m/v/param
        arithmetic is statement-identical to the masked kernel.
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < n_elements
        coords = rec_start + offs

        sub = coords >> SUB_SHIFT
        t0 = tl.load(tab_ptr + sub, mask=valid, other=0)
        t1 = tl.load(tab_ptr + sub + 1, mask=valid, other=0)
        la = t0
        lb = t1
        for _ in tl.static_range(LB_DEPTH):
            run = valid & (la < lb)
            mid = la + (lb - la) // 2
            mv = tl.load(idx_ptr + mid, mask=run & (mid < k_total),
                         other=2147483647)
            take = run & (mv < coords)
            la = tl.where(take, mid + 1, la)
            lb = tl.where(run & (~take), mid, lb)
        inseg = valid & (la < t1) & (la < k_total)
        fidx = tl.load(idx_ptr + la, mask=inseg, other=-1)
        found = valid & inseg & (fidx == coords)
        write_mask = valid
        val = tl.load(val_ptr + la, mask=found, other=0.0)
        grad = tl.where(found, val, 0.0)
        if APPLY_COEFF:
            grad = tl.where(found, grad * coeff, grad)

        if FOLD:
            raw = tl.load(grad_ptr + offs, mask=valid, other=0.0)

        param = tl.load(param_ptr + offs, mask=write_mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=write_mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=write_mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * grad
        v_new = beta2 * v + (1.0 - beta2) * grad * grad
        m_hat = m_new / bias_correction1
        v_hat = v_new / bias_correction2
        update = weight_decay * param + m_hat / (tl.sqrt(v_hat) + eps)

        tl.store(m_ptr + offs, m_new, mask=write_mask)
        tl.store(v_ptr + offs, v_new, mask=write_mask)
        if FOLD:
            tl.store(grad_ptr + offs, raw * inv_interval,
                     mask=valid & (~found))
        param = param - lr * update
        tl.store(param_ptr + offs, param, mask=write_mask)


    @triton.jit
    def _build_slot_lookup_kernel(
        idx_ptr, tab_ptr, byte_ptr, base_ptr,
        k_total, n_table, n_sb_total,
        SUB_SHIFT: tl.constexpr, DIR_SHIFT: tl.constexpr,
    ):
        """Build sub-block rank bytes and global-base offsets from idx/brackets."""
        SB_WIDTH: tl.constexpr = 1 << SUB_SHIFT
        TAB_STEP: tl.constexpr = SB_WIDTH >> DIR_SHIFT
        r = tl.arange(0, SB_WIDTH)
        for it in range(32):
            sb = tl.program_id(0) * 32 + it
            if sb < n_sb_total:
                j0 = sb * TAB_STEP
                j1 = j0 + TAB_STEP
                t0 = tl.load(tab_ptr + j0, mask=j0 < n_table, other=k_total)
                t1 = tl.load(tab_ptr + j1, mask=j1 < n_table, other=k_total)
                tl.store(base_ptr + sb, t0 - 1)
                m = r < (t1 - t0)
                sel = tl.load(idx_ptr + t0 + r, mask=m, other=0)
                tl.store(byte_ptr + sel, (r + 1).to(tl.uint8), mask=m)

    @triton.jit
    def _grad_correct_slot_kernel(
        param_ptr, grad_ptr, m_ptr, v_ptr, val_ptr, byte_ptr, base_ptr,
        lr, beta1, beta2, eps, weight_decay,
        bias_correction1, bias_correction2,
        coeff, inv_interval,
        rec_start, n_elements,
        BLOCK_SIZE: tl.constexpr, SUB_SHIFT: tl.constexpr,
        APPLY_COEFF: tl.constexpr, FOLD: tl.constexpr,
    ):
        """Compact AdamW using precomputed per-sub-block rank bytes."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < n_elements
        coords = rec_start + offs

        byte_word = tl.load(byte_ptr + (coords >> 2), mask=valid, other=0)
        byte = (byte_word >> ((coords & 3) * 8)) & 0xFF
        base = tl.load(base_ptr + (coords >> SUB_SHIFT), mask=valid, other=0)
        found = valid & (byte != 0)
        pos = base + byte.to(tl.int32)
        val = tl.load(val_ptr + pos, mask=found, other=0.0)
        grad = tl.where(found, val, 0.0)
        if APPLY_COEFF:
            grad = tl.where(found, grad * coeff, grad)

        write_mask = valid
        if FOLD:
            raw = tl.load(grad_ptr + offs, mask=valid, other=0.0)

        param = tl.load(param_ptr + offs, mask=write_mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=write_mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=write_mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * grad
        v_new = beta2 * v + (1.0 - beta2) * grad * grad
        m_hat = m_new / bias_correction1
        v_hat = v_new / bias_correction2
        update = weight_decay * param + m_hat / (tl.sqrt(v_hat) + eps)

        tl.store(m_ptr + offs, m_new, mask=write_mask)
        tl.store(v_ptr + offs, v_new, mask=write_mask)
        if FOLD:
            tl.store(grad_ptr + offs, raw * inv_interval,
                     mask=valid & (~found))
        param = param - lr * update
        tl.store(param_ptr + offs, param, mask=write_mask)


def _slot_lookup_for(dir_table: torch.Tensor, idx: torch.Tensor,
                     min_end: int):
    """Return (byte, base_minus1) tables for this frozen dir_table/idx pair.

    Cached outside timed regions: built once on the first call for a given
    dir_table storage (warmup/numeric-gate stage) and reused across ranges
    and steps. Cache holds a strong ref to dir_table so its data_ptr cannot
    be recycled while the entry lives; size is capped at _SLOT_CACHE_MAX.
    """
    key = (int(dir_table.data_ptr()), int(idx.data_ptr()), int(idx.numel()))
    hit = _SLOT_LOOKUP_CACHE.get(key)
    if hit is not None:
        _SLOT_LOOKUP_CACHE.move_to_end(key)
        return hit[1], hit[2]
    k_total = int(idx.numel())
    total_n_bound = max(int(min_end), (int(dir_table.numel()) - 1) << _DIR_SHIFT, 64)
    sb_width = 1 << _SLOT_SUB_SHIFT
    total_n_bound = ((total_n_bound + sb_width - 1) >> _SLOT_SUB_SHIFT) << _SLOT_SUB_SHIFT
    assert total_n_bound < 2 ** 31, (
        f"slot lookup: total_n_bound={total_n_bound} must stay < 2^31"
    )
    n_sb = total_n_bound >> _SLOT_SUB_SHIFT
    byte = torch.zeros(total_n_bound, dtype=torch.uint8, device=idx.device)
    base = torch.empty(n_sb + 1, dtype=torch.int32, device=idx.device)
    _build_slot_lookup_kernel[((n_sb + 31) // 32,)](
        idx, dir_table, byte, base, k_total, int(dir_table.numel()), n_sb,
        SUB_SHIFT=_SLOT_SUB_SHIFT, DIR_SHIFT=_DIR_SHIFT,
        num_warps=1,
    )
    _SLOT_LOOKUP_CACHE[key] = (dir_table, byte, base)
    while len(_SLOT_LOOKUP_CACHE) > _SLOT_CACHE_MAX:
        _SLOT_LOOKUP_CACHE.popitem(last=False)
    return byte, base


def build_dir_table(idx: torch.Tensor, total_n: int) -> torch.Tensor:
    """int32 directory table for the compact merge-join (host wrapper).

    ``table[j] == lower_bound(idx, j*_DIR_STRIDE)`` for j in [0, n_table),
    with n_table = (total_n >> _DIR_SHIFT) + 2 covering the last fine
    sub-block's +1 lookup plus one sentinel slot; keys past the bucket hold
    k (the torch.searchsorted 'left' convention). Built once per selection
    cycle from the frozen bucket idx. No triton / CPU: the caller's
    fallback path never asks for a table.
    """
    k = idx.numel()
    n_table = (total_n >> _DIR_SHIFT) + 2
    assert _HAS_TRITON, "build_dir_table requires triton (CUDA compact path)"
    # int32 offset contract (the compact kernel's precedent): the kernel
    # forms j*STRIDE and t0 + r as int32 — crossing 2^31 wraps the table
    # keys/brackets silently.
    assert (n_table - 1) * _DIR_STRIDE < 2 ** 31, (
        f"build_dir_table: (n_table-1)*STRIDE = "
        f"{(n_table - 1) * _DIR_STRIDE} must stay < 2^31 (int32 table keys)"
    )
    table = torch.empty(n_table, dtype=torch.int32, device=idx.device)
    grid = ((n_table + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
    _build_dir_table_kernel[grid](
        idx, table, k, n_table,
        W=_BLOCK_SIZE, STRIDE=_DIR_STRIDE,
        DEPTH=max(1, (k + 1).bit_length()),
    )
    return table


def adamw_grad_correct(
    param_buffer: torch.Tensor,
    grad_buffer: torch.Tensor,
    exp_avg_buffer: torch.Tensor,
    exp_avg_sq_buffer: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step: int,
    mask: torch.Tensor = None,
    emit_score: Optional[str] = None,
    coeff: float = 1.0,
    clear: bool = False,
    fold: bool = False,
    interval: float = 1.0,
    inactive_lr_scale: float = 1.0,
) -> None:
    """Run the grad-correct step on contiguous same-size 1-D buffers.

    Callers pass ``.view(-1)`` flats (the engine flattens every buffer;
    a 2-D grad against the 1-D bucket mask would broadcast-error here).
    Updates m/v in place and always fuses the apply ``w -= lr * update``.
    ``emit_score=None`` is the sparse step: with ``mask``, positions outside
    it contribute a zero gradient. A score NAME is the full step: the
    score's math — all computed from pre-commit state reachable only inside
    this pass — is materialized into ``grad_buffer`` in the same pass (the
    reselection reads it from there). A name without a kernel branch
    (``_TRITON_SCORE_MAP``) raises a ValueError (owned message) before any
    work — the int branch id is this function's internal business, nothing
    upstream ever sees it.

    Sparse-step fusion knobs (refused on full steps and without a
    mask — they only make sense for the masked commit path):
    - ``coeff != 1.0`` multiplies the loaded grads in-register — bitwise
      equal to a standalone masked-scale pass before this call.
    - ``clear`` zeroes the mask-active positions after use — bitwise equal
      to a standalone selective-reset pass after this call.
    - ``fold`` multiplies mask-inactive positions by 1/``interval`` (the
      host fp32 reciprocal on the Triton path) — bitwise equal to the
      standalone reset kernel's fold branch.

    Full-step dual-lr knob: ``inactive_lr_scale != 1.0`` (refused on
    sparse steps, without a mask, or when non-finite/negative) applies the
    boundary update at ``lr * inactive_lr_scale`` on the mask-inactive
    coords — the m/v commit, the emitted score and the bias corrections
    are untouched; the split multiplies the whole applied step
    (weight-decay component included) at the tail.
    """
    bias_correction1 = 1.0 - beta1 ** step
    bias_correction2 = 1.0 - beta2 ** step
    if emit_score is not None and emit_score not in _TRITON_SCORE_MAP:
        # Owned text: covers both an unregistered name and a registered
        # score without a kernel branch.
        raise ValueError(
            f"emit_score '{emit_score}' has no _grad_correct_kernel branch "
            f"(implemented: {sorted(_TRITON_SCORE_MAP)})")

    sparse_fusion = (coeff != 1.0) or clear or fold
    if sparse_fusion and (emit_score is not None or mask is None):
        raise ValueError(
            f"grad-correct sparse fusion (coeff={coeff!r}, clear={clear!r}, "
            f"fold={fold!r}) requires a sparse step (emit_score=None) with a "
            "mask — full steps scale in place engine-side and never clear "
            "(the reselection reads the materialized score from the grad "
            "buffer)"
        )
    if inactive_lr_scale != 1.0:
        if not (math.isfinite(inactive_lr_scale)
                and inactive_lr_scale >= 0.0):
            raise ValueError(
                "grad-correct inactive_lr_scale must be a finite float "
                f">= 0.0 (got {inactive_lr_scale!r})"
            )
        if emit_score is None or mask is None:
            raise ValueError(
                f"grad-correct boundary dual-lr (inactive_lr_scale="
                f"{inactive_lr_scale!r}) requires a full step (emit_score "
                "set) with a mask — only the boundary update's lr splits; "
                "sparse steps and mask-less records take plain lr"
            )
    if (mask is not None and emit_score is not None
            and inactive_lr_scale == 1.0):
        raise ValueError(
            "grad-correct masked-commit full step (mask + emit_score with "
            "inactive_lr_scale=1.0) is refused: the shape predates the "
            "dual-lr knob and nothing in production produces it — pass "
            "inactive_lr_scale != 1.0 for the boundary split, or drop "
            "the mask for the mask-blind full step"
        )

    n_elements = param_buffer.numel()
    if n_elements == 0:
        return

    if not (_HAS_TRITON and param_buffer.is_cuda):
        grad_correct_torch(
            param_buffer, grad_buffer, exp_avg_buffer, exp_avg_sq_buffer,
            lr, beta1, beta2, eps, weight_decay,
            bias_correction1, bias_correction2,
            mask, emit_score,
            coeff=coeff, clear=clear, fold=fold, interval=interval,
            inactive_lr_scale=inactive_lr_scale,
        )
        return

    has_mask = mask is not None
    mask_u8 = mask.to(torch.uint8) if (has_mask and mask.dtype != torch.uint8) else mask
    # fp32 reciprocal (bitwise-matches CUDA scalar division on the
    # multiply path).
    inv_interval = float(
        (torch.ones(1, dtype=torch.float32) / interval).item()
    ) if fold else 1.0
    grid = ((n_elements + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
    _grad_correct_kernel[grid](
        param_buffer, grad_buffer, exp_avg_buffer, exp_avg_sq_buffer,
        mask_u8 if has_mask else grad_buffer,
        lr, beta1, beta2, eps, weight_decay,
        bias_correction1, bias_correction2,
        coeff, inv_interval, lr * inactive_lr_scale,
        n_elements,
        BLOCK_SIZE=_BLOCK_SIZE,
        HAS_MASK=has_mask,
        # -1 is the kernel's sparse-step sentinel; a real branch id comes
        # from the map (an unbranched name already raised above).
        EMIT_MODE=(_TRITON_SCORE_MAP[emit_score]
                   if emit_score is not None else -1),
        APPLY_COEFF=coeff != 1.0,
        CLEAR=clear,
        FOLD=fold,
        LR_SPLIT=inactive_lr_scale != 1.0,
    )


def adamw_grad_correct_compact(
    param_buffer: torch.Tensor,
    grad_buffer: torch.Tensor,
    exp_avg_buffer: torch.Tensor,
    exp_avg_sq_buffer: torch.Tensor,
    idx: torch.Tensor,
    values: torch.Tensor,
    rec_start: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step: int,
    coeff: float = 1.0,
    fold: bool = False,
    interval: float = 1.0,
    dir_table: Optional[torch.Tensor] = None,
) -> None:
    """Compact-emission grad-correct on contiguous same-size 1-D buffers.

    Sparse step only (no score emission — compact values never carry the
    materialized score path). ``idx``/``values`` are the BUCKET-level sorted
    int32 indices and the communicated payload; ``rec_start`` is this
    record's element offset inside the bucket (a range-limited call passes
    the sub-span's offset and buffers, so a dense range can cut a record).
    ``grad_buffer`` is read only under ``fold`` (the accumulated residual at
    inactive coords). The clip ``coeff`` multiplies the loaded values
    in-register; the communicated positions of ``grad_buffer`` are NOT
    touched here — the pack kernel zeroed them at grad_sync time.

    ``dir_table`` (compact_search=table) routes to the table-bracketed
    kernel; None keeps the plain full-depth bisection form. Both forms share
    this wrapper's contract; ignored on the torch fallback path.

    ulp-class contract: values-level math is single-rounding (bitwise the
    masked path's), the m/v/param tail differs from the masked kernel by
    per-compilation FMA contraction only; the same binary reruns
    bitwise-stable (pinned by tests/test_kernels_gpu.py).
    """
    if not idx.is_contiguous() or not values.is_contiguous():
        raise ValueError(
            "adamw_grad_correct_compact requires contiguous idx/values "
            "(the gather buffer slices are; a strided view would silently "
            "corrupt the merge-join)"
        )
    bias_correction1 = 1.0 - beta1 ** step
    bias_correction2 = 1.0 - beta2 ** step
    n_elements = param_buffer.numel()
    if n_elements == 0:
        return
    k_total = idx.numel()
    # int32 offset contract, refused loudly instead of wrapping silently
    # (the compact_mask_u8 precedent): the kernel forms p + BLOCK_SIZE
    # (<= k_total + BLOCK) and c1 = c0 + BLOCK_SIZE (<= rec_start +
    # n_elements + BLOCK) as int32 — crossing 2^31 wraps either negative
    # and whole blocks drop out of the merge-join silently.
    assert k_total + _BLOCK_SIZE < 2 ** 31, (
        f"adamw_grad_correct_compact: k_total + BLOCK_SIZE = "
        f"{k_total + _BLOCK_SIZE} must stay < 2^31 (int32 idx offsets)"
    )
    assert rec_start + n_elements + _BLOCK_SIZE < 2 ** 31, (
        f"adamw_grad_correct_compact: rec_start + n_elements + BLOCK_SIZE = "
        f"{rec_start + n_elements + _BLOCK_SIZE} must stay < 2^31 (int32 "
        "coordinate offsets)"
    )
    if not (_HAS_TRITON and param_buffer.is_cuda):
        lo = 0 if k_total == 0 else int(
            torch.searchsorted(idx, rec_start).item())
        hi = 0 if k_total == 0 else int(
            torch.searchsorted(idx, rec_start + n_elements).item())
        mask = torch.zeros(n_elements, dtype=torch.uint8,
                           device=param_buffer.device)
        local = idx[lo:hi].long() - rec_start
        mask[local] = 1
        # The single-pass fallback retains the masked reference's
        # scatter/clear semantics on the pack-cleared grad buffer.
        if hi > lo:
            grad_buffer[local] = values[lo:hi]
        grad_correct_torch(
            param_buffer, grad_buffer, exp_avg_buffer, exp_avg_sq_buffer,
            lr, beta1, beta2, eps, weight_decay,
            bias_correction1, bias_correction2,
            mask, None,
            coeff=coeff, clear=True, fold=fold, interval=interval,
        )
        return

    # fp32 reciprocal — bitwise contract: see adamw_grad_correct.
    inv_interval = float(
        (torch.ones(1, dtype=torch.float32) / interval).item()
    ) if fold else 1.0
    grid = ((n_elements + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
    if dir_table is not None:
        # Host contract for the table argument (the idx/values checks'
        # failure class — refuse loudly instead of corrupting silently):
        # the kernel loads table[b] and table[b + 1] (b = c0 >> _DIR_SHIFT) as
        # raw int32 brackets, so a non-int32 or strided table feeds
        # garbage brackets and a table built for a smaller bucket reads
        # out of bounds — both silently drop gradients.
        assert dir_table.dtype == torch.int32 and dir_table.is_contiguous(), (
            f"adamw_grad_correct_compact: dir_table must be contiguous "
            f"int32 (raw int32 bracket loads), got {dir_table.dtype}, "
            f"contiguous={dir_table.is_contiguous()}"
        )
        assert dir_table.numel() >= ((rec_start + n_elements - 1) >> _DIR_SHIFT) + 2, (
            f"adamw_grad_correct_compact: dir_table has "
            f"{dir_table.numel()} entries but the record's last fine "
            f"sub-block ({(rec_start + n_elements - 1) >> _DIR_SHIFT}) "
            f"needs its +1 lookup "
            f"(>= {((rec_start + n_elements - 1) >> _DIR_SHIFT) + 2} "
            "entries) — table built for a smaller bucket reads out of "
            "bounds"
        )
        slot_byte, slot_base = _slot_lookup_for(
            dir_table, idx, rec_start + n_elements)
        slot_byte_words = slot_byte.view(torch.int32)
        slot_grid = ((n_elements + _SLOT_BLOCK_SIZE - 1) // _SLOT_BLOCK_SIZE,)
        _grad_correct_slot_kernel[slot_grid](
            param_buffer, grad_buffer, exp_avg_buffer, exp_avg_sq_buffer,
            values, slot_byte_words, slot_base,
            lr, beta1, beta2, eps, weight_decay,
            bias_correction1, bias_correction2,
            coeff, inv_interval,
            rec_start, n_elements,
            BLOCK_SIZE=_SLOT_BLOCK_SIZE,
            SUB_SHIFT=_SLOT_SUB_SHIFT,
            APPLY_COEFF=coeff != 1.0,
            FOLD=fold,
            num_warps=8,
            num_stages=2,
        )
        return
    _grad_correct_compact_kernel[grid](
        param_buffer, grad_buffer, exp_avg_buffer, exp_avg_sq_buffer,
        idx, values,
        lr, beta1, beta2, eps, weight_decay,
        bias_correction1, bias_correction2,
        coeff, inv_interval,
        rec_start, n_elements, k_total,
        BLOCK_SIZE=_BLOCK_SIZE,
        SEARCH_DEPTH=max(1, (k_total + 1).bit_length()),
        # Lane search depth: a lower bound over a <= BLOCK_SIZE segment has
        # BLOCK_SIZE + 1 candidate positions, i.e. ceil(log2(BLOCK + 1)) ==
        # bit_length(BLOCK) iterations. One short and the loop exits with
        # (la, lb) un-converged inside a fully-selected block: the equality
        # probe reads idx[la] at the wrong lane and silently drops that
        # coordinate (grad committed as 0).
        LANE_DEPTH=_BLOCK_SIZE.bit_length(),
        APPLY_COEFF=coeff != 1.0,
        FOLD=fold,
    )


class SgaAdamW:
    """The SGA AdamW optimizer template: grad-correct + residual reset."""

    def __init__(self):
        args = get_args()
        self.residual_mean = bool(args.sga_optimizer_residual_mean)
        # Compact-path idx alignment search: 'table' seeds both
        # lower_bound brackets from the per-cycle directory table;
        # 'bisection' is the plain full-depth form. Dispatched per call
        # (host branch) — the kernels stay branch-free. No-op on
        # writeback-emission runs (they never reach
        # _records_pass_compact) and on the torch fallback (it ignores
        # the table).
        self.compact_search = args.sga_optimizer_compact_search
        # Boundary dual-lr: on full-sync steps the apply runs at
        # lr * scale on the mask-inactive (never-communicated) coords.
        # 1.0 keeps the single-lr behavior bit-identical; the shadow/period
        # combination rules live in config validation — on the flag routes
        # its domain rule refuses non-finite too (argparse float typing
        # ACCEPTS "nan"/"inf"); this guard covers direct construction
        # (tests/replay), where the negative and non-finite legs are both
        # reachable.
        self.full_sync_inactive_lr_scale = float(
            args.sga_optimizer_full_sync_inactive_lr_scale)
        # -0.0 normalizes to 0.0: the same tail freeze, without the
        # sign-of-zero flips on params that are exactly -0.0
        if self.full_sync_inactive_lr_scale == 0.0:
            self.full_sync_inactive_lr_scale = 0.0
        if not (math.isfinite(self.full_sync_inactive_lr_scale)
                and self.full_sync_inactive_lr_scale >= 0.0):
            raise ValueError(
                "sga_optimizer_full_sync_inactive_lr_scale must be a "
                "finite float >= 0.0 (got "
                f"{self.full_sync_inactive_lr_scale!r})")
        # Which registry score to materialize on full steps — read straight
        # off the config (validation already required it). A name without
        # a kernel branch fails loud HERE, at build time (rationale:
        # see _TRITON_SCORE_MAP).
        self.emit_score = args.sga_score
        try:
            _TRITON_SCORE_MAP[self.emit_score]
        except KeyError:
            raise ValueError(
                f"adamw kernel has no EMIT_MODE branch for score "
                f"'{self.emit_score}' (implemented: "
                f"{sorted(_TRITON_SCORE_MAP)})") from None

    def ensure_state(self, bucket_states):
        pass  # no persistent per-bucket buffers beyond the Support caches

    def _records_pass(self, ctx, emit_score, use_mask,
                      coeff=1.0, clear=False, fold=False, interval=1.0,
                      inactive_lr_scale=1.0):
        for rec in ctx.records:
            state = rec._state
            if len(state) == 0:
                state["exp_avg"] = torch.zeros_like(rec.main_param.data)
                state["exp_avg_sq"] = torch.zeros_like(rec.main_param.data)
            m = rec.mask_u8() if use_mask else None
            adamw_grad_correct(
                param_buffer=rec.main_param.data.view(-1),
                grad_buffer=rec.grad.data.view(-1),
                exp_avg_buffer=state["exp_avg"].view(-1),
                exp_avg_sq_buffer=state["exp_avg_sq"].view(-1),
                lr=rec.lr,
                beta1=rec.beta1,
                beta2=rec.beta2,
                eps=rec.eps,
                weight_decay=rec.weight_decay,
                step=rec.step,
                mask=m,
                emit_score=emit_score,
                # Degenerate mask-less bucket on a sparse step: plain full
                # commit — the fusion knobs require a mask, and the engine
                # scaled such a record explicitly; reset's mask-less branch
                # zeroes it afterwards.
                coeff=coeff if m is not None else 1.0,
                clear=clear and m is not None,
                fold=fold and m is not None,
                interval=interval,
                # A mask-less record on a split-lr full step (bootstrap /
                # degenerate bucket) was fully communicated: plain lr, the
                # documented semantics — never a split, never an error.
                inactive_lr_scale=inactive_lr_scale if m is not None else 1.0,
            )

    def _records_pass_compact(self, ctx, coeff=1.0, fold=False, interval=1.0):
        """Consume compact values per frozen record without advancing steps."""
        for rec in ctx.records:
            bs = rec.bucket_state
            values = ctx.compact_values.get(id(bs))
            state = rec._state
            if len(state) == 0:
                state["exp_avg"] = torch.zeros_like(rec.main_param.data)
                state["exp_avg_sq"] = torch.zeros_like(rec.main_param.data)
            if values is None:
                # Degenerate mask-less bucket (no compact values): plain
                # full-buffer commit, mirror of the masked path's mask-less
                # contract (see _records_pass).
                adamw_grad_correct(
                    param_buffer=rec.main_param.data.view(-1),
                    grad_buffer=rec.grad.data.view(-1),
                    exp_avg_buffer=state["exp_avg"].view(-1),
                    exp_avg_sq_buffer=state["exp_avg_sq"].view(-1),
                    lr=rec.lr, beta1=rec.beta1, beta2=rec.beta2,
                    eps=rec.eps, weight_decay=rec.weight_decay,
                    step=rec.step, mask=None, emit_score=None,
                )
                continue
            bucket = ctx.support.buckets[bs.support_index]
            idx = bucket.idx
            # compact_search dual dispatch: the table is the bucket's lazy
            # per-cycle derived field — built on the cycle's first sparse
            # step, the rest reuse it (idx frozen per cycle).
            # Gated on the REAL execution path, not just the configured
            # mode: on the torch fallback (CPU tensors / triton-less)
            # there is no table to build — asking for one would raise
            # before the fallback could engage (compact_search's dead-config
            # exception: silently ignored off its live path).
            dir_table = (bucket.dir_table
                         if (self.compact_search == "table"
                             and _HAS_TRITON and idx.is_cuda) else None)
            adamw_grad_correct_compact(
                param_buffer=rec.main_param.data.view(-1),
                grad_buffer=rec.grad.data.view(-1),
                exp_avg_buffer=state["exp_avg"].view(-1),
                exp_avg_sq_buffer=state["exp_avg_sq"].view(-1),
                idx=idx, values=values, rec_start=rec.start,
                lr=rec.lr, beta1=rec.beta1, beta2=rec.beta2,
                eps=rec.eps, weight_decay=rec.weight_decay,
                step=rec.step,
                coeff=coeff, fold=fold, interval=interval,
                dir_table=dir_table,
            )

    @torch.no_grad()
    def full_step(self, ctx):
        """Full-sync step: one fused pass per record — m/v commit, the
        configured score materialized into the main grads (the reselection
        reads it from there), and the apply ``w -= lr * update``. With
        ``full_sync_inactive_lr_scale != 1.0`` the pass turns mask-aware:
        the OUTGOING window's mask (still resident — reselection runs
        after this step) splits the apply's lr, active coords at lr and
        the never-communicated tail at ``lr * scale``; the update vector
        (adam term and weight decay alike) stays mask-blind — only the
        applied lr splits. The mask is resident for every backend (it IS
        the selection output; idx is its derived form), so both emission
        modes land here identically — no compact variant exists or is
        needed on full steps."""
        split = self.full_sync_inactive_lr_scale != 1.0
        self._records_pass(
            ctx, emit_score=self.emit_score, use_mask=split,
            inactive_lr_scale=(self.full_sync_inactive_lr_scale
                               if split else 1.0),
        )

    @torch.no_grad()
    def sparse_step(self, ctx):
        """Sparse step: fused grad-correct + apply. Compact-emission backends
        (``ctx.compact_values`` set) consume (idx, values) directly — the
        communicated positions were zeroed by the pack kernel at grad_sync
        time, so there is no clear here; the clip coeff multiplies
        in-register and the residual fold (when ``residual_mean`` is set on
        the pre-boundary step) reads the grad buffer at inactive coords in
        the same pass. Writeback backends keep the masked kernel with the
        fused clear (semantics unchanged)."""
        fold = self.residual_mean and ctx.next_step_is_full
        if ctx.compact_values:
            self._records_pass_compact(
                ctx, coeff=float(ctx.apply_coeff),
                fold=fold, interval=float(ctx.fold_window),
            )
            return
        self._records_pass(
            ctx, emit_score=None, use_mask=True,
            coeff=float(ctx.apply_coeff),
            clear=True, fold=fold, interval=float(ctx.fold_window),
        )

    @torch.no_grad()
    def sparse_range_step(self, ctx, bucket_state, dense_lo, dense_hi, coeff):
        """Single-pass update of one bucket's records intersecting a range.

        The optimizer-overlap driver waits that range's contributing
        allreduce events and supplies the coefficient (1.0 on a certified
        c=1 step, or the range's ``c_r`` under ``clip_scope=block``). A
        range can cut a record: the kernel runs on the record's sub-span
        with the bucket-level (idx, values) and the sub-span's ``rec_start``,
        so every coordinate is updated exactly once with its range's
        coefficient. No record refresh, no step advance.
        """
        if ctx.phase != "sparse" or not ctx.compact_values:
            raise ValueError(
                "sparse_range_step requires a compact sparse context")
        fold = self.residual_mean and ctx.next_step_is_full
        interval = float(ctx.fold_window)
        coeff = float(coeff)
        values = ctx.compact_values.get(id(bucket_state))
        for rec in ctx.records:
            if rec.bucket_state is not bucket_state:
                continue
            state = rec._state
            if len(state) == 0:
                state["exp_avg"] = torch.zeros_like(rec.main_param.data)
                state["exp_avg_sq"] = torch.zeros_like(rec.main_param.data)
            if values is None:
                # Degenerate mask-less bucket: the whole-bucket fallback.
                adamw_grad_correct(
                    param_buffer=rec.main_param.data.view(-1),
                    grad_buffer=rec.grad.data.view(-1),
                    exp_avg_buffer=state["exp_avg"].view(-1),
                    exp_avg_sq_buffer=state["exp_avg_sq"].view(-1),
                    lr=rec.lr, beta1=rec.beta1, beta2=rec.beta2,
                    eps=rec.eps, weight_decay=rec.weight_decay,
                    step=rec.step, mask=None, emit_score=None,
                )
                continue
            lo = max(rec.start, dense_lo)
            hi = min(rec.end, dense_hi)
            if hi <= lo:
                continue
            local = lo - rec.start
            n = hi - lo
            bucket = ctx.support.buckets[rec.bucket_state.support_index]
            idx = bucket.idx
            dir_table = (bucket.dir_table
                         if (self.compact_search == "table"
                             and _HAS_TRITON and idx.is_cuda) else None)
            adamw_grad_correct_compact(
                param_buffer=rec.main_param.data.view(-1)[local:local + n],
                grad_buffer=rec.grad.data.view(-1)[local:local + n],
                exp_avg_buffer=state["exp_avg"].view(-1)[local:local + n],
                exp_avg_sq_buffer=state["exp_avg_sq"].view(-1)[local:local + n],
                idx=idx, values=values, rec_start=lo,
                lr=rec.lr, beta1=rec.beta1, beta2=rec.beta2,
                eps=rec.eps, weight_decay=rec.weight_decay,
                step=rec.step, coeff=coeff, fold=fold,
                interval=interval, dir_table=dir_table,
            )

    def reset(self, ctx, was_full: bool):
        """Sparse steps do no grad-buffer work here: writeback backends
        clear inside grad_correct's fused pass; compact backends were
        cleared by the pack kernel at grad_sync time. Zeroing here would
        destroy the accumulating residual either way. Full steps (and the
        degenerate mask-less bucket): zero all. ``extra_main_grads`` zeroing
        stays."""
        for bs in ctx.bucket_states:
            if was_full or bs.active_mask_u8 is None:
                bs.grad_data.zero_()
            for grad in bs.extra_main_grads:
                grad.zero_()
