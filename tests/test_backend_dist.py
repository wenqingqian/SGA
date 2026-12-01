#!/usr/bin/env python3
"""Distributed (2-rank CUDA) tests for the sparse allreduce backends.

Runs the real collectives through torchrun:

- payload scaling under a real SUM allreduce: non-selected coordinates are
  BITWISE unchanged, selected ones equal (a + b) * factor;
- torch_pipelined_mask (writeback emission): the communicated values are
  scattered into the full buffer and the call returns None;
- torch_pipelined_index (compact emission): the call returns the
  values view — content bitwise-equal to the mask backend's written-back
  values — and the full buffer's selected coords are ZERO (the fused pack
  cleared them); non-selected coords keep the residual;
- an empty support is a clean no-op (empty Tensor return on the compact
  backend — a Tensor, not None, so the engine can tell zero-selection
  apart from a writeback backend);
- the engine's layer-1 count check passes on identical supports and REFUSES
  (raises, no collective mismatch) on diverged ones;
- the rank-split histogram-allreduce gate: both ranks refuse
  loudly instead of splitting collective participation;
- the concurrent two-slice schedule: under its configuration, twin-mode
  prepare() builds a PAIR of high-priority groups with two allreduce
  streams and a side stream (any other configuration keeps one twin and
  no streams), and each slice's allreduce runs on its own twin — bitwise
  equal to the serial choreography on values and the dense buffer over a
  support sweep (k == 0, 1, 2, odd, sparse), on repeated calls reusing
  the persistent buffer, and through launch_compact() joined or consumed
  range by range off another stream;
- the deferred join: several buckets withheld through
  allreduce_sparse_deferred and completed by one join_pending() are
  bitwise the eager path; after an exception the join still runs and the
  same bucket key is reusable; with the backend timer active the
  deferred call is the timed eager one.

Run: python tests/test_backend_dist.py   (re-execs itself under torchrun)
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist

SGA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SGA_ROOT)

from sga import backend_timer
from sga.backends.aligned_ranges import (AlignedRange, build_aligned_ranges,
                                         validate_aligned_ranges)
from sga.backends.nccl_pipelined_index import NcclPipelinedIndexBackend
from sga.backends.torch_pipelined_index import TorchPipelinedIndexBackend
from sga.backends.torch_pipelined_mask import TorchPipelinedMaskBackend
from sga.config import set_args
from sga.config.validation import sga_defaults
from sga.engine import SGAEngine, SGAEngineError
from sga.plugins.selection.topk import TopkSelection
from sga.support import BucketSupport


def _seed(**over):
    """Seed the sga singleton for a zero-arg backend build
    (backends read their knobs off sga.config.get_args())."""
    set_args(SimpleNamespace(**{**sga_defaults(),
        "sga_backend_high_priority_group": False,
        "sga_backend_schedule": "serial", "sga_backend_join": "eager", **over}))


def _engine_like():
    """Minimal stand-in exposing only what _check_counts touches."""
    return SimpleNamespace()


def _test_optimizer_overlap_steps(device, group):
    from test_engine_unit import _FakeChunk, _FakeMPOpt, _ABS_M, _build_engine
    from sga.support import Support

    def make(join):
        torch.manual_seed(990)
        parts = [_FakeChunk(n_params=2) for _ in range(3)]
        for i, part in enumerate(parts):
            part.bucket.grad_data = part.bucket.grad_data.to(device)
            part.bucket.bucket_id = i
            part.bucket.gradient_scaling_factor = 0.5
            part.group.data_parallel_group = group
            for p, (start, end) in part.bucket.param_to_index.items():
                p.data = p.data.to(device=device, dtype=torch.bfloat16)
                p.main_grad = part.bucket.grad_data[start:end].view_as(p)
        chunk = parts[0]
        chunk.params = [p for part in parts for p in part.params]
        chunk.params_with_grad = list(chunk.params)
        chunk.bucket_groups = [part.group for part in parts]
        chunk.buffers = [SimpleNamespace(buckets=[part.bucket for part in parts],
                                        extra_main_grads=[])]
        chunk.module = SimpleNamespace(named_parameters=lambda: [
            (f"p{i}", p) for i, p in enumerate(chunk.params)])
        def dense(force_all_reduce=False):
            for part in parts:
                dist.all_reduce(part.bucket.grad_data, group=group)
                part.bucket.grad_data.mul_(0.5)
        chunk.finish_grad_sync = dense
        engine = _build_engine(_ABS_M, extra={
            "sga_backend_high_priority_group": True,
            "sga_backend_schedule": "concurrent", "sga_backend_join": join,
            "sga_backend_layout": "er"})
        engine._dp_cp_group = lambda: group
        engine._tp_group = lambda: None
        engine._stats_group = lambda optimizer: None
        engine._log_num_zeros = False
        mp = _FakeMPOpt(chunk)
        mp.config.clip_grad = 0.1
        engine.attach(chunk)
        assert engine.backend.resolved_schedule == "concurrent"
        assert engine.backend.step_join == (join == "optimizer")
        # Synthetic wrapper tests the complete production execution service;
        # canonical Megatron eligibility has a separate CPU capability matrix.
        engine._overlap_eligible = lambda step: join == "optimizer"
        return engine, chunk, mp, parts

    fast, chunk, mp, parts = make("optimizer")
    joined, ref_chunk, ref_mp, ref_parts = make("eager")
    for step in range(1, 10):
        mp.config.clip_grad = ref_mp.config.clip_grad = (0.1 if step % 2 == 0 else 1e6)
        for i, (part, ref_part) in enumerate(zip(parts, ref_parts)):
            g = torch.linspace(-2, 3, part.bucket.grad_data.numel(), device=device)
            g = g * (step + i + dist.get_rank())
            part.bucket.grad_data.add_(g)
            ref_part.bucket.grad_data.add_(g)
        for engine, model, optimizer in ((fast, chunk, mp), (joined, ref_chunk, ref_mp)):
            engine.grad_sync(model, False)
            engine.optimizer_step(optimizer, [model], step)
        torch.cuda.synchronize()
        for p, q in zip(mp.main_params, ref_mp.main_params):
            assert torch.equal(p, q), ("weight", step)
            for key in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(mp.optimizer.state[p][key],
                                   ref_mp.optimizer.state[q][key]), (key, step)
            assert p.grad.data_ptr() == fast._param_locations[id(
                next(r.model_param for r in fast._records if r.main_param is p))][0].grad_data[
                    next(r.start for r in fast._records if r.main_param is p):].data_ptr()
        for part, ref_part in zip(parts, ref_parts):
            assert torch.equal(part.bucket.grad_data, ref_part.bucket.grad_data), step
        if fast._active_support is not None:
            for a, b in zip(fast._active_support.buckets, joined._active_support.buckets):
                assert torch.equal(a.mask_u8, b.mask_u8), step
    # Certified steps run the per-block path; certificate-failed steps fall
    # back to the joined global clip.
    assert fast.optimizer_overlap_steps >= 1
    assert fast.certified_c1_steps == fast.optimizer_overlap_steps
    if dist.get_rank() == 0:
        print("ok: per-block engine vs joined: 3 buckets/6 records, "
              "certified/fallback, clip/fold/boundary/alias")


def main():
    rank = dist.get_rank()
    torch.manual_seed(1234 + rank)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    device = torch.device("cuda", rank % torch.cuda.device_count())
    group = dist.group.WORLD
    world = dist.get_world_size()
    assert world == 2

    n = 8192
    gen = torch.Generator(device="cpu").manual_seed(7)
    mask_cpu = (torch.rand(n, generator=gen) < 0.25).to(torch.uint8)
    support = BucketSupport(mask_cpu.to(device))
    factor = 0.125
    op = dist.ReduceOp.SUM

    def _vec(seed):
        """Deterministic vector, identical on both ranks (CPU RNG, then move)."""
        return torch.randn(n, generator=torch.Generator().manual_seed(seed)).to(device)

    local = _vec(100 + rank)
    expected_selected = (_vec(100) + _vec(101)) * factor

    # --- masked backend (writeback emission) -------------------------------
    g_mask = local.clone()
    _seed()
    ret_mask = TorchPipelinedMaskBackend().allreduce_sparse(
        g_mask, support, group, factor, op, key=0)
    active = support.mask_u8 > 0
    assert ret_mask is None, "writeback backend must return None"
    assert torch.equal(g_mask[~active], local[~active]), "residual changed"
    assert torch.equal(g_mask[active], expected_selected[active]), \
        f"masked backend selected coords wrong (rank {rank})"

    # --- indexed backend (compact emission) --------------------------------
    g_idx = local.clone()
    _seed()
    ret_idx = TorchPipelinedIndexBackend().allreduce_sparse(
        g_idx, support, group, factor, op, key=0)
    assert isinstance(ret_idx, torch.Tensor), (
        "compact backend must return the values view (a Tensor)"
    )
    assert torch.equal(g_idx[~active], local[~active]), "residual changed"
    assert torch.equal(g_idx[active], torch.zeros_like(g_idx[active])), \
        "compact backend must leave the selected coords ZERO (pack cleared)"
    # idx order is ascending, boolean indexing is ascending: elementwise.
    assert torch.equal(ret_idx, expected_selected[active]), \
        f"indexed backend values wrong (rank {rank})"

    # --- the two emissions agree bitwise on the communicated values -------
    assert torch.equal(ret_idx, g_mask[active])

    # --- indexed backend, emission=writeback: pure-read gather +
    # scatter-back, None return — the
    # written-back buffer must equal the mask backend's bitwise (same
    # payload elements in ascending order, same per-element SUMs) ---
    g_wb = local.clone()
    _seed(sga_backend_emission="writeback")
    ret_wb = TorchPipelinedIndexBackend().allreduce_sparse(
            g_wb, support, group, factor, op, key=0)
    assert ret_wb is None, "writeback emission must return None"
    assert torch.equal(g_wb[~active], local[~active]), "residual changed"
    assert torch.equal(g_wb[active], expected_selected[active]), \
        f"writeback emission selected coords wrong (rank {rank})"
    assert torch.equal(g_wb[active], g_mask[active]), \
        "writeback emission must match the mask backend's buffer bitwise"
    assert torch.equal(
        g_wb, g_mask), "writeback emission must equal the masked backend"

    # --- block-granular arm (sga_selection_block_size > 1): tpi writeback
    # on a block-structured support must land the SAME end state as the
    # mask backend on the same mask, bitwise — the payload holds the same
    # elements in ascending order and the zero-padded inactive lanes are
    # allreduce-neutral, so every mask-set coordinate gets the same SUM.
    # The mask exercises a mask-partial listed block (drift) and both
    # span-tail blocks.
    x = 16
    spans = [(0, 8100), (8100, 8192)]
    genb = torch.Generator(device="cpu").manual_seed(11)
    bmask = torch.zeros(n, dtype=torch.uint8)
    bview = bmask[:8096].view(506, x)      # span 0's full blocks
    bview[(torch.rand(506, generator=genb) < 0.25)
          .nonzero(as_tuple=True)[0]] = 1
    bview[3, 1::2] = 0                     # a mask-partial listed block
    bview[3, 0] = 1                        # ...still listed (ANY rule)
    bmask[8097] = 1                        # span-0 tail block [8096, 8100)
    bmask[8100 + 3 * x:8100 + 4 * x] = 1   # a full block of span 1
    bmask[8180] = 1                        # span-1 tail block [8180, 8192)
    bsupport = BucketSupport(bmask.to(device), block_size=x,
                             block_spans=spans)
    g_blk = local.clone()
    _seed(sga_backend_emission="writeback")
    ret_blk = TorchPipelinedIndexBackend().allreduce_sparse(
            g_blk, bsupport, group, factor, op, key=2)
    assert ret_blk is None, "block writeback must return None"
    g_bmask = local.clone()
    _seed()
    TorchPipelinedMaskBackend().allreduce_sparse(
        g_bmask, BucketSupport(bmask.to(device)), group, factor, op, key=2)
    bact = bmask.to(device) > 0
    assert torch.equal(g_blk[~bact], local[~bact]), "block residual changed"
    assert torch.equal(g_blk[bact], expected_selected[bact]), \
        f"block writeback selected coords wrong (rank {rank})"
    assert torch.equal(g_blk, g_bmask), \
        "block writeback must equal the mask backend's buffer bitwise"

    # block + empty support: the writeback signature (None, untouched)
    bempty = BucketSupport(torch.zeros(n, dtype=torch.uint8, device=device),
                           block_size=x, block_spans=[(0, n)])
    g_be = local.clone()
    _seed(sga_backend_emission="writeback")
    assert TorchPipelinedIndexBackend().allreduce_sparse(
            g_be, bempty, group, factor, op, key=3) is None
    assert torch.equal(g_be, local)

    # block + tpi compact: refused loudly (direct-construction belt;
    # config validation is the front gate, pinned in test_config_flat)
    try:
        _seed(sga_backend_emission="compact")
        TorchPipelinedIndexBackend().allreduce_sparse(
            local.clone(), bsupport, group, factor, op, key=4)
        raise AssertionError("compact emission accepted a block support")
    except ValueError as e:
        assert "writeback" in str(e), e
    # nccl bb outside the descriptor x domain [4, 64]: refused loudly
    # (the kernel ABI floor is blockShift >= 2). Inside the domain a
    # block support is a LEGITIMATE bb config — the descriptor arm
    # below exercises it end to end.
    nsup = BucketSupport(torch.ones(n, dtype=torch.uint8, device=device),
                         block_size=2, block_spans=[(0, n)])
    try:
        _seed()
        NcclPipelinedIndexBackend().allreduce_sparse(
            local.clone(), nsup, group, factor, op, key=4)
        raise AssertionError("nccl accepted an out-of-domain block size")
    except ValueError as e:
        assert "[4, 64]" in str(e), e

    # --- raw-kernel backend (needs the sparse library; skip loudly) -------
    lib = os.environ.get("SGA_NCCL_SAR_LIB")
    if lib:
        _seed()
        be = NcclPipelinedIndexBackend()
        be.prepare(group, device=device)
        be.prepare(group, device=device)  # idempotent: one comm per group
        assert len(be._comms) == 1
        g_nccl = local.clone()
        be.allreduce_sparse(g_nccl, support, group, factor, op, key=9)
        torch.cuda.synchronize()
        assert torch.equal(g_nccl[~active], local[~active]), "residual changed"
        # pow2 factor + one add per coordinate: bitwise agreement with the
        # torch backends
        assert torch.equal(g_nccl[active], expected_selected[active]), \
            f"nccl backend selected coords wrong (rank {rank})"
        assert torch.equal(g_nccl[active], ret_idx)

        # a second backend instance exercising the factor-1.0 fast path:
        # no pre-scale, plain SUM over 2 ranks
        _seed()
        be3 = NcclPipelinedIndexBackend()
        be3.prepare(group, device=device)
        g_fast = local.clone()
        be3.allreduce_sparse(g_fast, support, group, 1.0, op, key=10)
        torch.cuda.synchronize()
        assert torch.equal(g_fast[~active], local[~active]), "residual changed"
        expected_fast = _vec(100) + _vec(101)  # (a + b) * 1.0: no scaling
        assert torch.equal(g_fast[active], expected_fast[active]), \
            f"nccl fast-path selected coords wrong (rank {rank})"

        # --- bb descriptor frozen grid: the same whole-run
        # selected set through FOUR transports — mask backend, torch
        # element writeback (eb form), torch block heads (bb), nccl
        # packed descriptors (bb) — must land identical end states,
        # bitwise, on every cell of the frozen grid: x in
        # {4,8,16,32,64} (x=4 is the kernel's ABI floor — the in-domain
        # smallest, the live control for the out-of-domain refusals)
        # x span-tail on/off x factor in {1.0, 0.125} (a non-1 power of
        # two keeps the pre-scale exact in fp32).
        #
        # Why bitwise agreement holds despite different compact domains
        # (bb packs k_b*x lanes with tail runs riding short blocks; the
        # element paths pack k_e indices; the mask backend communicates
        # nothing compact at all): at 2 ranks every selected coordinate
        # sees exactly one a-term and one b-term — fp32 addition is
        # commutative and the pow2 factor makes each scaled term exact —
        # and every transport writes ONLY selected coordinates
        # (descriptor runs are whole-run by the contract belt; the torch
        # block lanes are mask-guarded; the element paths move exactly
        # the set bits). Beyond 2 ranks this is an empirical property,
        # not an identity (reduction trees enter) — the suite's scope
        # statement.
        _seed(sga_backend_layout="bb")
        be_bb = NcclPipelinedIndexBackend()
        assert be_bb.layout == "bb"
        be_bb.prepare(group, device=device)  # block-form warmup

        def _grid_case(x, with_tail, fac):
            a = (n // 3 // x) * x
            if with_tail:
                a += x - 1                 # span-0 tail-short end
            b = a if a % x == 0 else (a + x - 1) // x * x
            spans = [(0, a), (b, n)]       # aligned starts; gap = dead space
            gsel = torch.Generator(device="cpu").manual_seed(
                4242 + x + 8 * int(with_tail) + int(fac != 1.0))
            m = torch.zeros(n, dtype=torch.uint8)
            nb, rem = divmod(a, x)
            keep = torch.rand(nb, generator=gsel) < 0.25
            for i in keep.nonzero(as_tuple=True)[0].tolist():
                m[i * x:(i + 1) * x] = 1
            if with_tail and rem:
                m[nb * x:a] = 1            # whole tail (prefix contract)
            m[b + x:n - x] = 1             # span 1: all but edge blocks
            dact = m.to(device) > 0
            dsup = BucketSupport(m.to(device), block_size=x,
                                 block_spans=spans)
            esup = BucketSupport(m.to(device))  # element form, same mask
            exp = (_vec(100) + _vec(101)) * fac
            _seed()
            g_mask = local.clone()
            TorchPipelinedMaskBackend().allreduce_sparse(
                g_mask, esup, group, fac, op, key=20)
            _seed(sga_backend_emission="writeback")
            g_elem = local.clone()
            TorchPipelinedIndexBackend().allreduce_sparse(
                g_elem, esup, group, fac, op, key=21)
            g_tblk = local.clone()
            TorchPipelinedIndexBackend().allreduce_sparse(
                g_tblk, dsup, group, fac, op, key=22)
            g_desc = local.clone()
            be_bb.allreduce_sparse(g_desc, dsup, group, fac, op, key=23)
            torch.cuda.synchronize()
            for tag, g in (("mask", g_mask), ("element", g_elem),
                           ("torch-block", g_tblk), ("nccl-desc", g_desc)):
                assert torch.equal(g[~dact], local[~dact]), \
                    f"{tag} residual changed x={x} t={with_tail} f={fac}"
                assert torch.equal(g[dact], exp[dact]), \
                    f"{tag} wrong x={x} t={with_tail} f={fac} r={rank}"
                assert torch.equal(g, g_mask), \
                    f"{tag} diverged from mask x={x} t={with_tail} f={fac}"
            # one auto-layout spot check through the plain backend: the
            # dispatch belt derives bb from the support's granularity
            if x == 16 and with_tail:
                g_auto = local.clone()
                be.allreduce_sparse(g_auto, dsup, group, fac, op, key=24)
                torch.cuda.synchronize()
                assert torch.equal(g_auto, g_mask), \
                    "auto-belt dispatch diverged"

        for x in (4, 8, 16, 32, 64):
            for with_tail in (True, False):
                for fac in (1.0, 0.125):
                    _grid_case(x, with_tail, fac)
        if rank == 0:
            print("ok: bb frozen grid (5x2x2) four-transport bitwise, C2")

        # --- old-library belt (v8 semantics): a pre-split library is
        # refused fail-fast at LOAD time — before any raw comm is created
        # (no half-built communicator may survive a config the library
        # cannot serve). The alias window closed at v8, so "old library"
        # now means "missing ncclSparseAllReduceIndex" (v6 and earlier
        # export only the retired pre-split spellings): v5 is staged as a
        # SIBLING of the pinned generation (lib is
        # <libsroot>/<gen>/libnccl-mask.so — two dirname levels reach
        # <libsroot>).
        v5 = os.path.join(os.path.dirname(os.path.dirname(lib)),
                          "v5", "libnccl-mask.so")
        if os.path.exists(v5):
            saved = os.environ.get("SGA_NCCL_SAR_LIB")
            os.environ["SGA_NCCL_SAR_LIB"] = v5
            try:
                be_old = NcclPipelinedIndexBackend()
                be_old.layout = "bb"  # production ctor reads it concrete
                try:
                    be_old.prepare(group, device=device)
                    raise AssertionError("pre-split library accepted by "
                                         "the loader")
                except RuntimeError as e:
                    assert "does not export ncclSparseAllReduceIndex" \
                        in str(e), e
                    assert "pre-v8" in str(e), e
                assert not be_old._comms, "a comm survived the refusal"
            finally:
                if saved is None:
                    del os.environ["SGA_NCCL_SAR_LIB"]
                else:
                    os.environ["SGA_NCCL_SAR_LIB"] = saved
            if rank == 0:
                print("ok: C7 old-library belt — pre-split v5 refused "
                      "fail-fast (missing ncclSparseAllReduceIndex), no "
                      "comm created")
        else:
            if rank == 0:
                print(f"skip: C7 old-library belt (v5 lib not staged "
                      f"at {v5})")
    else:
        if rank == 0:
            print("skip: nccl_pipelined_index arm (SGA_NCCL_SAR_LIB unset)")

    # --- empty support is a clean no-op ------------------------------------
    empty = BucketSupport(torch.zeros(n, dtype=torch.uint8, device=device))
    g_empty = local.clone()
    _seed()
    ret_m = TorchPipelinedMaskBackend().allreduce_sparse(
        g_empty, empty, group, factor, op, key=1)
    ret_i = TorchPipelinedIndexBackend().allreduce_sparse(
        g_empty, empty, group, factor, op, key=1)
    assert ret_m is None
    # zero-selection is an EMPTY TENSOR on compact backends (never None —
    # that is the writeback signature)
    assert isinstance(ret_i, torch.Tensor) and ret_i.numel() == 0
    assert torch.equal(g_empty, local)
    # writeback emission: zero-selection is None (the writeback signature
    # the engine keys on) and the buffer stays untouched
    g_empty2 = local.clone()
    _seed(sga_backend_emission="writeback")
    ret_wb_empty = TorchPipelinedIndexBackend().allreduce_sparse(
            g_empty2, empty, group, factor, op, key=1)
    assert ret_wb_empty is None
    assert torch.equal(g_empty2, local)
    dist.barrier()

    # --- layer-1 count check: pass on identical supports -------------------
    eng = object.__new__(SGAEngine)
    eng._dp_cp_group = lambda: group
    eng._bucket_states = [SimpleNamespace(grad_data=local)]
    eng._active_support = SupportLike(support)
    eng._check_counts()  # identical across ranks -> must pass

    # --- layer-1 count check: refuse on diverged supports ------------------
    diverged = mask_cpu.clone()
    flip = 100 + 50 * rank  # different flip count per rank -> different k
    diverged[:flip] = 1 - diverged[:flip]
    eng._active_support = SupportLike(BucketSupport(diverged.to(device)))
    try:
        eng._check_counts()
        raise AssertionError("diverged support counts were not refused")
    except SGAEngineError:
        pass

    # --- rank-split histogram allreduce gate: loud symmetric abort -------
    # One rank flag-on and one flag-off would split collective
    # participation at the first reselection (one enters the histogram
    # SUM, the other advances) — an undiagnosable hang. The one-time
    # packed MIN/MAX probe in TopkSelection.select must refuse on BOTH
    # ranks, naming the flag.
    _seed(sga_selection_method="histogram",
          sga_selection_ratio_percent=30.0,
          sga_selection_topk_histogram_add_global_allreduce=bool(rank == 0))
    split = TopkSelection()
    try:
        split.select(SimpleNamespace(
            grad_views=[torch.ones(64, device=device)], comm_group=group))
        raise AssertionError("rank-split gate was not refused")
    except ValueError as e:
        assert "sga_selection_topk_histogram_add_global_allreduce" in str(e), e

    # Agreement restored (both off, the default): the probe passes once and
    # the select itself runs the local-histogram path — no collective, no
    # hang; the barrier proves both ranks reached the end.
    _seed(sga_selection_method="histogram", sga_selection_ratio_percent=30.0)
    agree = TopkSelection()
    masks = agree.select(SimpleNamespace(
        grad_views=[torch.linspace(-1, 1, 1024, device=device)],
        comm_group=group))
    assert len(masks) == 1 and masks[0].numel() == 1024
    dist.barrier()

    # --- concurrent two-slice schedule on the twin pair -------------------
    # Under the concurrent schedule's configuration, prepare() builds the
    # twin PAIR with its streams; any other configuration keeps one twin
    # and no streams. Every leg compares bitwise against the serial
    # choreography on the same inputs.
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="concurrent")
    conc = TorchPipelinedIndexBackend()
    assert conc.schedule_request == "concurrent"
    assert conc.resolved_schedule == "serial"        # nothing prepared yet
    conc.prepare(group, device=device)
    conc.prepare(group, device=device)               # idempotent
    assert conc.resolved_schedule == "concurrent"
    twins = (conc._twins[group], conc._twin_alt[group])
    world_ranks = dist.get_process_group_ranks(group)
    assert twins[0] is not twins[1]
    assert all(dist.get_backend(t) == "nccl"
               and dist.get_process_group_ranks(t) == world_ranks
               for t in twins)
    assert len(conc._ar_streams) == 2 and conc._side is not None

    # Serial writeback keeps the single-twin attach state.
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="serial",
          sga_backend_emission="writeback")
    solo = TorchPipelinedIndexBackend()
    solo.prepare(group, device=device)
    assert len(solo._twins) == 1 and solo._twin_alt == {}
    assert solo._ar_streams is None and solo._side is None
    assert solo.resolved_schedule == "serial"
    del solo

    def _share(backend):
        """Let ``backend`` ride the pair ``conc`` prepared."""
        backend._twins, backend._twin_alt = conc._twins, conc._twin_alt
        backend._ar_streams, backend._side = conc._ar_streams, conc._side
        return backend.resolve_schedule()

    # on a shared pair the request alone decides between the schedules
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er")
    ser = TorchPipelinedIndexBackend()
    assert _share(ser) == "serial"                   # not requested
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="concurrent")
    single = TorchPipelinedIndexBackend()           # one twin injected only
    single._twins[group] = twins[0]
    single._ar_streams, single._side = conc._ar_streams, conc._side
    assert single.resolve_schedule() == "serial"

    def _exact_k(coords):
        """Support selecting exactly ``coords`` (distinct)."""
        m = torch.zeros(n, dtype=torch.uint8)
        m[torch.tensor(coords, dtype=torch.long)] = 1
        return BucketSupport(m.to(device))

    odd = torch.randperm(n, generator=torch.Generator().manual_seed(31))
    a, b = _vec(100), _vec(101)

    def _agree(sup, fac, reduce, expected, key, vec=local):
        """One call on ``conc`` and one on ``ser`` from identical inputs:
        values and dense buffer agree bitwise with each other and with
        ``expected`` (the full-buffer ground truth)."""
        g_c, g_s = vec.clone(), vec.clone()
        out_c = conc.allreduce_sparse(g_c, sup, group, fac, reduce, key=key)
        out_s = ser.allreduce_sparse(g_s, sup, group, fac, reduce, key=key)
        torch.cuda.synchronize()
        act = sup.mask_u8 > 0
        assert out_c.numel() == sup.idx.numel() == out_s.numel(), key
        assert torch.equal(out_c, out_s), f"schedules differ (key {key})"
        assert torch.equal(out_c, expected[act]), f"values wrong (key {key})"
        assert torch.equal(g_c, g_s), f"dense buffer differs (key {key})"
        assert torch.equal(g_c[~act], vec[~act]), f"residual (key {key})"
        assert torch.equal(g_c[act], torch.zeros_like(g_c[act])), \
            f"selected coords must be ZERO after the pack (key {key})"
        return out_c

    # support sweep: the 25% support, k == 0, k == 1, k == 2, k == 2 inside
    # the first block, a small odd k, and a sparse odd k
    sweep = (support, _exact_k([]), _exact_k([4321]), _exact_k([777, 6500]),
             _exact_k([10, 900]), _exact_k([777, 4321, 6500]),
             _exact_k([10, 2000, 4096, 6000, 8191]),
             _exact_k(odd[:2051].sort().values.tolist()))
    for i, sup in enumerate(sweep):
        _agree(sup, factor, op, (a + b) * factor, 50 + i)
    # the payload scale and the reduce op ride both schedules alike
    _agree(support, 1.0, op, a + b, 60)
    _agree(support, 1.0, dist.ReduceOp.AVG, (a + b) / 2, 61)

    # --- concurrent writeback: the pack/comm-overlap level without the
    # compact handoff. pack1 overlaps AR0, the two transfers overlap, and
    # the scatters are stream-ordered on the caller's stream before return
    # (not host-completed). Each arm runs its own prepare(); the concurrent
    # arm must build the pair/streams.
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="serial", sga_backend_emission="writeback",
          sga_backend_join="eager")
    wb_ser = TorchPipelinedIndexBackend()
    wb_ser.prepare(group, device=device)
    assert len(wb_ser._twins) == 1 and wb_ser._twin_alt == {}
    assert wb_ser._ar_streams is None and wb_ser._side is None
    assert wb_ser.resolved_schedule == "serial"
    assert wb_ser.step_join is False
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="concurrent", sga_backend_emission="writeback",
          sga_backend_join="eager")
    wb_conc = TorchPipelinedIndexBackend()
    wb_conc.prepare(group, device=device)
    assert wb_conc._twin_alt and wb_conc._ar_streams and wb_conc._side
    assert wb_conc.resolved_schedule == "concurrent"
    assert wb_conc.step_join is False

    def _wb_agree(sup, fac, reduce, expected, key, vec=local):
        g_c, g_s = vec.clone(), vec.clone()
        out_c = wb_conc.allreduce_sparse(g_c, sup, group, fac, reduce,
                                         key=key)
        out_s = wb_ser.allreduce_sparse(g_s, sup, group, fac, reduce,
                                        key=key)
        torch.cuda.synchronize()
        assert out_c is None and out_s is None, key
        act = sup.mask_u8 > 0
        assert torch.equal(g_c, g_s), f"writeback schedules differ (key {key})"
        assert torch.equal(g_c[act], expected[act]), \
            f"writeback values wrong (key {key})"
        assert torch.equal(g_c[~act], vec[~act]), \
            f"writeback residual (key {key})"

    for i, sup in enumerate(sweep):
        _wb_agree(sup, factor, op, (a + b) * factor, 80 + i)
    _wb_agree(support, 1.0, op, a + b, 90)
    _wb_agree(support, 1.0, dist.ReduceOp.AVG, (a + b) / 2, 91)

    # consecutive calls on the SAME persistent buffer (same key) and the
    # same caller stream: the snapshot after each call is stream-ordered
    # (no global sync until the end), and the evolving sequence stays
    # bitwise equal to serial writeback. Varying k exercises the reused
    # gather buffer across shrink/grow.
    seq = (sweep[0], sweep[5], sweep[3], sweep[0])
    g_c, g_s = local.clone(), local.clone()
    snap_c, snap_s = [], []
    for step, sup in enumerate(seq):
        assert wb_conc.allreduce_sparse(g_c, sup, group, factor, op,
                                        key=100) is None, step
        snap_c.append(g_c.clone())
        assert wb_ser.allreduce_sparse(g_s, sup, group, factor, op,
                                        key=100) is None, step
        snap_s.append(g_s.clone())
    torch.cuda.synchronize()
    for step, (snap_a, snap_b) in enumerate(zip(snap_c, snap_s)):
        assert torch.equal(snap_a, snap_b), \
            f"sequential writeback call {step} differs"

    with tempfile.TemporaryDirectory() as td:
        backend_timer.configure(td, rank=rank)
        try:
            g_t = local.clone()
            assert wb_conc.allreduce_sparse(g_t, support, group, factor,
                                            op, key=101) is None
            torch.cuda.synchronize()
            g_ref = local.clone()
            assert wb_ser.allreduce_sparse(g_ref, support, group, factor,
                                           op, key=102) is None
            torch.cuda.synchronize()
            assert torch.equal(g_t, g_ref), "timer-on writeback differs"
        finally:
            backend_timer.reset()

    # one injected twin, or a group the pair was never built for, runs the
    # serial choreography to the same end state
    for name, backend, comm in (("single twin", single, group),
                                ("unprepared group", conc, None)):
        g = local.clone()
        out = backend.allreduce_sparse(g, support, comm, factor, op, key=62)
        torch.cuda.synchronize()
        assert torch.equal(out, expected_selected[active]), name
        assert torch.equal(g[~active], local[~active]), name
        assert torch.equal(g[active], torch.zeros_like(g[active])), name

    def _handle_matches(backend, sup, key):
        """launch_compact().join() is allreduce_sparse() on fresh inputs."""
        g_h, g_a = local.clone(), local.clone()
        handle = backend.launch_compact(g_h, sup, group, factor, op, key=key)
        values = handle.join()
        out = backend.allreduce_sparse(g_a, sup, group, factor, op,
                                       key=key + 1)
        torch.cuda.synchronize()
        assert values is handle.values
        assert torch.equal(values, out) and torch.equal(g_h, g_a), \
            backend.resolved_schedule
        return handle

    # the handle carries the equal-k bounds, per-slice events and the
    # aligned ranges, whichever schedule ran
    k = support.idx.numel()
    equal_k = ((0, k // 2), (k // 2, k))
    cut = int(support.idx[k // 2]) // 1024 * 1024
    for backend in (conc, ser):
        handle = _handle_matches(backend, support, 70)
        assert handle.bounds == equal_k
        assert len(handle.ar_done) == 2
        assert all(e is not None for e in handle.ar_done)
        assert all(e is not None for e in handle.pack_ready)
        assert (handle.side_done is not None) == (backend is conc)
        assert handle.ranges == build_aligned_ranges(support, equal_k)
        validate_aligned_ranges(handle.ranges, support, equal_k)
        assert handle.ranges == (AlignedRange(0, k // 2, 0, cut, (0,)),
                                 AlignedRange(k // 2, k, cut, n, (0, 1)))

    # empty launch: no device work, no events, one dependency-free range
    g_e = local.clone()
    h_empty = conc.launch_compact(g_e, sweep[1], group, factor, op, key=71)
    assert h_empty.values.numel() == 0
    assert h_empty.bounds == () and h_empty.ar_done == ()
    assert h_empty.side_done is None and h_empty.join() is h_empty.values
    torch.cuda.synchronize()
    assert torch.equal(g_e, local)
    assert h_empty.ranges == (AlignedRange(0, 0, 0, n, ()),)
    # k == 1: slice 0 stays empty (no allreduce, no event); the ranges
    # refuse the empty slice
    h_one = _handle_matches(conc, sweep[2], 72)
    assert h_one.bounds == ((0, 0), (0, 1))
    assert h_one.ar_done[0] is None and h_one.ar_done[1] is not None
    try:
        h_one.ranges
        raise AssertionError("ranges accepted an empty slice")
    except ValueError as e:
        assert "at least one selected" in str(e), e
    # k == 2 inside the first block: the range before slice 1 is empty
    h_two = _handle_matches(conc, sweep[4], 74)
    try:
        h_two.ranges
        raise AssertionError("ranges accepted an empty range")
    except ValueError as e:
        assert "empty or unaligned" in str(e), e

    # a consumer on its own stream waits only on a range's contributing
    # events and then reads that range's values and dense coordinates:
    # identical to the joined path. The ranges are derived before the
    # launch, so nothing synchronizes the device in between.
    nb = 1 << 22
    big_mask = (torch.rand(nb, generator=torch.Generator().manual_seed(41))
                < 0.25).to(torch.uint8)
    big = BucketSupport(big_mask.to(device))
    kb = big.idx.numel()
    big_ranges = build_aligned_ranges(big, ((0, kb // 2), (kb // 2, kb)))
    big_a = torch.randn(nb, generator=torch.Generator().manual_seed(100)).to(device)
    big_b = torch.randn(nb, generator=torch.Generator().manual_seed(101)).to(device)
    big_local = big_a if rank == 0 else big_b
    _agree(big, factor, op, (big_a + big_b) * factor, 75, vec=big_local)

    def _range_reads_match(backend, key):
        g_h = big_local.clone()
        handle = backend.launch_compact(g_h, big, group, factor, op, key=key)
        consumer = torch.cuda.Stream()
        got_vals, got_dense = [], []
        with torch.cuda.stream(consumer):
            for r in big_ranges:
                for p in r.wait_slices:
                    consumer.wait_event(handle.ar_done[p])
                got_vals.append(handle.values[r.lo:r.hi].clone())
                got_dense.append(g_h[r.dense_lo:r.dense_hi].clone())
        consumer.synchronize()
        g_a = big_local.clone()
        out = backend.allreduce_sparse(g_a, big, group, factor, op,
                                       key=key + 1)
        torch.cuda.synchronize()
        assert torch.equal(torch.cat(got_vals), out)
        assert torch.equal(torch.cat(got_dense), g_a)

    _range_reads_match(conc, 76)
    _range_reads_match(ser, 78)

    # the call joins before returning: its result is readable on the
    # calling stream with no further synchronization
    g_j = local.clone()
    out = conc.allreduce_sparse(g_j, support, group, factor, op, key=79)
    seen_vals, seen_dense = out.clone(), g_j.clone()
    torch.cuda.synchronize()
    assert torch.equal(seen_vals, expected_selected[active])
    assert torch.equal(seen_dense[~active], local[~active])
    assert torch.equal(seen_dense[active], torch.zeros_like(seen_dense[active]))

    # repeated calls reuse the persistent buffer: the capacity object stays
    # and every call returns that call's own values
    kept = None
    for call, sup in enumerate((support, sweep[6], sweep[7])):
        vec = torch.randn(n, generator=torch.Generator().manual_seed(
            300 + 2 * call + rank)).to(device)
        other = torch.randn(n, generator=torch.Generator().manual_seed(
            300 + 2 * call + 1 - rank)).to(device)
        g = vec.clone()
        out = conc.allreduce_sparse(g, sup, group, factor, op, key=80)
        torch.cuda.synchronize()
        act = sup.mask_u8 > 0
        assert torch.equal(out, ((vec + other) * factor)[act]), call
        assert torch.equal(g[~act], vec[~act]), call
        assert torch.equal(g[act], torch.zeros_like(g[act])), call
        assert kept is None or conc._gather_bufs[80] is kept
        kept = conc._gather_bufs[80]

    # --- deferred join: every bucket launched, one join at the end -------
    # Every leg compares bitwise against the eager path on the same inputs.
    _seed(sga_backend_high_priority_group=True, sga_backend_layout="er",
          sga_backend_schedule="concurrent", sga_backend_join="deferred")
    defr = TorchPipelinedIndexBackend()
    assert defr.step_join is False                # nothing wired yet
    assert _share(defr) == "concurrent" and defr.step_join is True
    assert defr._pending == []
    # a group the pair was never built for is refused before any launch
    try:
        defr.allreduce_sparse_deferred(local.clone(), support, None, factor,
                                       op, key=95)
        raise AssertionError("deferred call accepted for a group without "
                             "the pair")
    except ValueError as e:
        assert "deferred join" in str(e), e
    assert defr._pending == []

    def _rank_vec(seed, numel):
        return torch.randn(numel, generator=torch.Generator().manual_seed(
            seed)).to(device)

    withheld = (support, sweep[6], sweep[7], big)
    eager_vals, eager_dense, truths = [], [], []
    for i, sup in enumerate(withheld):
        numel = sup.mask_u8.numel()
        mine = _rank_vec(400 + 10 * i + rank, numel)
        other = _rank_vec(400 + 10 * i + 1 - rank, numel)
        g_e = mine.clone()
        eager_vals.append(ser.allreduce_sparse(g_e, sup, group, factor, op,
                                               key=200 + i))
        eager_dense.append(g_e)
        truths.append(((mine + other) * factor)[sup.mask_u8 > 0])
    torch.cuda.synchronize()

    held_vals, held_dense = [], []
    for i, sup in enumerate(withheld):
        g_d = _rank_vec(400 + 10 * i + rank, sup.mask_u8.numel()).clone()
        held_vals.append(defr.allreduce_sparse_deferred(
            g_d, sup, group, factor, op, key=300 + i))
        held_dense.append(g_d)
    # per bucket: both slices' completion events and the side tail
    assert len(defr._pending) == len(withheld)
    defr.join_pending()
    assert defr._pending == []
    defr.join_pending()                          # idempotent
    torch.cuda.synchronize()
    for out_e, g_e, out_d, g_d, truth in zip(eager_vals, eager_dense,
                                             held_vals, held_dense, truths):
        assert torch.equal(out_d, out_e) and torch.equal(out_d, truth)
        assert torch.equal(g_d, g_e)

    # an exception after a launch: grad_sync joins before it re-raises, and
    # the same bucket key is safe to reuse right after
    class _Injected(Exception):
        pass

    mine = _rank_vec(500 + rank, n)
    other = _rank_vec(500 + 1 - rank, n)
    g_x = mine.clone()
    try:
        held = defr.allreduce_sparse_deferred(g_x, support, group, factor,
                                              op, key=300)
        raise _Injected()
    except _Injected:
        assert len(defr._pending) == 1
        defr.join_pending()
    assert defr._pending == []
    held = held.clone()        # it views key 300's buffer, reused below
    mine2 = _rank_vec(510 + rank, n)
    other2 = _rank_vec(510 + 1 - rank, n)
    g_y = mine2.clone()
    again = defr.allreduce_sparse(g_y, support, group, factor, op, key=300)
    torch.cuda.synchronize()
    assert torch.equal(held, ((mine + other) * factor)[active])
    assert torch.equal(g_x[~active], mine[~active])
    assert torch.equal(g_x[active], torch.zeros_like(g_x[active]))
    assert torch.equal(again, ((mine2 + other2) * factor)[active])
    assert torch.equal(g_y[~active], mine2[~active])
    assert torch.equal(g_y[active], torch.zeros_like(g_y[active]))

    if rank == 0:
        print("ok: twin-pair concurrent schedule — bitwise equal to serial "
              "on values and dense buffer (k in {0, 1, 2, odd, sparse}; "
              "factor 1.0; AVG), launch_compact joined and range-wise, "
              "repeated calls reuse the buffer")
        print("ok: deferred join — 4 buckets withheld then joined once are "
              "bitwise the eager path; exception path joins and the same "
              "key is reusable")

    # Complete engine steps: multiple buckets/records, real clipping and
    # fold-before-boundary, support reselection and FP32 gradient aliasing.
    _test_optimizer_overlap_steps(device, group)

    # --- backend_timer on: identical results + records ------
    # The instrument must not change what the backend computes
    # (bitwise on/off; records carry the engine iter stamp).
    tmp = tempfile.mkdtemp(prefix="sga_timer_dist_")
    backend_timer.configure(tmp, rank=rank)
    backend_timer.set_iter(1)
    g_tim = local.clone()
    _seed()
    ret_tim = TorchPipelinedIndexBackend().allreduce_sparse(
        g_tim, support, group, factor, op, key=0)
    assert torch.equal(g_tim, g_idx), f"timer-on buffer differs (rank {rank})"
    assert torch.equal(ret_tim, ret_idx), f"timer-on values differ (rank {rank})"
    rec_path = os.path.join(tmp, f"backend_timer_rank{rank}.jsonl")
    with open(rec_path) as f:
        recs = [json.loads(x) for x in f if x.strip()]
    trecs = [r for r in recs if r["backend"] == "torch_pipelined_index"]
    assert trecs and all(r["phase"] == "sparse" for r in trecs), trecs
    assert all(r["iter"] == 1 and r["bucket"] == 0 for r in trecs), trecs
    assert all(r["wall_ms"] >= 0.0 for r in trecs), trecs
    assert not any(r.get("error") for r in trecs), trecs

    # --- nccl arm of the timer-on section (needs the sparse library) ---
    # Same A/B identity contract for both APIs plus a magnitude
    # guard: the timed region now chains the kernel back onto the
    # calling stream INSIDE the bracket, so the sparse record blocks on
    # the comm kernel — an enqueue-only region would record sub-noise
    # µs instead.
    if lib:
        _seed()
        be_t = NcclPipelinedIndexBackend()
        be_t.prepare(group, device=device)
        g_nccl_tim = local.clone()
        be_t.allreduce_sparse(g_nccl_tim, support, group, factor, op,
                              key=30)
        torch.cuda.synchronize()
        # bitwise on/off identity (element API): g_nccl is the same
        # allreduce from the timer-off arm above
        assert torch.equal(g_nccl_tim, g_nccl), \
            f"timer-on nccl element result differs (rank {rank})"

        # block API on a dedicated bb-SAFE support: aligned span, whole
        # selected runs only (the descriptor contract's whole-run belt —
        # bsupport/bmask above carry mask-partial listed blocks and a
        # mid-block span start, torch-block-only shapes). At 2 ranks
        # with the pow2 factor the ground truth is bitwise
        # expected_selected — the same anchor the frozen grid asserts.
        xt = 16
        tmask = torch.zeros(n, dtype=torch.uint8)
        tgen = torch.Generator().manual_seed(99)
        for i in (torch.rand(n // xt, generator=tgen) < 0.25) \
                .nonzero(as_tuple=True)[0].tolist():
            tmask[i * xt:(i + 1) * xt] = 1
        tsup = BucketSupport(tmask.to(device), block_size=xt,
                             block_spans=[(0, n)])
        tact = tmask.to(device) > 0
        _seed(sga_backend_layout="bb")
        be_tblk = NcclPipelinedIndexBackend()
        be_tblk.prepare(group, device=device)
        g_blk_tim = local.clone()
        be_tblk.allreduce_sparse(g_blk_tim, tsup, group, factor, op,
                                 key=31)
        torch.cuda.synchronize()
        assert torch.equal(g_blk_tim[~tact], local[~tact]), \
            f"timer-on nccl block residual changed (rank {rank})"
        assert torch.equal(g_blk_tim[tact], expected_selected[tact]), \
            f"timer-on nccl block selected coords wrong (rank {rank})"

        with open(rec_path) as f:
            nrecs = [json.loads(x) for x in f if x.strip()]
        nrecs = [r for r in nrecs
                 if r["backend"] == "nccl_pipelined_index"]
        assert all(r["iter"] == 1 for r in nrecs), nrecs
        assert not any(r.get("error") for r in nrecs), nrecs
        by_key = {(r["api"], r["phase"]): r for r in nrecs}
        assert set(by_key) >= {("index", "prescale"), ("index", "sparse"),
                               ("block", "prescale"),
                               ("block", "sparse")}, sorted(by_key)
        assert "k" in by_key[("index", "sparse")], nrecs       # elements
        assert "k_blocks" in by_key[("block", "sparse")], nrecs
        assert "k" not in by_key[("block", "sparse")], nrecs
        # magnitude guard: sparse must clear the sub-noise floor or
        # cover the pre-scale segment.
        for api in ("index", "block"):
            sp = by_key[(api, "sparse")]["wall_ms"]
            ps = by_key[(api, "prescale")]["wall_ms"]
            assert sp >= 0.05 or sp >= ps, \
                f"nccl {api} sparse {sp}ms reads as enqueue noise " \
                f"(prescale {ps}ms, rank {rank})"
        if rank == 0:
            print("ok: nccl timer-on records (element+block): " + ", ".join(
                f"{api}/{ph}={by_key[(api, ph)]['wall_ms']:.3f}ms"
                for api in ("index", "block")
                for ph in ("prescale", "sparse")))

    # --- deferred join under the timer: the timed eager call --------------
    # The timer brackets a region with a device sync and a calling-stream
    # record, so the deferred call must not withhold its join.
    assert backend_timer.active() and defr.step_join is True
    g_d = local.clone()
    out_d = defr.allreduce_sparse_deferred(g_d, support, group, factor, op,
                                           key=96)
    assert defr._pending == []
    seen = out_d.clone()                          # joined: readable at once
    torch.cuda.synchronize()
    assert torch.equal(seen, expected_selected[active])
    assert torch.equal(g_d[~active], local[~active])
    assert torch.equal(g_d[active], torch.zeros_like(g_d[active]))
    with open(rec_path) as f:
        drecs = [r for r in (json.loads(x) for x in f if x.strip())
                 if r["backend"] == "torch_pipelined_index"
                 and r["bucket"] == 96]
    assert len(drecs) == 1 and drecs[0]["phase"] == "sparse", drecs
    assert not drecs[0].get("error"), drecs
    backend_timer.reset()  # back to off (closes the record file)
    dist.barrier()

    if rank == 0:
        print("test_backend_dist: ALL PASS (2-rank CUDA)")


class SupportLike:
    def __init__(self, *buckets):
        self.buckets = buckets


if __name__ == "__main__":
    if "RANK" not in os.environ and "LOCAL_RANK" not in os.environ:
        os.execvp("torchrun", [
            "torchrun", "--nproc_per_node=2",
            "--master_port=29601", os.path.abspath(__file__),
        ])
    dist.init_process_group(backend="nccl")
    try:
        main()
    finally:
        dist.destroy_process_group()
