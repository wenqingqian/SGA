#!/usr/bin/env python3
"""Comm plus optimizer combined-window probe.

Measures dense, writeback baseline and compact optimizer arms in a single
window so the clear duty is charged consistently: compact clears selected
coordinates during pack, while writeback clears them inside the masked
optimizer. Optimizer parameters follow the production AdamW preset and
each arm runs strict comm-only, optimizer-only and total loops with
trimmed means and rank maximum. Numeric gates cover small-geometry
end-state equivalence and a chunked fp64 smoke check on real geometry.
"""
import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

from tpi_paths import SGA_ROOT, TPI_ROOT  # noqa: E402,F401 - sets sys.path
from probe8_regime import time_strict  # noqa: E402
from s7_harness import Maskery  # noqa: E402
import core  # noqa: E402
from sga.support import BucketSupport  # noqa: E402
from sga.plugins.optimizer.adamw import (  # noqa: E402
    adamw_grad_correct, adamw_grad_correct_compact)
from types import SimpleNamespace  # noqa: E402

# production preset (production_abs_m.yaml): lr 1e-5, wd 1e-2, b1 0.9,
# b2 0.95 (eps = megatron default 1e-8). Step is fixed, so bias
# corrections are constant and timing is value-insensitive.
LR, B1, B2, EPS, WD, STEP = 1e-5, 0.9, 0.95, 1e-8, 1e-2, 500

# Per-model compact slice counts selected by the slice matrix.
BEST_SLICES = {"llama": {"0.5": 4}, "qwen": {}, "gpt": {"0.4": 4, "0.5": 4}}


def opt_step(P, G, M, V, mode, mask=None, idx=None, values=None, dt=None):
    """One optimizer-template step on explicit tensors (1-D fp32 flats)."""
    if mode == "plain":  # dense arm: SGA-off-equivalent full commit
        adamw_grad_correct(P, G, M, V, LR, B1, B2, EPS, WD, STEP)
    elif mode == "masked":  # baseline: fused clear (the wb clearing duty)
        adamw_grad_correct(P, G, M, V, LR, B1, B2, EPS, WD, STEP,
                           mask=mask, clear=True)
    elif mode == "compact":  # ours: merge-join, no clear (pack paid it)
        adamw_grad_correct_compact(P, G, M, V, idx, values, 0,
                                   LR, B1, B2, EPS, WD, STEP, dir_table=dt)
    else:
        raise ValueError(mode)


def fill_rand(grad, dev, rank):
    g = torch.Generator(device=dev).manual_seed(20751101 + rank)
    grad.normal_(generator=g)
    torch.cuda.synchronize()


def fill_pattern(G, P, M, V, N, dev, rank):
    """Deterministic chunked arithmetic fill for four tensors."""
    CH = 1 << 22
    for lo in range(0, N, CH):
        hi = min(lo + CH, N)
        p = torch.arange(lo, hi, device=dev, dtype=torch.float32)
        G[lo:hi] = p % 1009.0 + float(rank)
        P[lo:hi] = (p % 97.0) * 1e-3
        M[lo:hi] = (p % 13.0) * 1e-2
        V[lo:hi] = (p % 7.0) * 1e-3 + 1e-2
        del p
    torch.cuda.synchronize()


def fp64_sums(tensors, N, dev):
    out = []
    CH = 1 << 22
    for t in tensors:
        acc = torch.zeros(1, dtype=torch.float64, device=dev)
        for lo in range(0, N, CH):
            hi = min(lo + CH, N)
            acc += t[lo:hi].double().sum()
        out.append(acc.item())
        del acc
    return out


def small_check(dev, plain, rd, rank, v0, phase):
    """N=8M elementwise wb-vs-cp end-state equivalence on m/v/param."""
    phase("small-check:build")
    Ns = 8 << 20
    gen = torch.Generator(device=dev).manual_seed(4242)
    mask = (torch.rand(Ns, device=dev, generator=gen) < 0.30).to(torch.uint8)
    sup = BucketSupport(mask_u8=mask)
    idx = sup.idx

    def alloc():
        return torch.empty(Ns, dtype=torch.float32, device=dev)

    GA, PA, MA, VA = alloc(), alloc(), alloc(), alloc()
    fill_pattern(GA, PA, MA, VA, Ns, dev, rank)
    v0.emission = "writeback"
    phase("small-check:wb-comm")
    v0.allreduce_sparse(GA, sup, plain, 1.0, rd, 0)
    phase("small-check:wb-opt")
    opt_step(PA, GA, MA, VA, "masked", mask=mask)

    GB, PB, MB, VB = alloc(), alloc(), alloc(), alloc()
    fill_pattern(GB, PB, MB, VB, Ns, dev, rank)
    v0.emission = "compact"
    phase("small-check:cp-comm")
    vals = v0.allreduce_sparse(GB, sup, plain, 1.0, rd, 0)
    dt = sup.dir_table
    phase("small-check:cp-opt")
    opt_step(PB, GB, MB, VB, "compact", idx=idx, values=vals, dt=dt)

    for nm, a, b in (("m", MA, MB), ("v", VA, VB), ("param", PA, PB)):
        if not torch.allclose(a, b, rtol=1e-6, atol=1e-7):
            d = (a - b).abs().max().item()
            raise RuntimeError(
                f"SMALL-CHECK FAILED {nm}: max|d|={d:.3e}")
    del GA, PA, MA, VA, GB, PB, MB, VB, mask, sup, vals, dt
    torch.cuda.empty_cache()


def cross_check(dev, plain, rd, rank, sup, s_best, v0, v2,
                grad, param, m, v, N):
    """Real-geometry wb-vs-cp equivalence via fp64 checksums (one iter)."""
    fill_pattern(grad, param, m, v, N, dev, rank)
    v2.emission = "compact"
    v2.slices = s_best
    vals = v2.allreduce_sparse(grad, sup, plain, 1.0, rd, 0)
    opt_step(param, grad, m, v, "compact",
             idx=sup.idx, values=vals, dt=sup.dir_table)
    torch.cuda.synchronize()
    s_cp = fp64_sums((m, v, param), N, dev)

    fill_pattern(grad, param, m, v, N, dev, rank)
    v0.emission = "writeback"
    v0.allreduce_sparse(grad, sup, plain, 1.0, rd, 0)
    opt_step(param, grad, m, v, "masked", mask=sup.mask_u8)
    torch.cuda.synchronize()
    s_wb = fp64_sums((m, v, param), N, dev)

    for nm, a, b in zip(("m", "v", "param"), s_cp, s_wb):
        rel = abs(a - b) / max(abs(b), 1.0)
        if rel > 1e-4:
            raise RuntimeError(
                f"CROSS-CHECK FAILED {nm}: rel={rel:.3e} cp={a:.6e} wb={b:.6e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=120)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--model", default="qwen")
    p.add_argument("--ratios", default="0.10,0.20,0.30,0.40,0.50")
    p.add_argument("--out", default="")
    cfg = p.parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dev = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl")
    plain = dist.group.WORLD

    rd = dist.ReduceOp.AVG
    mask = Maskery(dev, cfg.model)
    N = mask.N
    grad = torch.empty(N, dtype=torch.float32, device=dev)
    param = torch.empty(N, dtype=torch.float32, device=dev)
    m = torch.empty(N, dtype=torch.float32, device=dev)
    v = torch.empty(N, dtype=torch.float32, device=dev)
    rows = []

    # shared instances: flip attributes per arm, grow-only buffers
    def phase(msg):
        if rank == 0:
            print(f"[tpi_opt:{msg}]", flush=True)
    v0 = core.get(0, SimpleNamespace(emission="compact"))
    v0.prepare(plain, dev)
    phase("v0-prepared")
    v2 = core.get(2, SimpleNamespace(emission="compact", slices=2))
    v2.prepare(plain, dev)
    phase("v2-prepared")

    small_check(dev, plain, rd, rank, v0, phase)

    def dense_comm():
        dist.all_reduce(grad, op=rd)

    def opt_plain():
        opt_step(param, grad, m, v, "plain")

    phase("dense-pre")
    fill_rand(grad, dev, rank)
    dense = time_strict(dense_comm, cfg.warmup, cfg.iters, dev)
    rows.append({"model": cfg.model, "arm": "dense_pre", "ms": round(dense, 3)})
    if rank == 0:
        print(json.dumps(rows[-1]), flush=True)

    def emit(row):
        rows.append(row)
        if rank == 0:
            print(json.dumps(row), flush=True)

    for r in [float(x) for x in cfg.ratios.split(",")]:
        phase(f"r={r}:support")
        sup = mask.support(r)
        k = sup.idx.numel()
        dt = sup.dir_table  # once per support (production: per-cycle amortized)
        s_best = BEST_SLICES.get(cfg.model, {}).get(str(r), 2)
        mask._scores.clear()  # free the N*4B score cache, reloaded per ratio
        torch.cuda.empty_cache()

        if abs(r - 0.10) < 1e-9:
            phase(f"r={r}:cross-check")
            cross_check(dev, plain, rd, rank, sup, s_best, v0, v2,
                        grad, param, m, v, N)

        def run_arm(arm, slices, emission, scheme, opt_mode,
                    comm_fn, opt_fn, stage=None, total_fn=None):
            # opt-only on staged state (the figure's optimizer box)
            fill_rand(grad, dev, rank)
            if stage:
                stage()
            t_opt = time_strict(opt_fn, cfg.warmup, cfg.iters, dev)
            fill_rand(grad, dev, rank)
            t_comm = time_strict(comm_fn, cfg.warmup, cfg.iters, dev)
            fill_rand(grad, dev, rank)
            t_tot = time_strict(total_fn, cfg.warmup, cfg.iters, dev)
            row = {"model": cfg.model, "r": r, "arm": arm,
                   "slices": slices, "emission": emission, "scheme": scheme,
                   "opt_mode": opt_mode,
                   "comm_ms": round(t_comm, 3), "opt_ms": round(t_opt, 3),
                   "total_ms": round(t_tot, 3),
                   "additivity_ms": round(t_tot - t_comm - t_opt, 3),
                   "iters": cfg.iters, "warmup": cfg.warmup}
            if arm != "dense":
                row["U"] = round(k / N * dense / t_comm, 6)
            emit(row)

        # --- dense: AR + plain template step
        run_arm("dense", 1, "-", "dense", "plain",
                dense_comm, opt_plain,
                total_fn=lambda: (dense_comm(), opt_plain()))

        # --- baseline: V0 writeback s=1 + masked step (fused clear)
        v0.emission = "writeback"

        def comm_b():
            v0.allreduce_sparse(grad, sup, plain, 1.0, rd, 0)

        def opt_b():
            opt_step(param, grad, m, v, "masked", mask=sup.mask_u8)

        def total_b():
            comm_b()
            opt_b()

        run_arm("baseline", 1, "writeback", "v0", "masked_clear",
                comm_b, opt_b, stage=comm_b, total_fn=total_b)

        # --- ours: V2 compact best-s + merge-join step (dir table)
        v2.emission = "compact"
        v2.slices = s_best
        idx_c = sup.idx

        def comm_o():
            return v2.allreduce_sparse(grad, sup, plain, 1.0, rd, 0)

        vals_staged = comm_o()  # stage: opt-only loop reuses this view

        def opt_o():
            opt_step(param, grad, m, v, "compact",
                     idx=idx_c, values=vals_staged, dt=dt)

        def total_o():
            vv = comm_o()
            opt_step(param, grad, m, v, "compact",
                     idx=idx_c, values=vv, dt=dt)

        run_arm("ours", s_best, "compact", "v2", "compact_table",
                comm_o, opt_o, total_fn=total_o)

        del sup, dt, idx_c, vals_staged
        torch.cuda.empty_cache()

    fill_rand(grad, dev, rank)
    dense_post = time_strict(dense_comm, cfg.warmup, cfg.iters, dev)
    rows.append({"model": cfg.model, "arm": "dense_post",
                 "ms": round(dense_post, 3)})
    if rank == 0:
        print(json.dumps(rows[-1]), flush=True)
    if cfg.out and rank == 0:
        os.makedirs(os.path.dirname(cfg.out), exist_ok=True)
        json.dump(rows, open(cfg.out, "w"), indent=1)
        print(f"[tpi_opt] wrote {cfg.out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
