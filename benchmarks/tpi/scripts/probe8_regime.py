#!/usr/bin/env python
"""Regime and buffer-offset probe.

The probe runs optional dense and production writeback pre-loads before
timing, then sweeps the gather-buffer byte offset inside a persistent slab.
Timing follows the strict warmup/iters protocol with trimmed means and rank
maximum.
"""
import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist

from tpi_paths import SGA_ROOT  # noqa: E402,F401 - sets sys.path
from s7_harness import Maskery  # noqa: E402

from sga.kernels import pack_selected, scatter_selected  # noqa: E402


def trim30(ms):
    # Trim 12.5% from each end so the window scales with the sample count.
    s = sorted(ms)
    n = len(s)
    cut = max(1, int(round(0.125 * n)))
    core = s[cut:n - cut] if n - 2 * cut >= 2 else s
    return sum(core) / len(core)


def time_strict(fn, warmup, iters, device):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    samples = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        samples.append(a.elapsed_time(b))
    agg = torch.tensor([trim30(samples)], dtype=torch.float64, device=device)
    dist.all_reduce(agg, dist.ReduceOp.MAX)
    return agg.item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--r", type=float, default=0.20)
    p.add_argument("--model", default="llama")
    cfg = p.parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dev = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl")
    plain = dist.group.WORLD
    from torch.distributed import ProcessGroupNCCL
    opts = ProcessGroupNCCL.Options()
    opts.is_high_priority_stream = True
    twin = dist.new_group(ranks=list(range(world)), backend="nccl",
                          pg_options=opts, device_id=dev)
    warm = torch.zeros(8 << 20, dtype=torch.float32, device=dev)
    dist.all_reduce(warm, group=twin)
    torch.cuda.synchronize()

    mask = Maskery(dev, cfg.model)
    sup = mask.support(cfg.r)
    idx = sup.idx
    k = idx.numel()
    kh = k // 2
    grad = torch.empty(mask.N, dtype=torch.float32, device=dev)
    # persistent slab with extra headroom for the offset sweep (elements)
    cap = -(-k // (4 << 20)) * (4 << 20) + (16 << 20)
    slab = torch.empty(cap, dtype=torch.float32, device=dev)
    side = torch.cuda.Stream()
    main = torch.cuda.current_stream()
    rd = dist.ReduceOp.AVG
    gen = torch.Generator(device=dev).manual_seed(20751101 + rank)

    def restore():
        gen.manual_seed(20751101 + rank)
        grad.normal_(generator=gen)
        torch.cuda.synchronize()

    def ar(sel, g):
        return dist.all_reduce(sel, op=rd, group=g, async_op=True)

    def wb_s1():
        torch.index_select(grad, 0, idx, out=slab[:k])
        ar(slab[:k], plain).wait()
        scatter_selected(grad, idx, slab[:k])

    def wb_s2x(buf):
        torch.index_select(grad, 0, idx[:kh], out=buf[:kh])
        w0 = ar(buf[:kh], twin)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            torch.index_select(grad, 0, idx[kh:], out=buf[kh:])
        ev = torch.cuda.Event(); ev.record(side)
        main.wait_event(ev)
        w1 = ar(buf[kh:], twin)
        w0.wait()
        scatter_selected(grad, idx[:kh], buf[:kh])
        w1.wait()
        scatter_selected(grad, idx[kh:], buf[kh:])

    def p_dense():
        for _ in range(3):
            dist.all_reduce(grad, op=rd)
        torch.cuda.synchronize()

    def p_prods2():
        for _ in range(12):
            torch.index_select(grad, 0, idx[:kh], out=slab[:kh])
            w0 = ar(slab[:kh], plain)
            torch.index_select(grad, 0, idx[kh:], out=slab[kh:])
            w0.wait()
            scatter_selected(grad, idx[:kh], slab[:kh])
            ar(slab[kh:], plain).wait()
            scatter_selected(grad, idx[kh:], slab[kh:])
        torch.cuda.synchronize()

    def emit(name, fn):
        restore()
        t = time_strict(fn, cfg.warmup, cfg.iters, dev)
        if rank == 0:
            print(json.dumps({"arm": name, "rank_max": round(t, 3)}),
                  flush=True)

    if rank == 0:
        print(f"[tpi_regime] model={cfg.model} r={cfg.r} k={k}", flush=True)
    # --- sequence attribution ---------------------------------------
    emit("s1_base", wb_s1)
    emit("s2x_good_ref", lambda: wb_s2x(slab))          # noqa: E731
    p_dense()
    emit("s2x_after_dense", lambda: wb_s2x(slab))        # noqa: E731
    emit("s1_after_dense", wb_s1)
    p_prods2()
    emit("s2x_after_prods2", lambda: wb_s2x(slab))       # noqa: E731
    emit("s2x_control", lambda: wb_s2x(slab))            # noqa: E731
    # --- offset sweep (address effect, production slab + byte offsets) ---
    for off_mb in (1, 2, 4, 8, 12, 16):
        off = off_mb << 20  # elements (fp32 -> byte offset = 4*off)
        emit(f"s2x_off{off_mb}M", lambda o=off: wb_s2x(slab[o:o + k]))
    emit("s1_final", wb_s1)
    emit("s2x_final", lambda: wb_s2x(slab))              # noqa: E731
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
