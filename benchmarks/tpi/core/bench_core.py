#!/usr/bin/env python
"""Unified version benchmark: V0 (slice=1 baseline) vs VN overlap candidates.

One runner for every version (core/torch_pipeline_index_N.py): builds the
real-mask support once per (model, ratio), validates every version bitwise
against the closed-form fill, then times each arm under the strict
protocol (warmup/iters, CUDA event pair per iter, per-iter sync, trimmed
mean, rank maximum).
"""
import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))
# s7_harness sets up the SGA repo path so sga.* is importable, so import
# it before core whose modules import sga.kernels at module level.
from s7_harness import Maskery  # noqa: E402
from core import REGISTRY, get  # noqa: E402
from probe8_regime import time_strict  # noqa: E402

from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--models", default="llama")
    p.add_argument("--ratios", default="0.20")
    p.add_argument("--versions", default="0,1")
    p.add_argument("--emissions", default="compact,writeback")
    p.add_argument("--out", default="")
    cfg = p.parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dev = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl")
    plain = dist.group.WORLD
    rd = dist.ReduceOp.AVG
    versions = [int(v) for v in cfg.versions.split(",")]
    emissions = [e for e in cfg.emissions.split(",") if e]
    results = []

    def emit(row):
        results.append(row)
        if rank == 0:
            print(json.dumps(row), flush=True)

    for model in cfg.models.split(","):
        mask = Maskery(dev, model)
        for r in [float(x) for x in cfg.ratios.split(",")]:
            sup = mask.support(r)
            idx = sup.idx
            k = idx.numel()
            N = mask.N
            grad = torch.empty(N, dtype=torch.float32, device=dev)
            backends = {}
            for v in versions:
                for em in emissions:
                    be = get(v, SimpleNamespace(emission=em))
                    be.prepare(plain, dev)
                    backends[(v, em)] = be

            def fill():
                g = torch.Generator(device=dev).manual_seed(20751101 + rank)
                grad.normal_(generator=g)
                torch.cuda.synchronize()

            def call(be):
                be.allreduce_sparse(grad, sup, plain, 1.0, rd, key=0)

            # ---- bitwise gate (closed form, chunked, clone-free) --------
            def validate(v, em):
                avg_off = (world - 1) / 2.0
                mask_u8 = sup.mask_u8
                be = backends[(v, em)]
                pos = torch.arange(N, device=dev, dtype=torch.float32)
                grad.copy_((pos % 1009.0) + float(rank))
                del pos
                call(be)
                torch.cuda.synchronize()
                bad = torch.zeros(1, dtype=torch.int64, device=dev)
                CH = 1 << 22
                for lo in range(0, k, CH):
                    hi = min(lo + CH, k)
                    exp = (idx[lo:hi].to(torch.float32) % 1009.0) + avg_off
                    bad += torch.count_nonzero(
                        be._bufs[0][lo:hi] != exp)  # noqa: SLF001
                for lo in range(0, N, CH):
                    hi = min(lo + CH, N)
                    p2 = torch.arange(lo, hi, device=dev,
                                      dtype=torch.float32)
                    orig = (p2 % 1009.0) + float(rank)
                    sel = mask_u8[lo:hi].to(torch.bool)
                    exp = torch.where(
                        sel,
                        (p2 % 1009.0) + avg_off if em == "writeback"
                        else torch.zeros_like(orig),
                        orig)
                    bad += torch.count_nonzero(grad[lo:hi] != exp)
                    del p2, orig, sel, exp
                del mask_u8
                dist.all_reduce(bad, dist.ReduceOp.MAX)
                if bad.item():
                    raise RuntimeError(
                        f"VALIDATION FAILED v{v} {em} bad={bad.item()}")
                if rank == 0:
                    print(f"[bench] validation PASS v{v} {em} "
                          f"{model} r={r}", flush=True)

            for v in versions:
                for em in emissions:
                    validate(v, em)

            # ---- timing: every arm vs the V0 baseline of its emission ---
            base = {}
            for em in emissions:
                fill()
                t = time_strict(lambda em=em: call(backends[(0, em)]),
                                cfg.warmup, cfg.iters, dev)
                base[em] = t
                emit({"version": 0, "emission": em, "model": model,
                      "r": r, "ms": round(t, 3)})
            for v in versions:
                if v == 0:
                    continue
                for em in emissions:
                    fill()
                    t = time_strict(lambda v=v, em=em: call(backends[(v, em)]),
                                    cfg.warmup, cfg.iters, dev)
                    emit({"version": v, "emission": em, "model": model,
                          "r": r, "ms": round(t, 3),
                          "vs_v0": round(t / base[em] - 1, 4)})
            del backends, grad, sup
            torch.cuda.empty_cache()
    if cfg.out and rank == 0:
        os.makedirs(os.path.dirname(cfg.out), exist_ok=True)
        with open(cfg.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"[bench] wrote {cfg.out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
