#!/usr/bin/env python3
"""Communication-overlap-only arms on the writeback emission path.

Contribution-grid arm ``b`` introduces the compact optimizer, whose Triton
kernel on DCU wave64 is slower than the masked AdamW path, so the cumulative
a->b->c->d chain hides the communication-overlap gains. This probe keeps the
naive masked-clear AdamW optimizer fixed for every arm and varies only the
writeback communication choreography:

- ``naive``: V0 writeback slice=1 (gather -> allreduce -> scatter)
- ``wb_v1``: V1 writeback slice=2 (twin PG; slice 1 pack overlaps AR 0; slice 0
  scatter overlaps AR 1) -- pack/AR + unpack/AR overlap, serial ARs
- ``wb_v2``: V2 concurrent dual-PG writeback slice=2 (pack/AR + concurrent
  transfers; scatters after both ARs join)
- ``wb_prod_concurrent``: production SGA ``torch_pipelined_index`` backend,
  emission=writeback, schedule=concurrent, index_slices=2 (pack/AR +
  concurrent dual-twin transfers + per-slice scatter as each AR lands)

All arms use identical supports, payloads, masked-clear AdamW step, warmup
and CUDA-event timing/trimming as the manual's contribution-grid protocol.
"""
import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tpi_paths import DATA_ROOT, SGA_ROOT  # noqa: E402
from s7_harness import Maskery  # noqa: E402
from probe23_optwindow import fill_rand, opt_step  # noqa: E402
import core  # noqa: E402
from sga.config import set_args  # noqa: E402
from sga.config.validation import sga_defaults  # noqa: E402
from sga.backends.torch_pipelined_index import TorchPipelinedIndexBackend  # noqa: E402

SCHEMA = "tpi-writeback-overlap-probe-v1"
ARMS = ("naive", "wb_v1", "wb_v2", "wb_prod_concurrent")


def trim_indices(samples):
    cut = int(round(len(samples) / 6))
    order = sorted(range(len(samples)), key=lambda i: samples[i])
    return sorted(order[cut:len(samples) - cut])


def mean(values):
    return math.fsum(values) / len(values)


def compare_buffers(a, b, rtol=1e-5, atol=1e-6):
    max_abs = 0.0
    mismatches = 0
    chunk = 8 << 20
    for lo in range(0, a.numel(), chunk):
        hi = min(lo + chunk, a.numel())
        aa = a[lo:hi]
        bb = b[lo:hi]
        close = torch.isclose(aa, bb, rtol=rtol, atol=atol)
        mismatches += int((~close).sum().item())
        diff = (aa - bb).abs().max().item()
        if diff > max_abs:
            max_abs = diff
    return {"max_abs": max_abs, "mismatch": mismatches,
            "rtol": rtol, "atol": atol}


def time_total(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(stop))
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, samples)
    if dist.get_rank() != 0:
        return None
    per_rank = []
    picked = []
    for s in gathered:
        idx = trim_indices(s)
        picked.append([s[i] for i in idx])
        per_rank.append(mean([s[i] for i in idx]))
    critical = max(range(len(per_rank)), key=lambda i: per_rank[i])
    return {
        "total_ms": per_rank[critical],
        "critical_rank": critical,
        "trimmed_mean_by_rank": per_rank,
        "trim_iteration_indices": trim_indices(gathered[critical]),
        "ms_iter_by_rank": {str(i): s for i, s in enumerate(gathered)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("llama", "qwen", "gpt"), required=True)
    ap.add_argument("--ratios", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--run-id", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="naive,wb_v1,wb_v2,wb_prod_concurrent")
    ap.add_argument("--cooldown", type=float, default=0.0,
                    help="idle seconds between timing phases (thermal only)")
    args = ap.parse_args()
    ratios = [float(x) for x in args.ratios.split(",")]
    if not ratios:
        raise ValueError("ratios must be non-empty")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])

    if world != 8:
        raise ValueError(f"dp8 requires world=8, got {world}")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dev = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl")
    plain = dist.group.WORLD
    rd = dist.ReduceOp.AVG
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    # backends (fixed group-creation order on every rank)
    v0 = core.get(0, SimpleNamespace(emission="writeback"))
    v0.prepare(plain, dev)
    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "naive" not in selected_arms:
        selected_arms.insert(0, "naive")
    # Reverse the whole arm block on even runs (same balance convention as
    # the direct-total probe) so thermal drift cannot systematically favor
    # an arm position.
    arm_order = (list(reversed(selected_arms)) if args.run_id % 2 == 0
                 else list(selected_arms))

    def cooldown():
        if args.cooldown > 0:
            torch.cuda.synchronize()
            dist.barrier()
            time.sleep(args.cooldown)

    v1 = v2 = prod = None
    if "wb_v1" in selected_arms:
        v1 = core.get(1, SimpleNamespace(emission="writeback"))
        v1.prepare(plain, dev)
    if "wb_v2" in selected_arms:
        v2 = core.get(2, SimpleNamespace(emission="writeback", slices=2))
        v2.prepare(plain, dev)
    if "wb_prod_concurrent" in selected_arms:
        set_args(SimpleNamespace(**{
            **sga_defaults(),
            "sga_backend": "torch_pipelined_index",
            "sga_backend_layout": "er",
            "sga_backend_emission": "writeback",
            "sga_backend_index_slices": 2,
            "sga_backend_schedule": "concurrent",
            "sga_backend_join": "eager",
            "sga_backend_high_priority_group": True,
        }))
        prod = TorchPipelinedIndexBackend()
        prod.prepare(plain, dev)
    if rank == 0:
        print("[wb-overlap] backends prepared", flush=True)

    # small numeric gate
    n_small = 8 << 20
    gen = torch.Generator(device=dev).manual_seed(42)
    mask_small = (torch.rand(n_small, device=dev, generator=gen) < 0.3).to(torch.uint8)
    from sga.support import BucketSupport
    sup_small = BucketSupport(mask_u8=mask_small)
    g_small = torch.randn(n_small, device=dev,
                          generator=torch.Generator(device=dev).manual_seed(7))
    g_ref_small = g_small.clone()
    v0.allreduce_sparse(g_ref_small, sup_small, plain, 1.0, rd, 0)
    small_gate = {}
    for arm in selected_arms[1:]:
        g_test = g_small.clone()
        {"wb_v1": v1, "wb_v2": v2,
         "wb_prod_concurrent": prod}[arm].allreduce_sparse(
            g_test, sup_small, plain, 1.0, rd, 0)
        small_gate[arm] = compare_buffers(g_test, g_ref_small)
        if small_gate[arm]["mismatch"]:
            raise RuntimeError(f"small gate failed {arm}: {small_gate[arm]}")
        del g_test
    del sup_small, mask_small, g_small, g_ref_small
    if rank == 0:
        print("[wb-overlap] small numeric gates PASS", flush=True)

    maskery = Maskery(dev, args.model)
    n = maskery.N
    grad = torch.empty(n, dtype=torch.float32, device=dev)
    param = torch.empty(n, dtype=torch.float32, device=dev)
    m = torch.empty(n, dtype=torch.float32, device=dev)
    v = torch.empty(n, dtype=torch.float32, device=dev)

    comm_fns = {
        "naive": lambda sup: lambda g: v0.allreduce_sparse(
            g, sup, plain, 1.0, rd, 0),
    }
    if v1 is not None:
        comm_fns["wb_v1"] = lambda sup: lambda g: v1.allreduce_sparse(
            g, sup, plain, 1.0, rd, 0)
    if v2 is not None:
        comm_fns["wb_v2"] = lambda sup: lambda g: v2.allreduce_sparse(
            g, sup, plain, 1.0, rd, 0)
    if prod is not None:
        comm_fns["wb_prod_concurrent"] = lambda sup: lambda g: prod.allreduce_sparse(
            g, sup, plain, 1.0, rd, 0)

    rows = []
    real_gates = []
    opt_only_by_ratio = {}
    for ratio in ratios:
        sup = maskery.support(ratio)
        maskery._scores.clear()
        torch.cuda.empty_cache()
        fill_rand(param, dev, rank)
        fill_rand(m, dev, rank)
        fill_rand(v, dev, rank)
        fill_rand(grad, dev, rank)

        # real-geometry numeric gate: each arm's grad buffer after comm
        fill_rand(grad, dev, rank)
        ref_grad = grad.clone()
        v0.allreduce_sparse(ref_grad, sup, plain, 1.0, rd, 0)
        arm_gates = {}
        for arm in selected_arms[1:]:
            test_grad = grad.clone()
            comm_fns[arm](sup)(test_grad)
            res = compare_buffers(test_grad, ref_grad)
            arm_gates[arm] = res
            if res["mismatch"]:
                raise RuntimeError(
                    f"real gate failed r={ratio} {arm}: {res}")
            del test_grad
        del ref_grad
        real_gates.append({"ratio": ratio, "status": "PASS", "arms": arm_gates})
        if rank == 0:
            print(f"[wb-overlap] real numeric r={ratio:.2f} PASS", flush=True)

        # masked-clear AdamW opt-only phase (identical for all arms)
        def opt_only():
            opt_step(param, grad, m, v, "masked", mask=sup.mask_u8)

        cooldown()
        fill_rand(grad, dev, rank)
        if rank == 0:
            print(f"[wb-overlap] timing r={ratio:.2f} arm=masked_opt_only",
                  flush=True)
        phase = time_total(opt_only, args.warmup, args.iters)
        if rank == 0:
            opt_only_by_ratio[str(ratio)] = phase["total_ms"]
        for arm in arm_order:
            comm_fn = comm_fns[arm](sup)

            def total(comm_fn=comm_fn):
                comm_fn(grad)
                opt_only()

            cooldown()
            fill_rand(grad, dev, rank)
            if rank == 0:
                print(f"[wb-overlap] timing r={ratio:.2f} arm={arm}", flush=True)
            phase = time_total(total, args.warmup, args.iters)
            if rank == 0:
                rows.append({
                    "model": args.model, "scale": "dp8", "r": ratio,
                    "arm": arm, **phase,
                })
                print(json.dumps({"r": ratio, "arm": arm,
                                  "total_ms": phase["total_ms"]}), flush=True)
        del sup
        for b in (v0, v1, v2, prod):
            if b is None:
                continue
            if hasattr(b, "_bufs") and isinstance(b._bufs, dict):
                b._bufs.clear()
            if hasattr(b, "_gather_bufs") and isinstance(b._gather_bufs, dict):
                b._gather_bufs.clear()
        torch.cuda.empty_cache()

    memory = [None] * world
    dist.all_gather_object(memory, torch.cuda.max_memory_allocated() / (1 << 30))
    if rank == 0:
        by = {}
        for ratio in ratios:
            arm_rows = {r["arm"]: r["total_ms"] for r in rows
                        if r["r"] == ratio}
            by[str(ratio)] = {
                "naive_total_ms": arm_rows["naive"],
                "speedup_vs_naive": {
                    arm: arm_rows["naive"] / arm_rows[arm]
                    for arm in selected_arms if arm != "naive"},
                "arms": arm_rows,
            }
        result = {
            "schema": SCHEMA,
            "status": "PASS",
            "measurement_status": (
                "MEASURED_CUDA_EVENTS"
                if args.warmup == 25 and args.iters == 120
                else "DEVELOPMENT_CUDA_EVENTS"),
            "model": args.model, "scale": "dp8", "ratios": ratios,
            "run_id": args.run_id, "world": world,
            "warmup": args.warmup, "iters": args.iters,
            "cooldown_seconds": args.cooldown,
            "arm_order": arm_order,
            "trim_protocol": "drop lowest/highest 1/6, mean middle 2/3",
            "optimizer": "masked-clear AdamW (identical for every arm)",
            "arms": {
                "naive": "V0 writeback slice=1 + masked AdamW",
                "wb_v1": "V1 writeback slice=2 serial twin + masked AdamW",
                "wb_v2": "V2 writeback slice=2 concurrent twins + masked AdamW",
                "wb_prod_concurrent": (
                    "production torch_pipelined_index writeback concurrent "
                    "slice=2 + masked AdamW"),
            },
            "numeric_gates": {"status": "PASS", "small": small_gate,
                              "real_geometry": real_gates},
            "opt_only_ms": opt_only_by_ratio.get(str(ratios[0])),
            "opt_only_ms_by_ratio": opt_only_by_ratio,
            "rows": rows,
            "summary_by_ratio": by,
            "max_memory_allocated_gib_rank_max": max(memory),
            "source_sha256": {
                "probe": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "sga_backend": str(SGA_ROOT),
            },
            "hosts": [socket.gethostname()],
            "training_or_convergence_claim": False,
        }
        target = out / "harness_result.json"
        target.write_text(json.dumps(result, indent=1) + "\n")
        print(f"[wb-overlap] wrote {target}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
