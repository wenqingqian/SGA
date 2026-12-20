#!/usr/bin/env python3
"""Four-arm Top-k contribution grid with symmetric CUDA-event timing."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tpi_paths import (  # noqa: E402
    DATA_ROOT, FIXTURE_ROOT, SCRIPTS_DIR, SGA_ROOT, TPI_ROOT)
import sga  # noqa: E402,F401
from s7_harness import Maskery  # noqa: E402
import core  # noqa: E402
from probe23_optwindow import BEST_SLICES, fill_pattern, fill_rand, opt_step  # noqa: E402
from alignedopt import (  # noqa: E402
    TorchPipelineIndexV2AlignedOpt, build_aligned_plans, require_complete)
from probe_direct_target import (  # noqa: E402
    RATIOS, require_close, validate_reference_assets)
from probe_aligned_target import (  # noqa: E402
    naive_writeback_with_events, opt_aligned, record_ready_events,
    small_lifecycle_check, small_naive_instrumented_check, validate_real_ratio)
from sga.kernels import pack_selected  # noqa: E402
from sga.support import BucketSupport  # noqa: E402

SCHEMA = "topk-contribution-grid-v1"
ARMS = ("a", "b", "c", "d")
EXPECTED_WORLD = {"dp8": 8, "dp16": 16, "dp32": 32}


def trim_indices(samples):
    """Discard the lowest/highest sixth, then retain the middle two thirds."""
    cut = int(round(len(samples) / 6))
    order = sorted(range(len(samples)), key=lambda index: samples[index])
    return sorted(order[cut:len(samples) - cut])


def mean(values):
    return math.fsum(values) / len(values)


def last_ar(start, events):
    elapsed = [start.elapsed_time(event) for event in events]
    index = max(range(len(events)), key=lambda item: elapsed[item])
    return index, elapsed[index]


def time_phase(fn, warmup, iters, kind, events_fn=None, completion_events=None):
    """Time complete iterations and retain all rank/iteration measurements."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    total_samples = []
    component_samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        if completion_events is not None:
            require_complete(completion_events())
        components = {}
        if kind != "opt":
            events = events_fn()
            ar_done = events["ar_done"]
            ar_index, communication = last_ar(start, ar_done)
            if kind == "a":
                pack = start.elapsed_time(events["pack_done"])
                components = {
                    "pack_ms": pack,
                    "allreduce_ms": events["pack_done"].elapsed_time(ar_done[ar_index]),
                    "unpack_ms": ar_done[ar_index].elapsed_time(events["unpack_done"]),
                    "optimizer_ms": events["unpack_done"].elapsed_time(stop),
                }
            elif kind == "b":
                pack = start.elapsed_time(events["pack_done"])
                components = {
                    "pack_ms": pack,
                    "allreduce_ms": events["pack_done"].elapsed_time(ar_done[ar_index]),
                    "fused_optimizer_ms": ar_done[ar_index].elapsed_time(stop),
                }
            elif kind == "c":
                components = {
                    "communication_ms": communication,
                    "fused_optimizer_ms": ar_done[ar_index].elapsed_time(stop),
                }
            elif kind != "d":
                raise ValueError(kind)
            # d deliberately keeps only the mixed total. An AR event is not a
            # valid communication/non-communication decomposition boundary.
        torch.cuda.synchronize()
        total_samples.append(start.elapsed_time(stop))
        component_samples.append(components)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (total_samples, component_samples))
    if dist.get_rank() != 0:
        return None
    per_rank = []
    for rank, (totals, _) in enumerate(gathered):
        indices = trim_indices(totals)
        per_rank.append(mean([totals[index] for index in indices]))
    critical_rank = max(range(len(per_rank)), key=lambda rank: per_rank[rank])
    totals, components = gathered[critical_rank]
    indices = trim_indices(totals)
    names = tuple(components[0]) if components and components[0] else ()
    component_means = {
        name: mean([components[index][name] for index in indices]) for name in names
    }
    residuals = [
        totals[index] - math.fsum(components[index].values())
        for index in indices
    ] if names else []
    if residuals and max(abs(value) for value in residuals) > 0.05:
        raise RuntimeError(f"component identity failed for {kind}: {residuals}")
    return {
        "kind": kind,
        "total_ms": per_rank[critical_rank],
        "trimmed_mean_by_rank": per_rank,
        "critical_rank": critical_rank,
        "trim_iteration_indices": indices,
        "components": component_means,
        "identity_residual_ms": mean(residuals) if residuals else None,
        "max_identity_residual_ms": max(abs(value) for value in residuals) if residuals else None,
        "ms_iter_by_rank": {str(rank): values for rank, (values, _) in enumerate(gathered)},
        "components_iter_by_rank": {
            str(rank): values for rank, (_, values) in enumerate(gathered)
        },
    }


def v0_compact_with_events(v0, grad, support, plain, rd, slices, timing):
    """Mirror V0 compact and expose pack/AR boundaries for arm b."""
    if v0.emission != "compact":
        raise ValueError("instrumented compact path requires compact emission")
    indices = support.idx
    k = indices.numel()
    if k == 0:
        raise ValueError("the contribution grid requires non-empty support")
    buf = v0._buf(0, k, grad.dtype, grad.device)
    values = buf[:k]
    pack_selected(grad, indices, values, 1.0)
    pack_done = torch.cuda.Event(enable_timing=True)
    pack_done.record()
    torch.distributed.all_reduce(values, op=rd, group=plain, async_op=True).wait()
    record_ready_events(timing, slices)
    timing["pack_done"] = pack_done
    return values


def small_compact_instrumented_check(v0, plain, rd, rank):
    """Compare instrumented arm-b compact path with frozen V0 compact."""
    n = 8 << 20
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(4242)
    support = BucketSupport(mask_u8=(
        torch.rand(n, device=device, generator=generator) < 0.30).to(torch.uint8))

    def alloc():
        return torch.empty(n, dtype=torch.float32, device=device)

    ga, pa, ma, va = alloc(), alloc(), alloc(), alloc()
    gb, pb, mb, vb = alloc(), alloc(), alloc(), alloc()
    fill_pattern(ga, pa, ma, va, n, device, rank)
    fill_pattern(gb, pb, mb, vb, n, device, rank)
    v0.emission = "compact"
    expected_values = v0.allreduce_sparse(gb, support, plain, 1.0, rd, 0).clone()
    timing = {}
    actual_values = v0_compact_with_events(v0, ga, support, plain, rd, 4, timing)
    opt_step(pa, ga, ma, va, "compact", idx=support.idx,
             values=actual_values, dt=support.dir_table)
    opt_step(pb, gb, mb, vb, "compact", idx=support.idx,
             values=expected_values, dt=support.dir_table)
    torch.cuda.synchronize()
    result = {"status": "PASS", "N": n,
              "values": require_close("instrumented compact values", actual_values, expected_values)}
    for name, actual, expected in (("param", pa, pb), ("m", ma, mb),
                                   ("v", va, vb), ("grad", ga, gb)):
        result[name] = require_close(f"instrumented compact {name}", actual, expected)
    del ga, pa, ma, va, gb, pb, mb, vb, support, timing, actual_values, expected_values
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("llama", "qwen", "gpt"), required=True)
    parser.add_argument("--scale", choices=tuple(EXPECTED_WORLD), required=True)
    parser.add_argument("--ratios", default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--run-id", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--numeric-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.warmup < 20 or args.iters < 50:
        raise ValueError("protocol requires warmup>=20 and loop>=50")
    ratios = [float(item) for item in args.ratios.split(",")]
    if not ratios or any(ratio not in RATIOS for ratio in ratios):
        raise ValueError(f"ratios must be drawn from {RATIOS}: {ratios}")
    if args.numeric_only and not args.smoke:
        raise ValueError("numeric-only requires --smoke")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    expected_world = EXPECTED_WORLD[args.scale]
    if world != expected_world:
        raise ValueError(f"{args.scale} requires world={expected_world}, got {world}")
    reference_assets = validate_reference_assets()

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl")
    plain = dist.group.WORLD
    rd = dist.ReduceOp.AVG
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    v0 = core.get(0, SimpleNamespace(emission="writeback"))
    v0.prepare(plain, device)
    naive_small = small_naive_instrumented_check(v0, plain, rd, rank)
    compact_small = small_compact_instrumented_check(v0, plain, rd, rank)
    backend = TorchPipelineIndexV2AlignedOpt(
        SimpleNamespace(emission="compact", slices=2))
    backend.prepare(plain, device)
    small = small_lifecycle_check(backend, plain, rd, rank)
    if rank == 0:
        print("[grid] all small numeric gates PASS", flush=True)

    maskery = Maskery(device, args.model)
    n = maskery.N
    grad = torch.empty(n, dtype=torch.float32, device=device)
    param = torch.empty(n, dtype=torch.float32, device=device)
    m = torch.empty(n, dtype=torch.float32, device=device)
    v = torch.empty(n, dtype=torch.float32, device=device)
    rows = []
    real_checks = []
    execution_orders = {}

    for ratio_index, ratio in enumerate(ratios):
        support = maskery.support(ratio)
        maskery._scores.clear()
        torch.cuda.empty_cache()
        slices = BEST_SLICES.get(args.model, {}).get(str(ratio), 2)
        backend.slices = slices
        plans = build_aligned_plans(support, slices)
        real = validate_real_ratio(
            backend, support, plans, grad, param, m, v, plain, rd, rank)
        real["ratio"] = ratio
        real_checks.append(real)
        if rank == 0:
            print(f"[grid] real numeric r={ratio:.2f} PASS", flush=True)
        timing = {}
        staged = {}

        def comm_reference():
            return backend.allreduce_sparse(grad, support, plain, 1.0, rd, 0)

        def opt_compact(values):
            opt_step(param, grad, m, v, "compact", idx=support.idx,
                     values=values, dt=support.dir_table)

        def opt_ranges(values):
            for plan in plans:
                opt_aligned(plan, support, values, param, grad, m, v)

        def comm_a():
            v0.emission = "writeback"
            v0.allreduce_sparse(grad, support, plain, 1.0, rd, 0)

        def opt_a():
            opt_step(param, grad, m, v, "masked", mask=support.mask_u8)

        def total_a():
            v0.emission = "writeback"
            naive_writeback_with_events(v0, grad, support, plain, rd, slices, timing)
            opt_a()

        def comm_b():
            v0.emission = "compact"
            return v0.allreduce_sparse(grad, support, plain, 1.0, rd, 0)

        def stage_b():
            staged["b"] = comm_b()

        def opt_b():
            opt_compact(staged["b"])

        def total_b():
            values = v0_compact_with_events(v0, grad, support, plain, rd, slices, timing)
            opt_compact(values)

        def stage_c():
            staged["c"] = comm_reference()

        def opt_c():
            opt_compact(staged["c"])

        def total_c():
            values = comm_reference()
            record_ready_events(timing, slices)
            opt_compact(values)

        def opt_d():
            opt_ranges(staged["c"])

        def total_d():
            backend.allreduce_sparse_alignedopt(
                grad, support, plain, 1.0, rd, 0, plans,
                lambda plan, values: opt_aligned(plan, support, values, param, grad, m, v),
                timing_events=True)

        def run_arm(arm, opt_fn, total_fn, stage_fn, events_fn, completion_fn=None):
            if args.numeric_only:
                return
            fill_rand(grad, device, rank)
            stage_fn()
            opt_phase = time_phase(opt_fn, args.warmup, args.iters, "opt")
            fill_rand(grad, device, rank)
            total_phase = time_phase(
                total_fn, args.warmup, args.iters, arm, events_fn, completion_fn)
            if rank != 0:
                return
            row = {
                "model": args.model, "scale": args.scale, "r": ratio, "arm": arm,
                "slices": 1 if arm in ("a", "b") else slices,
                "N": n, "k_realized": support.idx.numel(),
                "opt_only_ms": opt_phase["total_ms"],
                "total_ms": total_phase["total_ms"],
                "components": total_phase["components"],
                "opt_only": opt_phase, "total": total_phase,
            }
            component = total_phase["components"]
            optimizer_key = "optimizer_ms" if arm == "a" else "fused_optimizer_ms"
            if optimizer_key in component:
                difference = component[optimizer_key] - opt_phase["total_ms"]
                tolerance = max(0.5, 0.05 * opt_phase["total_ms"])
                row["optimizer_crosscheck"] = {
                    "difference_ms": difference,
                    "tolerance_ms": tolerance,
                    "pass": abs(difference) <= tolerance,
                }
                if not row["optimizer_crosscheck"]["pass"]:
                    raise RuntimeError(f"optimizer crosscheck failed for {arm}: {row}")
            rows.append(row)
            print(json.dumps({"arm": arm, "r": ratio, "total_ms": row["total_ms"],
                              "components": row["components"],
                              "opt_only_ms": row["opt_only_ms"]}), flush=True)

        functions = {
            "a": (opt_a, total_a, comm_a, lambda: timing, None),
            "b": (opt_b, total_b, stage_b, lambda: timing, None),
            "c": (opt_c, total_c, stage_c, lambda: timing, None),
            "d": (opt_d, total_d, stage_c,
                  lambda: {"ar_done": backend.last_ar_done}, backend.completion_events),
        }
        order = list(ARMS)
        if (ratio_index + args.run_id) % 2 == 0:
            order.reverse()
        execution_orders[str(ratio)] = order
        for arm in order:
            run_arm(arm, *functions[arm])
        if not args.numeric_only and rank == 0:
            by_arm = {row["arm"]: row for row in rows if row["r"] == ratio}
            totals = {arm: by_arm[arm]["total_ms"] for arm in ARMS}
            saved = {"b": totals["a"] - totals["b"],
                     "c": totals["b"] - totals["c"],
                     "d": totals["c"] - totals["d"]}
            previous = {"b": "a", "c": "b", "d": "c"}
            for arm, value in saved.items():
                by_arm[arm]["saved_ms"] = value
                by_arm[arm]["saved_pct_of_previous"] = 100 * value / totals[previous[arm]]
                by_arm[arm]["saved_pct_of_naive"] = 100 * value / totals["a"]
            residual = totals["a"] - totals["d"] - math.fsum(saved.values())
            if abs(residual) > 1e-6:
                raise RuntimeError(f"contribution identity failed: r={ratio} {residual}")
        del support, plans, timing, staged
        backend._bufs.clear()
        v0._bufs.clear()
        torch.cuda.empty_cache()

    memory = [None] * world
    dist.all_gather_object(memory, torch.cuda.max_memory_allocated() / float(1 << 30))
    if rank == 0:
        result = {
            "schema": SCHEMA,
            "status": "PASS",
            "scope": "single flat FP32 bucket; real abs_m support; synthetic FP32 payload; direct communication+optimizer microbenchmark only",
            "measurement_status": (
                "NOT_MEASURED_NUMERIC_ONLY" if args.numeric_only else
                "DEVELOPMENT_CUDA_EVENTS" if args.smoke else "MEASURED_CUDA_EVENTS"),
            "model": args.model, "scale": args.scale, "ratios": ratios,
            "run_id": args.run_id, "world": world,
            "warmup": args.warmup, "iters": args.iters,
            "trim_protocol": "remove lowest and highest 1/6 of samples (1/3 total), average the remaining 2/3",
            "component_contract": {
                "a": ["pack_ms", "allreduce_ms", "unpack_ms", "optimizer_ms"],
                "b": ["pack_ms", "allreduce_ms", "fused_optimizer_ms", "saved_ms"],
                "c": ["communication_ms", "fused_optimizer_ms", "saved_ms"],
                "d": ["total_ms", "saved_ms; no comm/non-comm split"],
            },
            "numeric_only": args.numeric_only, "smoke": args.smoke,
            "numeric_gates": {"status": "PASS", "naive": naive_small,
                              "compact": compact_small, "aligned": small,
                              "real_geometry": real_checks},
            "execution_orders": execution_orders,
            "rows": rows,
            "reference_assets_sha256": reference_assets,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "max_memory_allocated_gib_by_rank": memory,
            "max_memory_allocated_gib_rank_max": max(memory),
            "production_code_modified": False,
            "training_or_convergence_claim": False,
        }
        out.mkdir(parents=True, exist_ok=True)
        target = out / "harness_result.json"
        target.write_text(json.dumps(result, indent=1) + "\n")
        print(f"[grid] wrote {target}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
