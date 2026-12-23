#!/usr/bin/env python3
"""Direct reference-figure comparison for ready-slice compact optimization."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tpi_paths import (  # noqa: E402
    DATA_ROOT, FIXTURE_ROOT, SCRIPTS_DIR, SGA_ROOT, TPI_ROOT)
from s7_harness import Maskery  # noqa: E402
import core  # noqa: E402
from probe23_optwindow import (  # noqa: E402
    BEST_SLICES, fill_pattern, fill_rand, opt_step)
from sliceopt import (  # noqa: E402
    TorchPipelineIndexV2SliceOpt, build_slice_plans, require_complete,
    validate_slice_plans)
from sga.support import BucketSupport  # noqa: E402

SCHEMA = "tpi-direct-target-probe-v1"
RATIOS = (0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
ARMS = ("reference_ours", "reference_aa", "candidate_sliced_serial",
        "candidate", "candidate_aa")
VENDOR_SHA256 = {
    TPI_ROOT / "core/torch_pipeline_index_0.py": "b17f74d33c03210e3ae36e0ce43afd76fa79260283b40a6d51ddcc8a298ba6ca",
    TPI_ROOT / "core/torch_pipeline_index_2.py": "b6d6dee44411b4c52c4dc48147d4de0f20917764d3e7ac9c1c8d9516af0a8e24",
    SCRIPTS_DIR / "probe23_optwindow.py": "530edc40fbf5edd78e614bf28b275675e31c2defbff3b031fdbce2b5e415ef4a",
    SCRIPTS_DIR / "s7_harness.py": "d7a0a4abc86734ffdc37b44a1676a47c5da13b1e42f61471c4ab6671fb2a2f97",
}
SGA_PRODUCTION_SHA256 = {
    SGA_ROOT / "sga/plugins/optimizer/adamw.py": "3d70e707a4e1e451b218cd457e67e6a21316bca749c6eb7c0c26aaf5588b7dc0",
    SGA_ROOT / "sga/kernels.py": "dc7df15a4cefa9aaa374ac548aa6c08e080d1be54c5ae5c4a6f218af46bd26b3",
    SGA_ROOT / "sga/support.py": "2d93bcdcbe990fead4c58a0b2071c4672975e2167ca85ba76ebe3e57d74b0a56",
}


def validate_reference_assets():
    actual = {}
    for path, expected in VENDOR_SHA256.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"vendored reference asset changed: {path} {digest}")
        actual[str(path.relative_to(TPI_ROOT))] = digest
    strict = os.environ.get("TPI_STRICT_SGA_SHA256") == "1"
    for path, expected in SGA_PRODUCTION_SHA256.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        actual[str(path.relative_to(SGA_ROOT))] = digest
        if strict and digest != expected:
            raise RuntimeError(
                f"SGA production asset differs from recorded baseline: {path} "
                f"{digest} (expected {expected})")
    return actual


def trim90(samples):
    cut = max(1, int(round(0.125 * len(samples))))
    core_samples = sorted(samples)[cut:len(samples) - cut]
    return sum(core_samples) / len(core_samples)


def trim90_indices(samples):
    """Return the sorted sample indices used by trim90, without reordering ties."""
    order = sorted(range(len(samples)), key=lambda index: samples[index])
    cut = max(1, int(round(0.125 * len(samples))))
    return order[cut:len(samples) - cut]


def time_phase(fn, warmup, iters, completion_events=None, ready_events=None,
               stage_events=None):
    """Retain rank/iteration data and optional in-window event boundaries."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    samples = []
    ready_samples = []
    stage_samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        # Only the main-stream stop event is synchronized before the gate.
        # device-wide synchronize afterwards is cleanup, not part of timing.
        stop.synchronize()
        if completion_events is not None:
            require_complete(completion_events())
        if ready_events is not None:
            ready_samples.append([
                start.elapsed_time(event) for event in ready_events()])
        if stage_events is not None:
            events = stage_events()
            ar_done = events["ar_done"][0]
            stage_samples.append({
                "pack_ms": start.elapsed_time(events["pack_done"]),
                "allreduce_ms": events["pack_done"].elapsed_time(ar_done),
                "unpack_ms": ar_done.elapsed_time(events["unpack_done"]),
                "optimizer_ms": events["unpack_done"].elapsed_time(stop),
            })
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(stop))
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (samples, ready_samples, stage_samples))
    if dist.get_rank() != 0:
        return None
    trims = [trim90(item[0]) for item in gathered]
    phase = {
        "ms_iter_by_rank": {str(i): item[0] for i, item in enumerate(gathered)},
        "trim90_by_rank": trims,
        "rank_max": max(trims),
    }
    if ready_events is not None:
        phase["ar_ready_ms_iter_by_rank"] = {
            str(i): item[1] for i, item in enumerate(gathered)}
        phase["completion_gate_pass"] = True
    if stage_events is not None:
        phase["stage_ms_iter_by_rank"] = {
            str(i): item[2] for i, item in enumerate(gathered)}
    return phase


def compare_tensors(actual, expected, rtol=1e-6, atol=1e-7):
    """Chunked comparison avoids a second model-sized boolean/diff tensor."""
    max_abs = 0.0
    mismatches = 0
    chunk = 8 << 20
    for lo in range(0, actual.numel(), chunk):
        a = actual[lo:lo + chunk]
        b = expected[lo:lo + chunk]
        close = torch.isclose(a, b, rtol=rtol, atol=atol)
        mismatches += int((~close).sum().item())
        if not torch.equal(a, b):
            max_abs = max(max_abs, float((a - b).abs().max().item()))
    return {"max_abs": max_abs, "mismatch": mismatches,
            "rtol": rtol, "atol": atol}


def require_close(label, actual, expected):
    metrics = compare_tensors(actual, expected)
    if metrics["mismatch"]:
        raise RuntimeError(f"{label}: {metrics}")
    return metrics


def fill_state_range(param, m, v, dense_lo, dense_hi, rank):
    # Reproduce fill_pattern's original global 4M chunks exactly.  A single
    # model-scale FP32 arange is not a valid substitute above 2^24.
    chunk = 4 << 20
    n = param.numel()
    first = dense_lo // chunk * chunk
    for base in range(first, dense_hi, chunk):
        end = min(base + chunk, n)
        coords = torch.arange(base, end, device=param.device,
                              dtype=torch.float32)
        lo = max(base, dense_lo)
        hi = min(end, dense_hi)
        local = coords[lo - base:hi - base]
        param[lo:hi] = (local % 97.0) * 1e-3
        m[lo:hi] = (local % 13.0) * 1e-2
        v[lo:hi] = (local % 7.0) * 1e-3 + 1e-2


def add_second_step_payload(grad, rank):
    chunk = 4 << 20
    for lo in range(0, grad.numel(), chunk):
        hi = min(lo + chunk, grad.numel())
        coords = torch.arange(lo, hi, device=grad.device, dtype=torch.float32)
        grad[lo:hi] += (coords % 17.0) * 1e-3 + float(rank) * 1e-4


def check_postpack_grad(grad, support, rank):
    mismatch = 0
    chunk = 4 << 20
    for lo in range(0, grad.numel(), chunk):
        hi = min(lo + chunk, grad.numel())
        coords = torch.arange(lo, hi, device=grad.device, dtype=torch.float32)
        expected = coords % 1009.0 + float(rank)
        expected[support.mask_u8[lo:hi] != 0] = 0.0
        mismatch += int((grad[lo:hi] != expected).sum().item())
    if mismatch:
        raise RuntimeError(f"post-pack grad mismatch: {mismatch}")
    return {"mismatch": 0, "selected_clear": True,
            "unselected_preserved": True}


def pending_gate_negative_control():
    """Prove that require_complete can see work hidden from the main stream."""
    blocker = torch.cuda.Stream()
    with torch.cuda.stream(blocker):
        torch.cuda._sleep(1_000_000_000)
        gate = torch.cuda.Event()
        gate.record(blocker)
    stream = torch.cuda.Stream()
    stream.wait_event(gate)
    with torch.cuda.stream(stream):
        pending = torch.cuda.Event()
        pending.record(stream)
    # Record the independent stop event on its own non-default stream: on
    # DCU/HIP the legacy default stream intermittently waits on the blocker
    # stream, which would synchronize the pending work and mask the gate.
    stop_stream = torch.cuda.Stream()
    stop = torch.cuda.Event()
    with torch.cuda.stream(stop_stream):
        stop.record(stop_stream)
    stop.synchronize()
    rejected = False
    try:
        require_complete([pending])
    except RuntimeError:
        rejected = True
    torch.cuda.synchronize()
    if not rejected:
        raise RuntimeError("pending-work negative control was not rejected")
    return {"status": "PASS_REJECTED"}


def small_lifecycle_check(backend, plain, rd, rank, slices=4):
    n = 8 << 20
    previous_slices = backend.slices
    backend.slices = slices
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(4242)
    mask = (torch.rand(n, device=device, generator=generator) < 0.30).to(
        torch.uint8)
    support = BucketSupport(mask_u8=mask)
    plans = build_slice_plans(support, slices)
    validate_slice_plans(plans, support, independent_compact=True)

    def alloc():
        return torch.empty(n, dtype=torch.float32, device=device)

    ga, pa, ma, va = alloc(), alloc(), alloc(), alloc()
    gb, pb, mb, vb = alloc(), alloc(), alloc(), alloc()
    fill_pattern(ga, pa, ma, va, n, device, rank)
    fill_pattern(gb, pb, mb, vb, n, device, rank)

    def opt_a(plan, values):
        opt_step(pa[plan.dense_lo:plan.dense_hi],
                 ga[plan.dense_lo:plan.dense_hi],
                 ma[plan.dense_lo:plan.dense_hi],
                 va[plan.dense_lo:plan.dense_hi], "compact",
                 idx=plan.support.idx, values=values,
                 dt=plan.support.dir_table)

    step_metrics = []
    finite_values = None
    for step in (1, 2):
        if step == 2:
            add_second_step_payload(ga, rank)
            add_second_step_payload(gb, rank)
        reference_values = backend.allreduce_sparse(
            gb, support, plain, 1.0, rd, 100 + step).clone()
        opt_step(pb, gb, mb, vb, "compact", idx=support.idx,
                 values=reference_values, dt=support.dir_table)
        candidate_values = backend.allreduce_sparse_sliceopt(
            ga, support, plain, 1.0, rd, 100 + step, plans, opt_a)
        torch.cuda.synchronize()
        require_complete(backend.completion_events())
        metrics = {
            "step": step,
            "values": require_close("small values", candidate_values,
                                    reference_values),
            "param": require_close("small param", pa, pb),
            "m": require_close("small m", ma, mb),
            "v": require_close("small v", va, vb),
            "grad": require_close("small grad", ga, gb),
        }
        step_metrics.append(metrics)
        finite_values = reference_values

    # Each local call sees finite values only for its own ready segment.  Any
    # erroneous read from another segment encounters NaN and fails the check.
    canary_metrics = []
    for i, plan in enumerate(plans):
        fill_pattern(gb, pb, mb, vb, n, device, rank)
        opt_step(pb, gb, mb, vb, "compact", idx=support.idx,
                 values=finite_values, dt=support.dir_table)
        references = [t[plan.dense_lo:plan.dense_hi].clone()
                      for t in (pb, mb, vb)]
        fill_state_range(pb, mb, vb, plan.dense_lo, plan.dense_hi, rank)
        canary = torch.full_like(finite_values, float("nan"))
        canary[plan.lo:plan.hi] = finite_values[plan.lo:plan.hi]
        opt_step(pb[plan.dense_lo:plan.dense_hi],
                 gb[plan.dense_lo:plan.dense_hi],
                 mb[plan.dense_lo:plan.dense_hi],
                 vb[plan.dense_lo:plan.dense_hi], "compact",
                 idx=plan.support.idx, values=canary[plan.lo:plan.hi],
                 dt=plan.support.dir_table)
        canary_metrics.append({
            "slice": i,
            "param": require_close(f"canary {i} param", pb[plan.dense_lo:plan.dense_hi], references[0]),
            "m": require_close(f"canary {i} m",
                               mb[plan.dense_lo:plan.dense_hi], references[1]),
            "v": require_close(f"canary {i} v", vb[plan.dense_lo:plan.dense_hi], references[2]),
        })

    result = {
        "status": "PASS", "N": n, "slices": slices,
        "two_step": step_metrics, "not_ready_canary": canary_metrics,
        "completion_negative_control": pending_gate_negative_control(),
    }
    del ga, pa, ma, va, gb, pb, mb, vb, support, plans, finite_values
    backend.slices = previous_slices
    torch.cuda.empty_cache()
    return result


def validate_real_ratio(backend, support, plans, grad, param, m, v,
                        plain, rd, rank):
    """Validate every local range against the full sequential compact step."""
    validate_slice_plans(plans, support, independent_compact=True)
    n = grad.numel()
    fill_pattern(grad, param, m, v, n, grad.device, rank)
    initial_restore = []
    for i, plan in enumerate(plans):
        references = [t[plan.dense_lo:plan.dense_hi].clone()
                      for t in (param, m, v)]
        fill_state_range(param, m, v, plan.dense_lo, plan.dense_hi, rank)
        restore_metrics = {"slice": i}
        for name, tensor, reference in zip(
                ("param", "m", "v"), (param, m, v), references):
            restore_metrics[name] = compare_tensors(
                tensor[plan.dense_lo:plan.dense_hi], reference,
                rtol=0.0, atol=0.0)
            if restore_metrics[name]["mismatch"]:
                raise RuntimeError(
                    f"initial restore slice {i} {name}: {restore_metrics[name]}")
        initial_restore.append(restore_metrics)
        del references
    values = backend.allreduce_sparse(grad, support, plain, 1.0, rd, 0)

    def opt_local(plan, local_values):
        opt_step(param[plan.dense_lo:plan.dense_hi],
                 grad[plan.dense_lo:plan.dense_hi],
                 m[plan.dense_lo:plan.dense_hi],
                 v[plan.dense_lo:plan.dense_hi], "compact",
                 idx=plan.support.idx, values=local_values,
                 dt=plan.support.dir_table)

    opt_step(param, grad, m, v, "compact", idx=support.idx,
             values=values, dt=support.dir_table)
    slice_results = []
    for i, plan in enumerate(plans):
        references = [t[plan.dense_lo:plan.dense_hi].clone()
                      for t in (param, m, v)]
        fill_state_range(param, m, v, plan.dense_lo, plan.dense_hi, rank)
        opt_local(plan, values[plan.lo:plan.hi])
        metrics = {"slice": i, "dense_range": [plan.dense_lo, plan.dense_hi]}
        for name, tensor, reference in zip(
                ("param", "m", "v"), (param, m, v), references):
            metrics[name] = require_close(
                f"real slice {i} {name}",
                tensor[plan.dense_lo:plan.dense_hi], reference)
        slice_results.append(metrics)
        del references
    grad_check = check_postpack_grad(grad, support, rank)
    torch.cuda.synchronize()
    return {"status": "PASS", "N": n, "k": support.idx.numel(),
            "slices": len(plans), "initial_restore_bitwise": initial_restore,
            "slice_checks": slice_results, "grad": grad_check}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("llama", "qwen", "gpt"), required=True)
    parser.add_argument("--ratios", default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--run-id", type=int, default=1)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--numeric-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ratios = [float(item) for item in args.ratios.split(",")]
    if not ratios or any(r not in RATIOS for r in ratios):
        raise ValueError(f"ratios must be drawn from {RATIOS}: {ratios}")
    if not args.numeric_only and (args.iters != 120 or args.warmup != 25):
        raise ValueError("direct performance protocol is fixed at warmup=25, iters=120")
    if args.numeric_only and not args.smoke:
        raise ValueError("numeric-only is a development smoke and needs --smoke")
    if not args.numeric_only and not args.smoke and int(os.environ["WORLD_SIZE"]) != 32:
        raise ValueError("direct performance comparison requires dp32")
    reference_assets = validate_reference_assets()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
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
    backend = TorchPipelineIndexV2SliceOpt(
        SimpleNamespace(emission="compact", slices=2))
    backend.prepare(plain, device)
    if rank == 0:
        print("[direct] reference V0/V2 prepared", flush=True)

    small = small_lifecycle_check(backend, plain, rd, rank)
    if rank == 0:
        print("[direct] small two-step/canary/completion gates PASS", flush=True)
    maskery = Maskery(device, args.model)
    n = maskery.N
    grad = torch.empty(n, dtype=torch.float32, device=device)
    param = torch.empty(n, dtype=torch.float32, device=device)
    m = torch.empty(n, dtype=torch.float32, device=device)
    v = torch.empty(n, dtype=torch.float32, device=device)
    rows = []
    real_checks = []
    dense_pre_ms = None

    def emit(row):
        if rank == 0:
            rows.append(row)
            print(json.dumps({key: value for key, value in row.items()
                              if key in ("arm", "r", "comm_ms", "opt_ms", "total_ms")}),
                  flush=True)

    def dense_comm():
        dist.all_reduce(grad, op=rd)

    if not args.numeric_only:
        phase = time_phase(dense_comm, args.warmup, args.iters)
        if rank == 0:
            dense_pre_ms = phase["rank_max"]
            rows.append({"model": args.model, "arm": "dense_pre",
                         "comm_ms": phase["rank_max"], "comm": phase})

    for ratio in ratios:
        support = maskery.support(ratio)
        slices = BEST_SLICES.get(args.model, {}).get(str(ratio), 2)
        backend.slices = slices
        plans = build_slice_plans(support, slices)
        real = validate_real_ratio(
            backend, support, plans, grad, param, m, v, plain, rd, rank)
        real["ratio"] = ratio
        real_checks.append(real)
        maskery._scores.clear()
        torch.cuda.empty_cache()
        if rank == 0:
            print(f"[direct] real numeric r={ratio:.2f} PASS", flush=True)

        def opt_local(plan, values):
            opt_step(param[plan.dense_lo:plan.dense_hi],
                     grad[plan.dense_lo:plan.dense_hi],
                     m[plan.dense_lo:plan.dense_hi],
                     v[plan.dense_lo:plan.dense_hi], "compact",
                     idx=plan.support.idx, values=values,
                     dt=plan.support.dir_table)

        def comm_reference():
            return backend.allreduce_sparse(
                grad, support, plain, 1.0, rd, 0)

        def run_arm(arm, comm_fn, opt_fn, total_fn, stage=None,
                    completion_events=None, ready_events=None):
            if args.numeric_only:
                return
            fill_rand(grad, device, rank)
            if stage is not None:
                stage()
            opt_phase = time_phase(opt_fn, args.warmup, args.iters)
            fill_rand(grad, device, rank)
            comm_phase = time_phase(comm_fn, args.warmup, args.iters)
            fill_rand(grad, device, rank)
            total_phase = time_phase(
                total_fn, args.warmup, args.iters,
                completion_events=completion_events, ready_events=ready_events)
            if rank != 0:
                return
            row = {
                "model": args.model, "r": ratio, "arm": arm,
                "slices": 1 if arm in ("baseline", "dense") else slices,
                "emission": ("writeback" if arm == "baseline" else
                             "-" if arm == "dense" else "compact"),
                "N": n, "k_realized": support.idx.numel(),
                "comm_ms": comm_phase["rank_max"],
                "opt_ms": opt_phase["rank_max"],
                "total_ms": total_phase["rank_max"],
                "comm": comm_phase, "opt": opt_phase, "total": total_phase,
                "additivity_ms": (total_phase["rank_max"]
                                  - comm_phase["rank_max"]
                                  - opt_phase["rank_max"]),
            }
            if arm != "dense":
                row["U"] = (support.idx.numel() / n * dense_pre_ms
                            / comm_phase["rank_max"])
            if arm.startswith("candidate"):
                row["overlap_credit_ms"] = -row["additivity_ms"]
            if ready_events is not None:
                ready_max = {
                    r: [max(items) for items in iterations]
                    for r, iterations in
                    total_phase["ar_ready_ms_iter_by_rank"].items()}
                trims = [trim90(values) for _, values in
                         sorted(ready_max.items(), key=lambda item: int(item[0]))]
                row["comm_complete_in_total_ms"] = max(trims)
            emit(row)

        def opt_dense():
            opt_step(param, grad, m, v, "plain")

        run_arm("dense", dense_comm, opt_dense,
                lambda: (dense_comm(), opt_dense()))

        v0.emission = "writeback"

        def comm_baseline():
            v0.allreduce_sparse(grad, support, plain, 1.0, rd, 0)

        def opt_baseline():
            opt_step(param, grad, m, v, "masked", mask=support.mask_u8)

        run_arm("baseline", comm_baseline, opt_baseline,
                lambda: (comm_baseline(), opt_baseline()), stage=comm_baseline)

        staged = {}

        def stage_reference():
            staged["reference"] = comm_reference()

        def opt_reference():
            opt_step(param, grad, m, v, "compact", idx=support.idx,
                     values=staged["reference"], dt=support.dir_table)

        def total_reference():
            values = comm_reference()
            opt_step(param, grad, m, v, "compact", idx=support.idx,
                     values=values, dt=support.dir_table)

        def stage_serial():
            staged["serial"] = comm_reference()

        def opt_serial():
            for plan in plans:
                opt_local(plan, staged["serial"][plan.lo:plan.hi])

        def total_serial():
            values = comm_reference()
            for plan in plans:
                opt_local(plan, values[plan.lo:plan.hi])

        def stage_candidate():
            staged["candidate"] = comm_reference()

        def opt_candidate():
            for plan in plans:
                opt_local(plan, staged["candidate"][plan.lo:plan.hi])

        def total_candidate():
            backend.allreduce_sparse_sliceopt(
                grad, support, plain, 1.0, rd, 0, plans, opt_local,
                timing_events=True)

        functions = {
            "reference_ours": (comm_reference, opt_reference, total_reference,
                               stage_reference, None, None),
            "reference_aa": (comm_reference, opt_reference, total_reference,
                             stage_reference, None, None),
            "candidate_sliced_serial": (comm_reference, opt_serial, total_serial,
                                        stage_serial, None, None),
            "candidate": (comm_reference, opt_candidate, total_candidate,
                          stage_candidate, backend.completion_events,
                          lambda: backend.last_ar_done),
            "candidate_aa": (comm_reference, opt_candidate, total_candidate,
                             stage_candidate, backend.completion_events,
                             lambda: backend.last_ar_done),
        }
        order = list(ARMS)
        if args.run_id % 2 == 0:
            order.reverse()
        for arm in order:
            run_arm(arm, *functions[arm])
        del support, plans, staged
        torch.cuda.empty_cache()

    if not args.numeric_only:
        phase = time_phase(dense_comm, args.warmup, args.iters)
        if rank == 0:
            rows.append({"model": args.model, "arm": "dense_post",
                         "comm_ms": phase["rank_max"], "comm": phase})

    memory = [None] * world
    dist.all_gather_object(
        memory, torch.cuda.max_memory_allocated() / float(1 << 30))
    if rank == 0:
        result = {
            "schema": SCHEMA,
            "status": "PASS",
            "scope": "native single flat FP32 bucket; real abs_m support; synthetic FP32 payload; communication+optimizer microbenchmark only",
            "measurement_status": (
                "NOT_MEASURED_NUMERIC_ONLY" if args.numeric_only else
                "DEVELOPMENT_CUDA_EVENTS_NOT_DIRECT_TARGET" if args.smoke else
                "MEASURED_CUDA_EVENTS"),
            "model": args.model, "ratios": ratios, "run_id": args.run_id,
            "world": world, "warmup": args.warmup, "iters": args.iters,
            "numeric_only": args.numeric_only, "smoke": args.smoke,
            "numeric_gates": {"status": "PASS", "small": small,
                              "real_geometry": real_checks},
            "rows": rows,
            "reference_assets_sha256": reference_assets,
            "max_memory_allocated_gib_by_rank": memory,
            "max_memory_allocated_gib_rank_max": max(memory),
            "production_code_modified": False,
            "training_or_convergence_claim": False,
        }
        out.mkdir(parents=True, exist_ok=True)
        target = out / "harness_result.json"
        target.write_text(json.dumps(result, indent=1) + "\n")
        print(f"[direct] wrote {target}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
