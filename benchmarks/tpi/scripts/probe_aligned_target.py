#!/usr/bin/env python3
"""Direct reference-figure probe for aligned global-table ready-range AdamW."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tpi_paths import (  # noqa: E402
    DATA_ROOT, FIXTURE_ROOT, SCRIPTS_DIR, SGA_ROOT, TPI_ROOT)
import sga  # noqa: E402
from s7_harness import Maskery  # noqa: E402
import core  # noqa: E402
from probe23_optwindow import (  # noqa: E402
    BEST_SLICES, B1, B2, EPS, LR, STEP, WD, fill_pattern, fill_rand, opt_step)
from alignedopt import (  # noqa: E402
    TorchPipelineIndexV2AlignedOpt, build_aligned_plans, require_complete,
    validate_aligned_plans)
from probe_direct_target import (  # noqa: E402
    RATIOS, add_second_step_payload, check_postpack_grad, compare_tensors,
    fill_state_range, pending_gate_negative_control, require_close, time_phase,
    trim90_indices, validate_reference_assets)
from sga.kernels import scatter_selected  # noqa: E402
from sga.plugins.optimizer.adamw import adamw_grad_correct_compact  # noqa: E402
from sga.support import BucketSupport  # noqa: E402

SCHEMA = "tpi-aligned-contribution-probe-v2"
ALIGNED_ARMS = (
    "baseline", "baseline_aa", "fused_compact", "fused_aa",
    "reference_ours", "reference_aa", "candidate_sliced_serial",
    "candidate", "candidate_aa",
)


def require_close_host(label, actual, expected):
    """Compare a GPU range with a host snapshot without a second full GPU copy."""
    max_abs = 0.0
    mismatches = 0
    chunk = 4 << 20
    for lo in range(0, actual.numel(), chunk):
        hi = min(lo + chunk, actual.numel())
        expected_device = expected[lo:hi].to(actual.device)
        metrics = compare_tensors(actual[lo:hi], expected_device)
        max_abs = max(max_abs, metrics["max_abs"])
        mismatches += metrics["mismatch"]
    result = {"max_abs": max_abs, "mismatch": mismatches,
              "rtol": 1e-6, "atol": 1e-7}
    if mismatches:
        raise RuntimeError(f"{label}: {result}")
    return result


def opt_aligned(plan, support, values, param, grad, m, v):
    """Run original global-table blocks on one aligned dense record range."""
    adamw_grad_correct_compact(
        param[plan.dense_lo:plan.dense_hi],
        grad[plan.dense_lo:plan.dense_hi],
        m[plan.dense_lo:plan.dense_hi],
        v[plan.dense_lo:plan.dense_hi],
        support.idx, values, plan.dense_lo,
        LR, B1, B2, EPS, WD, STEP, dir_table=support.dir_table)


def record_ready_events(timing, slices):
    """Record measurement-only AR boundaries without changing the algorithm."""
    timing["ar_done"] = []
    for _ in range(slices):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        timing["ar_done"].append(event)


def envelope_summary(total_phase):
    """Use one critical rank and one trim set for T=C+R."""
    samples_by_rank = total_phase["ms_iter_by_rank"]
    critical_rank = max(
        (int(rank) for rank in samples_by_rank),
        key=lambda rank: total_phase["trim90_by_rank"][rank])
    rank = str(critical_rank)
    samples = samples_by_rank[rank]
    indices = trim90_indices(samples)
    ready = total_phase["ar_ready_ms_iter_by_rank"][rank]
    totals = [samples[index] for index in indices]
    envelopes = [max(ready[index]) for index in indices]
    exposed = [total - envelope for total, envelope in zip(totals, envelopes)]
    if any(envelope < 0 or envelope > total + 0.05
           for total, envelope in zip(totals, envelopes)):
        raise RuntimeError(f"AR envelope crosses total window on rank {rank}")
    residuals = [total - envelope - exposed_part
                 for total, envelope, exposed_part in zip(totals, envelopes, exposed)]
    return {
        "critical_rank": critical_rank,
        "trim_iteration_indices": indices,
        "T_total_ms": sum(totals) / len(totals),
        "C_envelope_ms": sum(envelopes) / len(envelopes),
        "R_noncomm_ms": sum(exposed) / len(exposed),
        "identity_residual_ms": sum(residuals) / len(residuals),
        "max_identity_residual_ms": max(abs(value) for value in residuals),
        "envelope_gate_pass": True,
    }


def naive_stage_summary(total_phase, envelope):
    """Summarize naive stages on the same rank and iterations as T=C+R."""
    rank = str(envelope["critical_rank"])
    indices = envelope["trim_iteration_indices"]
    totals = total_phase["ms_iter_by_rank"][rank]
    stages = total_phase["stage_ms_iter_by_rank"][rank]
    names = ("pack_ms", "allreduce_ms", "unpack_ms", "optimizer_ms")
    means = {
        name: sum(stages[index][name] for index in indices) / len(indices)
        for name in names
    }
    residuals = [
        totals[index] - sum(stages[index][name] for name in names)
        for index in indices
    ]
    if max(abs(value) for value in residuals) > 0.05:
        raise RuntimeError(f"naive stage identity failed on rank {rank}: {residuals}")
    means["identity_residual_ms"] = sum(residuals) / len(residuals)
    means["max_identity_residual_ms"] = max(abs(value) for value in residuals)
    return means


def naive_writeback_with_events(v0, grad, support, plain, rd, slices, timing):
    """Mirror V0 writeback and expose pack/AR/unpack event boundaries."""
    if v0.emission != "writeback":
        raise ValueError("instrumented naive path requires writeback emission")
    indices = support.idx
    k = indices.numel()
    if k == 0:
        raise ValueError("the direct contribution probe requires non-empty support")
    buf = v0._buf(0, k, grad.dtype, grad.device)
    values = buf[:k]
    torch.index_select(grad, 0, indices, out=values)
    pack_done = torch.cuda.Event(enable_timing=True)
    pack_done.record()
    torch.distributed.all_reduce(values, op=rd, group=plain, async_op=True).wait()
    record_ready_events(timing, slices)
    scatter_selected(grad, indices, values)
    unpack_done = torch.cuda.Event(enable_timing=True)
    unpack_done.record()
    timing["pack_done"] = pack_done
    timing["unpack_done"] = unpack_done


def small_naive_instrumented_check(v0, plain, rd, rank):
    """Prove that the event-carrying naive path preserves V0 end state."""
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
    v0.emission = "writeback"
    v0.allreduce_sparse(gb, support, plain, 1.0, rd, 0)
    opt_step(pb, gb, mb, vb, "masked", mask=support.mask_u8)
    timing = {}
    naive_writeback_with_events(v0, ga, support, plain, rd, 4, timing)
    opt_step(pa, ga, ma, va, "masked", mask=support.mask_u8)
    torch.cuda.synchronize()
    result = {"status": "PASS", "N": n}
    for name, actual, expected in (("param", pa, pb), ("m", ma, mb),
                                   ("v", va, vb), ("grad", ga, gb)):
        result[name] = require_close(f"instrumented naive {name}", actual, expected)
    del ga, pa, ma, va, gb, pb, mb, vb, support, timing
    torch.cuda.empty_cache()
    return result


def small_lifecycle_check(backend, plain, rd, rank, slices=4):
    n = 8 << 20
    previous_slices = backend.slices
    backend.slices = slices
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(4242)
    mask = (torch.rand(n, device=device, generator=generator) < 0.30).to(
        torch.uint8)
    support = BucketSupport(mask_u8=mask)
    plans = build_aligned_plans(support, slices)
    validate_aligned_plans(plans, support)

    def alloc():
        return torch.empty(n, dtype=torch.float32, device=device)

    ga, pa, ma, va = alloc(), alloc(), alloc(), alloc()
    gb, pb, mb, vb = alloc(), alloc(), alloc(), alloc()
    fill_pattern(ga, pa, ma, va, n, device, rank)
    fill_pattern(gb, pb, mb, vb, n, device, rank)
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
        candidate_values = backend.allreduce_sparse_alignedopt(
            ga, support, plain, 1.0, rd, 100 + step, plans,
            lambda plan, values: opt_aligned(
                plan, support, values, pa, ga, ma, va), timing_events=True)
        torch.cuda.synchronize()
        require_complete(backend.completion_events())
        step_metrics.append({
            "step": step,
            "values": require_close("aligned small values", candidate_values,
                                    reference_values),
            "param": require_close("aligned small param", pa, pb),
            "m": require_close("aligned small m", ma, mb),
            "v": require_close("aligned small v", va, vb),
            "grad": require_close("aligned small grad", ga, gb),
        })
        finite_values = reference_values

    canary_metrics = []
    for i, plan in enumerate(plans):
        fill_pattern(gb, pb, mb, vb, n, device, rank)
        opt_step(pb, gb, mb, vb, "compact", idx=support.idx,
                 values=finite_values, dt=support.dir_table)
        references = [t[plan.dense_lo:plan.dense_hi].clone()
                      for t in (pb, mb, vb)]
        fill_state_range(pb, mb, vb, plan.dense_lo, plan.dense_hi, rank)
        canary = torch.full_like(finite_values, float("nan"))
        for slice_index in plan.wait_slices:
            lo, hi = plan.lo, plan.hi
            if slice_index == plan.wait_slices[0] and i > 0:
                lo = plans[i - 1].lo
                hi = plans[i - 1].hi
            elif slice_index == i:
                lo, hi = plan.lo, plan.hi
            canary[lo:hi] = finite_values[lo:hi]
        opt_aligned(plan, support, canary, pb, gb, mb, vb)
        canary_metrics.append({
            "range": i,
            "param": require_close(f"aligned canary {i} param",
                                   pb[plan.dense_lo:plan.dense_hi], references[0]),
            "m": require_close(f"aligned canary {i} m",
                               mb[plan.dense_lo:plan.dense_hi], references[1]),
            "v": require_close(f"aligned canary {i} v",
                               vb[plan.dense_lo:plan.dense_hi], references[2]),
        })

    result = {
        "status": "PASS", "N": n, "slices": slices,
        "ranges": [[p.dense_lo, p.dense_hi, list(p.wait_slices)] for p in plans],
        "two_step": step_metrics, "not_ready_canary": canary_metrics,
        "completion_negative_control": pending_gate_negative_control(),
    }
    del ga, pa, ma, va, gb, pb, mb, vb, support, plans, finite_values
    backend.slices = previous_slices
    torch.cuda.empty_cache()
    return result


def validate_real_ratio(backend, support, plans, grad, param, m, v,
                        plain, rd, rank):
    validate_aligned_plans(plans, support)
    n = grad.numel()
    fill_pattern(grad, param, m, v, n, grad.device, rank)
    initial_restore = []
    for i, plan in enumerate(plans):
        references = [t[plan.dense_lo:plan.dense_hi].clone()
                      for t in (param, m, v)]
        fill_state_range(param, m, v, plan.dense_lo, plan.dense_hi, rank)
        restore_metrics = {"range": i}
        for name, tensor, reference in zip(
                ("param", "m", "v"), (param, m, v), references):
            restore_metrics[name] = compare_tensors(
                tensor[plan.dense_lo:plan.dense_hi], reference,
                rtol=0.0, atol=0.0)
            if restore_metrics[name]["mismatch"]:
                raise RuntimeError(
                    f"aligned initial restore {i} {name}: {restore_metrics[name]}")
        initial_restore.append(restore_metrics)
        del references
    values = backend.allreduce_sparse(grad, support, plain, 1.0, rd, 0)
    opt_step(param, grad, m, v, "compact", idx=support.idx,
             values=values, dt=support.dir_table)
    range_results = []
    for i, plan in enumerate(plans):
        references = [t[plan.dense_lo:plan.dense_hi].cpu()
                      for t in (param, m, v)]
        fill_state_range(param, m, v, plan.dense_lo, plan.dense_hi, rank)
        opt_aligned(plan, support, values, param, grad, m, v)
        metrics = {"range": i, "dense_range": [plan.dense_lo, plan.dense_hi],
                   "wait_slices": list(plan.wait_slices)}
        for name, tensor, reference in zip(
                ("param", "m", "v"), (param, m, v), references):
            metrics[name] = require_close_host(
                f"aligned real range {i} {name}",
                tensor[plan.dense_lo:plan.dense_hi], reference)
        range_results.append(metrics)
        del references
    grad_check = check_postpack_grad(grad, support, rank)
    torch.cuda.synchronize()
    return {"status": "PASS", "N": n, "k": support.idx.numel(),
            "slices": len(plans), "initial_restore_bitwise": initial_restore,
            "range_checks": range_results, "grad": grad_check}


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
    expected_world = int(os.environ.get("EXPECTED_WORLD", "32"))
    if expected_world not in (4, 8, 16, 32):
        raise ValueError(f"EXPECTED_WORLD must be 4, 8, 16 or 32: {expected_world}")
    if not args.numeric_only and not args.smoke and int(os.environ["WORLD_SIZE"]) != expected_world:
        raise ValueError(f"direct performance comparison requires world={expected_world}")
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
    naive_small = small_naive_instrumented_check(v0, plain, rd, rank)
    backend = TorchPipelineIndexV2AlignedOpt(
        SimpleNamespace(emission="compact", slices=2))
    backend.prepare(plain, device)
    if rank == 0:
        print("[aligned] reference V0/V2 prepared; instrumented naive gate PASS", flush=True)
    small = small_lifecycle_check(backend, plain, rd, rank)
    if rank == 0:
        print("[aligned] small two-step/canary/completion gates PASS", flush=True)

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
                              if key in ("arm", "r", "comm_ms", "opt_ms", "total_ms",
                                         "C_envelope_ms", "R_noncomm_ms")}),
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
        # select_real returns an independent uint8 mask.  The cached native
        # FP32 score is not part of support and is never used by validation or
        # timing, so release its model-sized allocation before real-geometry
        # reference clones and dp32 communicator and workspace pressure coexist.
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
            print(f"[aligned] real numeric r={ratio:.2f} PASS", flush=True)

        timing = {}
        staged = {}

        def comm_reference():
            return backend.allreduce_sparse(
                grad, support, plain, 1.0, rd, 0)

        def opt_compact_values(values):
            opt_step(param, grad, m, v, "compact", idx=support.idx,
                     values=values, dt=support.dir_table)

        def opt_serial_values(values):
            for plan in plans:
                opt_aligned(plan, support, values, param, grad, m, v)

        def run_arm(arm, comm_fn, opt_fn, total_fn, stage=None,
                    completion_events=None, ready_events=None, stage_events=None):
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
                completion_events=completion_events, ready_events=ready_events,
                stage_events=stage_events)
            if rank != 0:
                return
            row = {
                "model": args.model, "r": ratio, "arm": arm,
                "slices": 1 if arm.startswith("baseline") or arm == "dense" else slices,
                "emission": ("writeback" if arm.startswith("baseline") else
                             "-" if arm == "dense" else "compact"),
                "optimizer_mode": ("masked" if arm.startswith("baseline") else
                                   "plain" if arm == "dense" else
                                   "aligned_compact" if arm.startswith("candidate")
                                   else "compact"),
                "N": n, "k_realized": support.idx.numel(),
                "comm_ms": comm_phase["rank_max"],
                "opt_ms": opt_phase["rank_max"],
                "total_ms": total_phase["rank_max"],
                "comm": comm_phase, "opt": opt_phase, "total": total_phase,
                "additivity_ms": (total_phase["rank_max"]
                                  - comm_phase["rank_max"]
                                  - opt_phase["rank_max"]),
            }
            roles = {"baseline": "naive", "fused_compact": "fuse",
                     "reference_ours": "pack_ar", "candidate": "opt_ar"}
            row["contribution_role"] = roles.get(arm, "control")
            if arm != "dense":
                row["U"] = (support.idx.numel() / n * dense_pre_ms
                            / comm_phase["rank_max"])
            if arm.startswith("candidate"):
                row["overlap_credit_ms"] = -row["additivity_ms"]
                row["optimizer_ranges"] = [
                    [p.dense_lo, p.dense_hi, list(p.wait_slices)] for p in plans]
            if ready_events is not None:
                envelope = envelope_summary(total_phase)
                if abs(envelope["T_total_ms"] - total_phase["rank_max"]) > 1e-6:
                    raise RuntimeError("critical-rank total and trim set disagree")
                row.update(envelope)
                row["comm_complete_in_total_ms"] = envelope["C_envelope_ms"]
            if stage_events is not None:
                row["naive_stage_ms"] = naive_stage_summary(total_phase, row)
            emit(row)

        def opt_dense():
            opt_step(param, grad, m, v, "plain")

        run_arm("dense", dense_comm, opt_dense,
                lambda: (dense_comm(), opt_dense()))

        def comm_baseline():
            v0.emission = "writeback"
            v0.allreduce_sparse(grad, support, plain, 1.0, rd, 0)

        def opt_baseline():
            opt_step(param, grad, m, v, "masked", mask=support.mask_u8)

        def total_baseline():
            v0.emission = "writeback"
            naive_writeback_with_events(
                v0, grad, support, plain, rd, slices, timing)
            opt_baseline()

        def comm_fused():
            v0.emission = "compact"
            return v0.allreduce_sparse(grad, support, plain, 1.0, rd, 0)

        def stage_fused():
            staged["fused"] = comm_fused()

        def opt_fused():
            opt_compact_values(staged["fused"])

        def total_fused():
            values = comm_fused()
            record_ready_events(timing, slices)
            opt_compact_values(values)

        def stage_reference():
            staged["reference"] = comm_reference()

        def opt_reference():
            opt_compact_values(staged["reference"])

        def total_reference():
            values = comm_reference()
            record_ready_events(timing, slices)
            opt_compact_values(values)

        def stage_serial():
            staged["serial"] = comm_reference()

        def opt_serial():
            opt_serial_values(staged["serial"])

        def total_serial():
            values = comm_reference()
            record_ready_events(timing, slices)
            opt_serial_values(values)

        def stage_candidate():
            staged["candidate"] = comm_reference()

        def opt_candidate():
            opt_serial_values(staged["candidate"])

        def total_candidate():
            backend.allreduce_sparse_alignedopt(
                grad, support, plain, 1.0, rd, 0, plans,
                lambda plan, values: opt_aligned(
                    plan, support, values, param, grad, m, v),
                timing_events=True)

        ready_from_timing = lambda: timing["ar_done"]
        stage_from_timing = lambda: timing
        functions = {
            "baseline": (comm_baseline, opt_baseline, total_baseline,
                         comm_baseline, None, ready_from_timing, stage_from_timing),
            "baseline_aa": (comm_baseline, opt_baseline, total_baseline,
                            comm_baseline, None, ready_from_timing, stage_from_timing),
            "fused_compact": (comm_fused, opt_fused, total_fused,
                              stage_fused, None, ready_from_timing, None),
            "fused_aa": (comm_fused, opt_fused, total_fused,
                         stage_fused, None, ready_from_timing, None),
            "reference_ours": (comm_reference, opt_reference, total_reference,
                               stage_reference, None, ready_from_timing, None),
            "reference_aa": (comm_reference, opt_reference, total_reference,
                             stage_reference, None, ready_from_timing, None),
            "candidate_sliced_serial": (comm_reference, opt_serial, total_serial,
                                        stage_serial, None, ready_from_timing, None),
            "candidate": (comm_reference, opt_candidate, total_candidate,
                          stage_candidate, backend.completion_events,
                          lambda: backend.last_ar_done, None),
            "candidate_aa": (comm_reference, opt_candidate, total_candidate,
                             stage_candidate, backend.completion_events,
                             lambda: backend.last_ar_done, None),
        }
        order = list(ALIGNED_ARMS)
        if args.run_id % 2 == 0:
            order.reverse()
        for arm in order:
            run_arm(arm, *functions[arm])
        del support, plans, staged, timing
        # A new ratio constructs its full-score selection workspace before any
        # warmup can grow the next communication buffer.  Drop the preceding
        # ratio's cached payloads here so multi-ratio jobs do not accumulate
        # several GiB of buffers that cannot be reused at the next k.  Every
        # timed arm still performs its full warmup before measurement.
        backend._bufs.clear()
        v0._bufs.clear()
        torch.cuda.empty_cache()
        if rank == 0:
            print(f"[aligned] memory after r={ratio:.2f} "
                  f"allocated_gib={torch.cuda.memory_allocated() / (1 << 30):.6f} "
                  f"reserved_gib={torch.cuda.memory_reserved() / (1 << 30):.6f}",
                  flush=True)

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
            "candidate_variant": "1024-aligned dense ranges; global idx/values/dir-table; explicit contributing-AR waits",
            "model": args.model, "scale": f"dp{world}", "ratios": ratios, "run_id": args.run_id,
            "world": world, "warmup": args.warmup, "iters": args.iters,
            "numeric_only": args.numeric_only, "smoke": args.smoke,
            "numeric_gates": {"status": "PASS", "naive_instrumented": naive_small,
                              "small": small, "real_geometry": real_checks},
            "contribution_protocol": {
                "chain": ["baseline", "fused_compact", "reference_ours", "candidate"],
                "delta_formula": "D_fuse=T0-T1; D_pack_ar=T1-T2; D_opt_ar=T2-T3",
                "envelope_formula": "T=C_envelope+R_noncomm on one critical rank and one trim set",
                "aa_arms": ["baseline_aa", "fused_aa", "reference_aa", "candidate_aa"],
                "run_order": "reversed as a complete block on even run_id",
            },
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
        print(f"[aligned] wrote {target}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
