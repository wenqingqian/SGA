#!/usr/bin/env python3
# Copyright (c) 2026, SGA framework contributors.
"""Synthetic communication/AdamW microbenchmark using production SGA components.

Dual-process-group communication and AR-ready AdamW consumption are separate
comparisons. The latter uses block-aligned dense ranges with global compact
indices, values and the directory table. Numeric gates precede all timing;
three independent loops measure staged optimization, communication and total.

The aligned-range arm holds the clip coefficient at exactly 1.0. It is a
microbenchmark, not a training-path measurement: when clipping depends on
all communicated gradients, committing must wait for the global coefficient.
No training throughput or convergence claim follows. Timings are meaningful
only on a quiet node; CPU timings are correctness-only diagnostics.
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Optional

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sga import backend_timer
from sga.backends.aligned_ranges import (build_aligned_ranges,
                                         validate_aligned_ranges)
from sga.backends.torch_pipelined_index import TorchPipelinedIndexBackend
from sga.config import get_args, set_args
from sga.config.validation import sga_defaults
from sga.plugins.optimizer.adamw import (adamw_grad_correct,
                                         adamw_grad_correct_compact)
from sga.support import BucketSupport

SCHEMA = "sga-comm-optimizer-microbench-v1"
SCOPE = (
    "communication + optimizer microbenchmark on one synthetic flat fp32 "
    "bucket: seeded random selection, per-rank synthetic payloads and AdamW "
    "state, production torch_pipelined_index backend and AdamW kernels. "
    "Not a training-path measurement: the aligned-range arm holds the clip "
    "coefficient at exactly 1.0. When clipping depends on all communicated "
    "gradients, committing waits for the global coefficient. Dual-group "
    "communication and AR-ready optimizer consumption are measured separately; "
    "there is no training throughput or convergence claim.")

LR, BETA1, BETA2, EPS, WEIGHT_DECAY, STEP = 1e-5, 0.9, 0.95, 1e-8, 1e-2, 500
AVG = dist.ReduceOp.AVG
CLIP_COEFF = 1.0
BUCKET_KEY = 0  # the single flat bucket's persistent gather-buffer key

TRIM_FRACTION = 0.125
STATE_CHUNK = 4 << 20
BLOCKER_SIDE = 4096
BLOCKER_STEPS = 48
EDGE_NUMEL = 8192
EDGE_SEED = 4242
ODD_K = 2051

RANGES = "ranges"
JOINED = "joined"

# ------------------------------------------------------------------ arms


@dataclass(frozen=True)
class BackendSpec:
    """Production backend configuration shared by compatible arms."""

    name: str
    args: dict
    slices: int
    transport: str


_ELEMENT = {"sga_backend_layout": "er", "sga_backend_join": "eager"}
BACKENDS = (
    BackendSpec(
        "writeback",
        dict(_ELEMENT, sga_backend_emission="writeback",
             sga_backend_index_slices=1, sga_backend_schedule="serial",
             sga_backend_high_priority_group=False),
        1, "world_group"),
    BackendSpec(
        "serial",
        dict(_ELEMENT, sga_backend_emission="compact",
             sga_backend_index_slices=2, sga_backend_schedule="serial",
             sga_backend_high_priority_group=True),
        2, "twin_high_priority_group"),
    BackendSpec(
        "concurrent",
        dict(_ELEMENT, sga_backend_emission="compact",
             sga_backend_index_slices=2, sga_backend_schedule="concurrent",
             sga_backend_high_priority_group=True),
        2, "twin_pair_high_priority"),
)
WRITEBACK, SERIAL, CONCURRENT = (spec.name for spec in BACKENDS)


@dataclass(frozen=True)
class ArmSpec:
    """Timed configuration with optional same-run repeat attribution."""

    name: str
    backend: Optional[str]  # None: the dense allreduce on the world group
    optimizer: str
    repeat_of: Optional[str]


DENSE = "dense"
REFERENCE = "concurrent_s2_compact"
CANDIDATE = "concurrent_s2_ranges"
AA_SUFFIX = "_aa"
ARMS = (
    ArmSpec(DENSE, None, "dense", None),
    ArmSpec("serial_s1_writeback", WRITEBACK, "masked_clear", None),
    ArmSpec("serial_s2_compact", SERIAL, "compact", None),
    ArmSpec(REFERENCE, CONCURRENT, "compact", None),
    ArmSpec(CANDIDATE, CONCURRENT, "compact_ranges", None),
    ArmSpec(REFERENCE + AA_SUFFIX, CONCURRENT, "compact", REFERENCE),
    ArmSpec(CANDIDATE + AA_SUFFIX, CONCURRENT, "compact_ranges", CANDIDATE),
)
ARM_NAMES = tuple(arm.name for arm in ARMS)

# ------------------------------------------------------------------ CLI

FULL_DEFAULTS = {"numel": 40_000_000, "ratios": "0.1,0.2", "iters": 120,
                 "warmup": 25}
SMOKE_DEFAULTS = {"numel": 1_000_000, "ratios": "0.2", "iters": 10,
                  "warmup": 3}


@dataclass(frozen=True)
class Config:
    """A validated benchmark configuration."""

    numel: int
    ratios: tuple
    iters: int
    warmup: int
    arms: tuple
    seed: int
    out: str
    smoke: bool

    @classmethod
    def from_namespace(cls, ns) -> "Config":
        """Validate options and resolve smoke-specific defaults."""
        smoke = bool(getattr(ns, "smoke", False))
        defaults = SMOKE_DEFAULTS if smoke else FULL_DEFAULTS
        numel = getattr(ns, "numel", None)
        numel = defaults["numel"] if numel is None else numel
        if (isinstance(numel, bool) or not isinstance(numel, int)
                or not 0 < numel < 2 ** 31 - 1024):
            raise ValueError("--numel must be an int in [1, 2**31 - 1024): "
                             f"{numel!r}")
        ratios = getattr(ns, "ratios", None)
        ratios = _parse_ratios(
            defaults["ratios"] if ratios is None else ratios)
        iters = getattr(ns, "iters", None)
        iters = defaults["iters"] if iters is None else iters
        if isinstance(iters, bool) or not isinstance(iters, int) or iters < 3:
            raise ValueError(f"--iters must be >= 3 (the trimmed mean needs "
                             f"a sample between the dropped ends): {iters}")
        warmup = getattr(ns, "warmup", None)
        warmup = defaults["warmup"] if warmup is None else warmup
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ValueError(f"--warmup must be >= 0: {warmup}")
        out = getattr(ns, "out", None)
        if not isinstance(out, str) or not out.strip():
            raise ValueError("--out is required")
        seed = getattr(ns, "seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 63:
            raise ValueError("--seed must be an integer in [0, 2**63)")
        return cls(numel, ratios, iters, warmup, _parse_arms(getattr(ns, "arms", None)),
                   seed, out, smoke)


def _parse_ratios(text) -> tuple:
    """Comma-separated selection ratios, each in (0, 1], without repeats."""
    ratios = []
    for token in str(text).split(","):
        try:
            ratio = float(token)
        except ValueError:
            raise ValueError(f"--ratios: not a number: {token!r}") from None
        if not 0 < ratio <= 1:
            raise ValueError(f"--ratios: every ratio must be in (0, 1]: {token!r}")
        if ratio in ratios:
            raise ValueError(f"--ratios: repeated ratio {token!r}")
        ratios.append(ratio)
    return tuple(ratios)


def _parse_arms(text) -> tuple:
    """The requested arms in their declared order (all of them when unset)."""
    if text is None:
        return ARM_NAMES
    names = [name.strip() for name in str(text).split(",") if name.strip()]
    unknown = [name for name in names if name not in ARM_NAMES]
    if unknown:
        raise ValueError(f"--arms: unknown arm(s) {unknown}; choose from "
                         f"{list(ARM_NAMES)}")
    if not names:
        raise ValueError("--arms: at least one arm is required")
    if len(set(names)) != len(names):
        raise ValueError(f"--arms: repeated arm(s) in {names}")
    return tuple(name for name in ARM_NAMES if name in names)


def parse_args(argv=None) -> Config:
    """Parse the CLI (``argv`` defaults to ``sys.argv[1:]``) into a Config."""
    parser = argparse.ArgumentParser(
        prog="comm_optimizer_microbench.py",
        description="Communication + optimizer microbenchmark over the "
                    "production SGA components. Launch under torchrun; "
                    "timings are meaningful only on a quiet node.")
    parser.add_argument("--numel", type=int, default=None,
                        help="flat fp32 bucket size (default: full %d, "
                             "smoke %d)" % (FULL_DEFAULTS["numel"],
                                            SMOKE_DEFAULTS["numel"]))
    parser.add_argument("--ratios", default=None,
                        help="comma-separated selection ratios (default: "
                             "full %s, smoke %s)" % (FULL_DEFAULTS["ratios"],
                                                     SMOKE_DEFAULTS["ratios"]))
    parser.add_argument("--iters", type=int, default=None,
                        help="timed iterations per loop (default: full %d, "
                             "smoke %d)" % (FULL_DEFAULTS["iters"],
                                            SMOKE_DEFAULTS["iters"]))
    parser.add_argument("--warmup", type=int, default=None,
                        help="untimed iterations per loop (default: full %d, "
                             "smoke %d)" % (FULL_DEFAULTS["warmup"],
                                            SMOKE_DEFAULTS["warmup"]))
    parser.add_argument("--out", default=None,
                        help="result JSON (required; rank 0 writes it)")
    parser.add_argument("--arms", default=None,
                        help="comma-separated subset of %s" % (list(ARM_NAMES),))
    parser.add_argument("--seed", type=int, default=0,
                        help="seed of the selection and the payloads")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny fast configuration; the result is marked "
                             "as not a measurement")
    return Config.from_namespace(parser.parse_args(argv))


# ----------------------------------------------------------- aggregation


def trimmed_mean(samples) -> float:
    """Trim one eighth from either end; the 120-sample window is [15:105]."""
    samples = [float(s) for s in samples]
    if any(not math.isfinite(sample) or sample < 0 for sample in samples):
        raise ValueError("timing samples must be finite and nonnegative")
    cut = max(1, int(round(TRIM_FRACTION * len(samples))))
    core = sorted(samples)[cut:len(samples) - cut]
    if not core:
        raise ValueError(f"trimmed mean needs at least 3 samples, got {len(samples)}")
    return sum(core) / len(core)


def summarize_phase(samples_by_rank) -> dict:
    """Per-iteration milliseconds of one phase, rank by rank: the samples,
    each rank's trimmed mean and their maximum."""
    samples_by_rank = [[float(s) for s in samples] for samples in samples_by_rank]
    if not samples_by_rank or len({len(samples) for samples in samples_by_rank}) != 1:
        raise ValueError("every rank must supply the same nonempty sample count")
    trimmed = [trimmed_mean(samples) for samples in samples_by_rank]
    return {"ms_iter_by_rank": samples_by_rank,
            "trimmed_ms_by_rank": trimmed,
            "rank_max_ms": max(trimmed)}


def build_row(arm, geometry, phases, dense_ms, peak_by_rank, tags) -> dict:
    """One (ratio, arm) result from its three phase summaries.

    ``additivity_ms`` is total minus comm minus opt; ``U`` is the realized
    ratio times the dense anchor over the sync time (None for the dense
    arm and for a zero sync time)."""
    comm_ms = phases["comm"]["rank_max_ms"]
    opt_ms = phases["opt"]["rank_max_ms"]
    total_ms = phases["total"]["rank_max_ms"]
    ratio = geometry["realized_ratio"]
    peaks = None if peak_by_rank is None else list(peak_by_rank)
    row = {
        "ratio": geometry["ratio"],
        "numel": geometry["numel"],
        "k": geometry["k"],
        "realized_ratio": ratio,
        "arm": arm.name,
        "repeat_of": arm.repeat_of,
        "optimizer": arm.optimizer,
        "comm_ms": comm_ms,
        "opt_ms": opt_ms,
        "total_ms": total_ms,
        "additivity_ms": total_ms - comm_ms - opt_ms,
        "U": (ratio * dense_ms / comm_ms
              if arm.name != DENSE and comm_ms > 0 else None),
        "peak_alloc_gib_by_rank": peaks,
        "peak_alloc_gib_rank_max": None if peaks is None else max(peaks),
        "per_rank": dict(phases),
    }
    row.update(tags)
    return row


def aa_deltas(rows) -> list:
    """Same-run noise: for every ``_aa`` row whose base row is present, the
    relative difference to the base in percent per phase."""
    base = {(r["ratio"], r["arm"]): r for r in rows if r["repeat_of"] is None}
    deltas = []
    for row in rows:
        if row["repeat_of"] is None or (row["ratio"], row["repeat_of"]) not in base:
            continue
        first = base[(row["ratio"], row["repeat_of"])]
        deltas.append({
            "ratio": row["ratio"],
            "arm": row["repeat_of"],
            "delta_pct": {
                phase: (abs(row[phase] - first[phase]) / first[phase] * 100
                        if first[phase] else None)
                for phase in ("comm_ms", "opt_ms", "total_ms")},
        })
    return deltas


def measurement_status(config, device) -> str:
    """How the result must be read."""
    if device.type != "cuda":
        return "HOST_CLOCK_WITHOUT_DEVICE_NOT_A_RESULT"
    return "SMOKE_NOT_A_RESULT" if config.smoke else "MEASURED_CUDA_EVENTS"


def build_report(config, world_size, status, backend_facts, gates, anchors,
                 rows, peak_by_rank) -> dict:
    """The versioned result document."""
    return {
        "schema": SCHEMA,
        "status": "PASS",
        "scope": SCOPE,
        "measurement_status": status,
        "world_size": world_size,
        "numel": config.numel,
        "ratios": list(config.ratios),
        "iters": config.iters,
        "warmup": config.warmup,
        "trim_fraction": TRIM_FRACTION,
        "seed": config.seed,
        "smoke": config.smoke,
        "arms": list(config.arms),
        "reduce_op": "AVG",
        "clip_coeff": CLIP_COEFF,
        "optimizer": {"template": "adamw", "lr": LR, "beta1": BETA1,
                      "beta2": BETA2, "eps": EPS,
                      "weight_decay": WEIGHT_DECAY, "step": STEP},
        "backends": backend_facts,
        "numeric_gates": gates,
        "dense_anchor": anchors,
        "rows": rows,
        "aa_deltas": aa_deltas(rows),
        "peak_alloc_gib_by_rank": peak_by_rank,
        "memory_scope": "allocator peaks per arm; all prepared backends and requested supports stay resident; excludes non-allocator communicator memory",
        "comparisons": {
            "dual_group_communication": ["serial_s2_compact", REFERENCE],
            "ar_ready_optimizer": [REFERENCE, CANDIDATE],
        },
    }


# ---------------------------------------------------- synthetic geometry


def random_support(numel, ratio, seed, device) -> BucketSupport:
    """A seeded selection of about ``ratio`` of ``[0, numel)``: every rank
    derives the same mask."""
    generator = torch.Generator().manual_seed(seed)
    mask = (torch.rand(numel, generator=generator) < ratio).to(torch.uint8)
    return BucketSupport(mask.to(device))


def exact_support(numel, coords, device) -> BucketSupport:
    """The selection of exactly the coordinates ``coords``."""
    mask = torch.zeros(numel, dtype=torch.uint8)
    mask[torch.tensor(list(coords), dtype=torch.long)] = 1
    return BucketSupport(mask.to(device))


@dataclass
class Bucket:
    """The flat bucket's parameter, gradient buffer and AdamW state."""

    param: torch.Tensor
    grad: torch.Tensor
    m: torch.Tensor
    v: torch.Tensor

    @classmethod
    def create(cls, numel, device) -> "Bucket":
        return cls(*(torch.empty(numel, dtype=torch.float32, device=device)
                     for _ in range(4)))

    def view(self, lo, hi) -> "Bucket":
        """The dense sub-range ``[lo, hi)`` of the bucket."""
        return Bucket(self.param[lo:hi], self.grad[lo:hi],
                      self.m[lo:hi], self.v[lo:hi])


def fill_state(bucket, base=0) -> None:
    """Deterministic synthetic AdamW state over the bucket's coordinates.

    ``base`` is the global coordinate of the bucket's first element. The
    pattern is produced in STATE_CHUNK-aligned chunks of global
    coordinates, so refilling one aligned dense range reproduces the
    whole-bucket values bitwise.
    """
    n = bucket.param.numel()
    device = bucket.param.device
    first = base // STATE_CHUNK * STATE_CHUNK
    for start in range(first, base + n, STATE_CHUNK):
        stop = min(start + STATE_CHUNK, base + n)
        coords = torch.arange(start, stop, dtype=torch.float32, device=device)
        global_lo = max(start, base)
        source = coords[global_lo - start:stop - start]
        lo, hi = global_lo - base, stop - base
        bucket.param[lo:hi] = (source % 97.0) * 1e-3
        bucket.m[lo:hi] = (source % 13.0) * 1e-2
        bucket.v[lo:hi] = (source % 7.0) * 1e-3 + 1e-2


def fresh_bucket(numel, device, base=0) -> Bucket:
    """A bucket carrying the synthetic state."""
    bucket = Bucket.create(numel, device)
    fill_state(bucket, base)
    return bucket


def pattern_grad(grad, rank) -> None:
    """Deterministic per-rank gradient payload in the state's chunk grid."""
    n = grad.numel()
    for lo in range(0, n, STATE_CHUNK):
        hi = min(lo + STATE_CHUNK, n)
        coords = torch.arange(lo, hi, dtype=torch.float32, device=grad.device)
        grad[lo:hi] = coords % 1009.0 + float(rank)


def random_grad(grad, seed, rank) -> None:
    """Seeded normal payload, a different seed per rank."""
    generator = torch.Generator(device=grad.device).manual_seed(seed + rank)
    grad.normal_(generator=generator)


# ------------------------------------------------- optimizer kernel calls


def step_dense(bucket) -> None:
    """The dense AdamW step: every coordinate commits its gradient."""
    adamw_grad_correct(bucket.param, bucket.grad, bucket.m, bucket.v,
                       LR, BETA1, BETA2, EPS, WEIGHT_DECAY, STEP)


def step_masked(bucket, mask) -> None:
    """Apply masked AdamW with fused selective clearing."""
    adamw_grad_correct(bucket.param, bucket.grad, bucket.m, bucket.v,
                       LR, BETA1, BETA2, EPS, WEIGHT_DECAY, STEP,
                       mask=mask, clear=True)


def step_compact(bucket, idx, values, table, rec_start=0) -> None:
    """The compact AdamW step of one dense record at ``rec_start``, read
    through the bucket-level (idx, values)."""
    adamw_grad_correct_compact(bucket.param, bucket.grad, bucket.m, bucket.v,
                               idx, values, rec_start,
                               LR, BETA1, BETA2, EPS, WEIGHT_DECAY, STEP,
                               coeff=CLIP_COEFF, dir_table=table)


def step_range(bucket, idx, values, table, aligned) -> None:
    """The compact AdamW step over one aligned dense range."""
    step_compact(bucket.view(aligned.dense_lo, aligned.dense_hi), idx, values,
                 table, aligned.dense_lo)


def directory_table(support):
    """The support's merge-join directory table on the compact kernel's
    CUDA path; the torch fallback cannot build one and ignores it."""
    return support.dir_table if support.idx.is_cuda else None


# ----------------------------------------------- aligned-range consumption


@dataclass(frozen=True)
class ConsumerPlan:
    """How the candidate consumes a compact launch: ``ranges`` are consumed
    slice-wise when ``reason`` is None, otherwise the launch takes the
    joined path and ``reason`` names the unavailable aligned ranges."""

    bounds: tuple
    ranges: tuple
    reason: Optional[str]

    @property
    def consumer(self) -> str:
        return RANGES if self.reason is None else JOINED


# The production refusals of the aligned ranges, by message text, and the
# fallback each one selects.
JOINED_REASONS = (("at least one selected", "empty_slice"),
                  ("empty or unaligned", "empty_range"))
EMPTY_SELECTION = "empty_selection"


def joined_reason(message) -> Optional[str]:
    """The fallback an aligned-ranges refusal ``message`` selects; None for
    any other text — an unknown refusal is not a fallback."""
    for text, reason in JOINED_REASONS:
        if text in message:
            return reason
    return None


def plan_from_handle(handle) -> ConsumerPlan:
    """The candidate's plan for a launched compact sync. Reading the
    handle's ranges synchronizes the device for the cut coordinates."""
    if not handle.bounds:
        return ConsumerPlan((), (), EMPTY_SELECTION)
    try:
        return ConsumerPlan(handle.bounds, handle.ranges, None)
    except ValueError as error:
        reason = joined_reason(str(error))
        if reason is None:
            raise
        return ConsumerPlan(handle.bounds, (), reason)


def support_plan(support) -> ConsumerPlan:
    """Resolve equal-count ranges before launching any asynchronous work."""
    k = support.idx.numel()
    bounds = () if k == 0 else ((0, k // 2), (k // 2, k))
    if not bounds:
        return ConsumerPlan((), (), EMPTY_SELECTION)
    try:
        ranges = build_aligned_ranges(support, bounds)
    except ValueError as error:
        reason = joined_reason(str(error))
        if reason is None:
            raise
        return ConsumerPlan(bounds, (), reason)
    return ConsumerPlan(bounds, ranges, None)


def consume(handle, plan, bucket, idx, table, stream=None, timed=False):
    """The candidate's optimizer step on a launched compact sync.

    Without a ``stream`` the step runs on the calling stream: slice-wise
    over the plan's ranges, or the joined whole-bucket step when the plan
    has none. With a consumer ``stream`` the calling stream is ordered
    behind the consumer and the handle is joined. The return value is
    ``(ready, complete)``: one timing event per unit, marking when its
    inputs were ready to the consumer (``timed`` only), and the events
    that must be complete once the calling stream is. None without a
    stream.
    """
    complete = [event for event in handle.ar_done if event is not None]
    if handle.side_done is not None:
        complete.append(handle.side_done)
    if stream is None:
        if plan.reason is None:
            for aligned in plan.ranges:
                step_range(bucket, idx, handle.values, table, aligned)
            handle.join()
        else:
            handle.join()
            step_compact(bucket, idx, handle.values, table)
        return None
    ready = []

    def mark():
        if timed:
            event = torch.cuda.Event(enable_timing=True)
            event.record(stream)
            ready.append(event)

    current = torch.cuda.current_stream()
    if not complete:
        stream.wait_stream(current)
    with torch.cuda.stream(stream):
        if plan.reason is None:
            for aligned in plan.ranges:
                for p in aligned.wait_slices:
                    stream.wait_event(handle.ar_done[p])
                mark()
                step_range(bucket, idx, handle.values, table, aligned)
        else:
            for event in complete:
                stream.wait_event(event)
            mark()
            step_compact(bucket, idx, handle.values, table)
        done = torch.cuda.Event()
        done.record(stream)
    current.wait_event(done)
    handle.join()
    complete.append(done)
    return ready, complete


# ---------------------------------------------------------------- timing


def synchronize(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def require_complete(events) -> None:
    """Raise while an event the timed window must cover is still pending."""
    pending = [i for i, event in enumerate(events) if not event.query()]
    if pending:
        raise RuntimeError(f"pending work crossed the total stop event: {pending}")


def time_phase(fn, warmup, iters, device):
    """This rank's per-iteration milliseconds of ``fn``: ``iters`` timed
    iterations after ``warmup`` untimed ones.

    A CUDA device is timed with events recorded around each call; the host
    clock serves otherwise. ``fn`` may return ``(ready, complete)`` events:
    the completion events must have fired once the iteration's stop event
    has, and the largest elapsed time to a ready event is kept per
    iteration. Returns ``(samples, ready_max_samples)``.
    """
    for _ in range(warmup):
        fn()
    synchronize(device)
    dist.barrier()
    samples, ready_max = [], []
    for _ in range(iters):
        if device.type != "cuda":
            begin = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - begin) * 1e3)
            continue
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        info = fn()
        stop.record()
        stop.synchronize()
        if info is not None:
            ready, complete = info
            require_complete(complete)
            ready_max.append(max(start.elapsed_time(event) for event in ready))
        # Draining the device afterwards is cleanup, outside the timed window.
        synchronize(device)
        samples.append(start.elapsed_time(stop))
    return samples, ready_max


def gather_objects(obj) -> list:
    """``obj`` from every rank, in rank order."""
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, obj)
    return gathered


class GateError(RuntimeError):
    """A numeric gate or a negative control failed."""


def require_unanimous(failures, what) -> None:
    """Raise on every rank when any rank lists a failure."""
    votes = gather_objects(list(failures))
    if any(votes):
        detail = {str(rank): failed for rank, failed in enumerate(votes) if failed}
        raise GateError(f"{what} failed: {json.dumps(detail)}")


@dataclass
class RunContext:
    """What the phases of one run share."""

    config: Config
    group: object
    device: torch.device
    rank: int
    world: int
    backends: dict
    work: Bucket  # the bucket the timed loops run on
    consumer: Optional[torch.cuda.Stream]
    peak_alloc_gib: Optional[float] = None


# ----------------------------------------------------------------- gates


def reference_run(ctx, support, payload):
    """The reference from ``payload``: the joined sync, then the
    whole-bucket compact step. Returns the bucket, its dense buffer and a
    private copy of the values (the sync returns a view of a buffer the
    next launch overwrites)."""
    bucket = fresh_bucket(support.count, ctx.device)
    bucket.grad.copy_(payload)
    grad = bucket.grad
    values = ctx.backends[CONCURRENT].allreduce_sparse(
        grad, support, ctx.group, 1.0, AVG, BUCKET_KEY).clone()
    step_compact(bucket, support.idx, values, directory_table(support))
    synchronize(ctx.device)
    return bucket, grad, values


def bitwise_equal(actual, expected) -> bool:
    """Compare fp32 storage bits, including the sign of zero."""
    return (actual.shape == expected.shape
            and actual.dtype == expected.dtype == torch.float32
            and torch.equal(actual.view(torch.int32), expected.view(torch.int32)))


def candidate_checks(support, payload, reference, candidate) -> dict:
    """Bitwise candidate-vs-reference checks: the values, the committed
    state and the dense buffer's zero pattern (selected coordinates zero,
    every other one as delivered)."""
    ref_bucket, ref_grad, ref_values = reference
    cand_bucket, cand_grad, cand_values = candidate
    active = support.mask_u8 > 0
    return {
        "values": bitwise_equal(cand_values, ref_values),
        "param": bitwise_equal(cand_bucket.param, ref_bucket.param),
        "m": bitwise_equal(cand_bucket.m, ref_bucket.m),
        "v": bitwise_equal(cand_bucket.v, ref_bucket.v),
        "grad_buffer": bitwise_equal(cand_grad, ref_grad),
        "grad_selected_zero": bitwise_equal(
            cand_grad[active], torch.zeros_like(cand_grad[active])),
        "grad_residual_kept": bitwise_equal(cand_grad[~active], payload[~active]),
    }


def values_are_cross_rank_mean(ctx, support, payload, values) -> bool:
    """Check the reduced checksum against the average input checksum."""
    active = support.mask_u8 > 0
    if not bool(active.any()):
        return True
    local_sum = payload[active].double().sum().reshape(1)
    dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=ctx.group)
    expected = local_sum.item() / ctx.world
    got = values.double().sum().item()
    return abs(got - expected) <= 1e-4 * max(1.0, abs(expected))


def dependency_canary(support, plan, reference) -> list:
    """Commit every aligned range from values that are NaN outside the
    range's contributing slices: a range whose kernel reads another
    slice's values commits NaN and drifts from the reference. Returns the
    failing range indices (nothing to check on the joined path)."""
    if plan.reason is not None:
        return []
    idx, table = support.idx, directory_table(support)
    ref_bucket, _, ref_values = reference
    bucket = Bucket.create(support.count, idx.device)
    failed = []
    for i, aligned in enumerate(plan.ranges):
        canary = torch.full_like(ref_values, float("nan"))
        for p in aligned.wait_slices:
            lo, hi = plan.bounds[p]
            canary[lo:hi] = ref_values[lo:hi]
        fill_state(bucket.view(aligned.dense_lo, aligned.dense_hi),
                   aligned.dense_lo)
        step_range(bucket, idx, canary, table, aligned)
        got = bucket.view(aligned.dense_lo, aligned.dense_hi)
        want = ref_bucket.view(aligned.dense_lo, aligned.dense_hi)
        if not (bitwise_equal(got.param, want.param)
                and bitwise_equal(got.m, want.m)
                and bitwise_equal(got.v, want.v)):
            failed.append(i)
    return failed


def gate_support(ctx, support, name) -> tuple:
    """The numeric gates of one support, run before any timing.

    The candidate — an unjoined launch consumed by its plan — must match
    the reference bitwise, and each of its ranges must read only its
    contributing slices. Raises on every rank when any rank fails.
    Returns the plan and the gate record.
    """
    payload = torch.empty(support.count, dtype=torch.float32,
                          device=ctx.device)
    pattern_grad(payload, ctx.rank)
    plan = support_plan(support)
    table = directory_table(support)
    reference = reference_run(ctx, support, payload)
    bucket = fresh_bucket(support.count, ctx.device)
    bucket.grad.copy_(payload)
    grad = bucket.grad
    handle = ctx.backends[CONCURRENT].launch_compact(
        grad, support, ctx.group, 1.0, AVG, BUCKET_KEY)
    if handle.bounds != plan.bounds:
        raise GateError("launch bounds differ from the prepared consumer plan")
    consume(handle, plan, bucket, support.idx, table, stream=ctx.consumer)
    synchronize(ctx.device)
    if plan.reason is None:
        validate_aligned_ranges(handle.ranges, support, handle.bounds)
        if handle.ranges != plan.ranges:
            raise GateError("launch ranges differ from the prepared consumer plan")
    elif plan_from_handle(handle).reason != plan.reason:
        raise GateError("launch fallback differs from the prepared consumer plan")
    checks = candidate_checks(support, payload, reference,
                              (bucket, grad, handle.values))
    if ctx.world > 1:
        checks["values_are_cross_rank_mean"] = values_are_cross_rank_mean(
            ctx, support, payload, reference[2])
    failed_ranges = dependency_canary(support, plan, reference)
    require_unanimous([check for check, ok in checks.items() if not ok],
                      f"candidate gate {name}")
    require_unanimous(failed_ranges, f"range canary {name}")
    record = {"checks": checks, "canary_ranges": len(plan.ranges),
              "consumer": plan.consumer, "fallback_reason": plan.reason,
              "ranges": [[r.lo, r.hi, r.dense_lo, r.dense_hi, list(r.wait_slices)]
                         for r in plan.ranges],
              "status": "PASS"}
    return plan, record


def block_calling_stream(device) -> None:
    """Hold the calling stream with a chain of large matmuls: work
    enqueued after it cannot start until the chain ends."""
    eye = torch.eye(BLOCKER_SIDE, device=device)
    for _ in range(BLOCKER_STEPS):
        torch.matmul(eye, eye)


def not_ready_control(ctx, support, plan) -> dict:
    """Show that the candidate's event waits are load-bearing.

    A blocker on the calling stream holds the launch's packs back. A
    consumer that skips the waits therefore reads the values buffer before
    the sync wrote it — it still holds the NaN sentinel — while the
    waited consumer commits the reference bitwise from the same kind of
    launch. Needs device streams; the outcome is unanimous across ranks.
    """
    if ctx.device.type != "cuda":
        return {"status": "SKIPPED_NO_DEVICE_STREAMS"}
    backend = ctx.backends[CONCURRENT]
    idx, table = support.idx, directory_table(support)
    payload = torch.empty(support.count, dtype=torch.float32,
                          device=ctx.device)
    pattern_grad(payload, ctx.rank)
    reference = reference_run(ctx, support, payload)

    def launch(grad):
        return backend.launch_compact(grad, support, ctx.group, 1.0, AVG,
                                      BUCKET_KEY)

    handle = launch(payload.clone())
    handle.join()
    synchronize(ctx.device)
    values = handle.values  # the bucket's persistent values view

    grad = payload.clone()
    snapshot = torch.empty_like(values)
    peek = torch.cuda.Stream(device=ctx.device)
    values.fill_(float("nan"))
    synchronize(ctx.device)
    block_calling_stream(ctx.device)
    handle = launch(grad)
    with torch.cuda.stream(peek):
        snapshot.copy_(handle.values)
    peek.synchronize()
    pending = any(not event.query() for event in handle.ar_done
                  if event is not None)
    synchronize(ctx.device)
    not_ready = bool(torch.isnan(snapshot).all())
    handle.join()

    stale = fresh_bucket(support.count, ctx.device)
    stale.grad.copy_(payload)
    for aligned in plan.ranges:
        step_range(stale, idx, snapshot, table, aligned)
    stale_rejected = not all(
        torch.equal(actual, expected)
        for actual, expected in zip((stale.param, stale.m, stale.v),
                                    (reference[0].param, reference[0].m,
                                     reference[0].v)))

    bucket = fresh_bucket(support.count, ctx.device)
    bucket.grad.copy_(payload)
    grad = bucket.grad
    values.fill_(float("nan"))
    synchronize(ctx.device)
    block_calling_stream(ctx.device)
    handle = launch(grad)
    consume(handle, plan, bucket, idx, table, stream=ctx.consumer)
    synchronize(ctx.device)
    checks = candidate_checks(support, payload, reference,
                              (bucket, grad, handle.values))
    result = {"status": "PASS", "consumer": plan.consumer,
              "producer_pending_at_unwaited_read": pending,
              "unwaited_read_not_ready": not_ready,
              "unwaited_commit_rejected": stale_rejected,
              "waited_commit_bitwise": all(checks.values())}
    require_unanimous(
        [] if pending and not_ready and stale_rejected and all(checks.values())
        else [result], "not-ready control")
    return result


@dataclass(frozen=True)
class EdgeLeg:
    """One tiny-bucket gate case: the exact selected coordinates and the
    consumer the candidate must take on them."""

    name: str
    coords: tuple
    consumer: str
    reason: Optional[str]


def edge_legs() -> tuple:
    """k = 0, k = 1 (an empty slice), two coordinates inside one block (an
    empty aligned range), a small and an odd selected count."""
    generator = torch.Generator().manual_seed(EDGE_SEED)
    odd = torch.randperm(EDGE_NUMEL, generator=generator)[:ODD_K]
    return (
        EdgeLeg("empty_selection", (), JOINED, EMPTY_SELECTION),
        EdgeLeg("single_coordinate", (4321,), JOINED, "empty_slice"),
        EdgeLeg("two_in_one_block", (10, 900), JOINED, "empty_range"),
        EdgeLeg("small", (10, 1500, 3500, 5000, 8000), RANGES, None),
        EdgeLeg("odd", tuple(odd.sort().values.tolist()), RANGES, None),
    )


# ------------------------------------------------------------------ arms

BACKEND_SPECS = {spec.name: spec for spec in BACKENDS}


def backend_facts(name, backend) -> dict:
    """What the report says about one built backend."""
    spec = BACKEND_SPECS[name]
    return {"name": name, "args": dict(spec.args), "slices": spec.slices,
            "emission": backend.emission,
            "schedule_requested": backend.schedule_request,
            "schedule_resolved": backend.resolved_schedule,
            "join_request": backend.join_request,
            "transport": (spec.transport if backend.resolved_schedule == "concurrent"
                          or name != CONCURRENT else "non_nccl_serial_fallback")}


@dataclass(frozen=True)
class Loops:
    """The callables of one arm: the sync alone, the optimizer on the
    staged values, the direct total, and the staging step."""

    comm: Callable
    opt: Callable
    total: Callable
    stage: Callable


def arm_loops(ctx, arm, support, plan) -> Loops:
    """Build ``arm``'s loops on the work bucket.

    The comm loop of every compact arm is the joined sync: the candidate
    differs from the reference in how the total consumes the launch, not
    in the sync itself.
    """
    work = ctx.work
    backend = None if arm.backend is None else ctx.backends[arm.backend]
    idx, table = support.idx, directory_table(support)
    staged = {}

    if arm.optimizer == "dense":
        def comm():
            dist.all_reduce(work.grad, op=AVG, group=ctx.group)

        def total():
            comm()
            step_dense(work)
        return Loops(comm, lambda: step_dense(work), total, comm)

    def sync():
        return backend.allreduce_sparse(work.grad, support, ctx.group, 1.0,
                                        AVG, BUCKET_KEY)

    def comm():
        sync()

    if arm.optimizer == "masked_clear":

        def opt():
            step_masked(work, support.mask_u8)

        def total():
            sync()
            opt()
        return Loops(comm, opt, total, sync)

    if arm.optimizer == "compact":

        def opt():
            step_compact(work, idx, staged["values"], table)

        def total():
            step_compact(work, idx, sync(), table)

        def stage():
            staged["values"] = sync()
        return Loops(comm, opt, total, stage)

    # compact_ranges: the candidate
    def launch():
        handle = backend.launch_compact(work.grad, support, ctx.group, 1.0,
                                        AVG, BUCKET_KEY)
        if handle.bounds != plan.bounds:
            raise RuntimeError(f"launch bounds {handle.bounds} differ from "
                               f"the plan's {plan.bounds}")
        return handle

    def stage():
        handle = launch()
        handle.join()
        staged["values"] = handle.values

    def opt():
        if plan.reason is None:
            for aligned in plan.ranges:
                step_range(work, idx, staged["values"], table, aligned)
        else:
            step_compact(work, idx, staged["values"], table)

    def total():
        return consume(launch(), plan, work, idx, table,
                       stream=ctx.consumer, timed=True)

    return Loops(comm, opt, total, stage)


def time_arm(ctx, loops) -> dict:
    """This rank's samples of one arm: the optimizer on the staged values,
    the sync alone, then the direct total — each loop from a fresh
    payload."""
    device = ctx.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    random_grad(ctx.work.grad, ctx.config.seed, ctx.rank)
    loops.stage()
    opt, _ = time_phase(loops.opt, ctx.config.warmup, ctx.config.iters, device)
    random_grad(ctx.work.grad, ctx.config.seed, ctx.rank)
    comm, _ = time_phase(loops.comm, ctx.config.warmup, ctx.config.iters, device)
    random_grad(ctx.work.grad, ctx.config.seed, ctx.rank)
    total, ready = time_phase(loops.total, ctx.config.warmup,
                              ctx.config.iters, device)
    samples = {"opt": opt, "comm": comm, "total": total, "ready": ready}
    if device.type == "cuda":
        gib = torch.cuda.max_memory_allocated() / 2 ** 30
        samples["peak_alloc_gib"] = gib
        ctx.peak_alloc_gib = max(ctx.peak_alloc_gib or 0.0, gib)
    return samples


def run_arm(ctx, arm, support, plan, geometry, dense_ms):
    """Time ``arm`` on every rank; rank 0 assembles and logs its row."""
    loops = arm_loops(ctx, arm, support, plan)
    gathered = gather_objects(time_arm(ctx, loops))
    if ctx.rank != 0:
        return None
    phases = {name: summarize_phase([part[name] for part in gathered])
              for name in ("comm", "opt", "total")}
    on_device = ctx.device.type == "cuda"
    peaks = [part["peak_alloc_gib"] for part in gathered] if on_device else None
    candidate = arm.optimizer == "compact_ranges"
    tags = {
        "backend": (None if arm.backend is None
                    else backend_facts(arm.backend, ctx.backends[arm.backend])),
        "consumer": plan.consumer if candidate else None,
        "fallback_reason": plan.reason if candidate else None,
    }
    row = build_row(arm, geometry, phases, dense_ms, peaks, tags)
    if candidate and on_device:
        # When the launch's inputs became ready inside the total window.
        row["consumer_ready_in_total_ms"] = summarize_phase(
            [part["ready"] for part in gathered])["rank_max_ms"]
    log_row(row)
    return row


def dense_anchor_ms(ctx) -> float:
    """The dense allreduce of the work bucket: rank maximum of the trimmed
    per-rank means."""
    def comm():
        dist.all_reduce(ctx.work.grad, op=AVG, group=ctx.group)

    random_grad(ctx.work.grad, ctx.config.seed, ctx.rank)
    samples, _ = time_phase(comm, ctx.config.warmup, ctx.config.iters,
                            ctx.device)
    return summarize_phase(gather_objects(samples))["rank_max_ms"]


# ------------------------------------------------------------------- run


def log(ctx, message) -> None:
    if ctx.rank == 0:
        print(f"[bench] {message}", flush=True)


def log_row(row) -> None:
    util = "n/a" if row["U"] is None else f"{row['U']:.3f}"
    print(f"[bench] ratio={row['ratio']} {row['arm']:>24}"
          f" comm={row['comm_ms']:9.3f} opt={row['opt_ms']:9.3f}"
          f" total={row['total_ms']:9.3f}"
          f" add={row['additivity_ms']:9.3f} U={util}", flush=True)


def write_report(report, path) -> None:
    """Write the report to ``path``, creating its directory."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(report, handle, indent=1, allow_nan=False)
        handle.write("\n")


def installed_args():
    """The sga args namespace installed right now; None when none is."""
    try:
        return get_args()
    except RuntimeError:
        return None


def build_backend(spec) -> TorchPipelinedIndexBackend:
    """A production backend constructed from the declared SGA defaults
    plus the spec's args."""
    set_args(SimpleNamespace(**{**sga_defaults(), **spec.args}))
    return TorchPipelinedIndexBackend()


def build_backends(names, group, device) -> dict:
    """One production backend per named configuration, each prepared on
    ``group``. ``prepare`` creates the high-priority twin groups in the
    declared BACKENDS order, so every rank enters the same collectives in
    the same order."""
    specs = [spec for spec in BACKENDS if spec.name in names]
    backends = {spec.name: build_backend(spec) for spec in specs}
    for spec in specs:
        backends[spec.name].prepare(group, device)
    return backends


def _run(ctx) -> Optional[dict]:
    config, rank = ctx.config, ctx.rank
    status = measurement_status(config, ctx.device)
    log(ctx, f"world={ctx.world} device={ctx.device.type} "
             f"numel={config.numel} iters={config.iters} "
             f"warmup={config.warmup} status={status}")

    gates = {"status": "PASS", "edge_legs": [], "ratios": [],
             "not_ready_control": None}
    plans = {}
    for leg in edge_legs():
        support = exact_support(EDGE_NUMEL, leg.coords, ctx.device)
        plan, record = gate_support(ctx, support, f"edge leg {leg.name}")
        took = (plan.consumer, plan.reason)
        require_unanimous(
            [] if took == (leg.consumer, leg.reason) else [f"took {took}"],
            f"edge leg {leg.name} consumer")
        gates["edge_legs"].append({"leg": leg.name, "numel": EDGE_NUMEL,
                                   "k": len(leg.coords),
                                   "consumer": plan.consumer,
                                   "fallback_reason": plan.reason, **record})
        plans[leg.name] = (support, plan)
    gates["not_ready_control"] = not_ready_control(ctx, *plans["odd"])
    log(ctx, "numeric gates: edge legs and not-ready control PASS")

    supports = []
    for ratio in config.ratios:
        support = random_support(config.numel, ratio, config.seed, ctx.device)
        plan, record = gate_support(ctx, support, f"ratio {ratio}")
        supports.append((ratio, support, plan))
        gates["ratios"].append({"ratio": ratio, "status": "PASS", **record})
    anchors = {"pre_ms": dense_anchor_ms(ctx)}
    rows = []
    for ratio, support, plan in supports:
        k = support.idx.numel()
        geometry = {"ratio": ratio, "numel": config.numel, "k": k,
                    "realized_ratio": k / config.numel}
        log(ctx, f"ratio={ratio} k={k} consumer={plan.consumer} gates PASS")
        for arm in ARMS:
            if arm.name in config.arms:
                rows.append(run_arm(ctx, arm, support, plan, geometry,
                                    anchors["pre_ms"]))
        del support, plan
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()
    anchors["post_ms"] = dense_anchor_ms(ctx)
    anchors["drift_pct"] = ((anchors["post_ms"] - anchors["pre_ms"])
                            / anchors["pre_ms"] * 100)

    on_device = ctx.device.type == "cuda"
    peaks = gather_objects(ctx.peak_alloc_gib) if on_device else None
    report = None
    if rank == 0:
        report = build_report(
            config, ctx.world, status,
            [backend_facts(name, backend) for name, backend in ctx.backends.items()],
            gates, anchors, rows, peaks)
        write_report(report, config.out)
        log(ctx, "report written")
    dist.barrier()
    return report


def run(config, group, device) -> Optional[dict]:
    """The benchmark on an initialized process group: every rank runs the
    gates and the timed loops; rank 0 writes the report and returns it
    (None on the other ranks)."""
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    if group is not dist.group.WORLD:
        raise ValueError("the benchmark requires the complete world process group")
    if backend_timer.active():
        raise ValueError("disable the backend timer before running the benchmark")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    needed = {CONCURRENT} | {arm.backend for arm in ARMS
                             if arm.name in config.arms and arm.backend is not None}
    saved = installed_args()
    try:
        backends = build_backends(needed, group, device)
        if device.type == "cuda" and backends[CONCURRENT].resolved_schedule != "concurrent":
            raise RuntimeError("the concurrent schedule did not resolve on "
                               "the device; the candidate cannot be measured")
        ctx = RunContext(
            config=config, group=group, device=device, rank=rank, world=world,
            backends=backends, work=Bucket.create(config.numel, device),
            consumer=(torch.cuda.Stream(device=device)
                      if device.type == "cuda" else None))
        fill_state(ctx.work)
        return _run(ctx)
    finally:
        set_args(saved)


def main(argv=None) -> None:
    """torchrun entry point."""
    config = parse_args(argv)
    missing = [name for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
               if name not in os.environ]
    if missing:
        raise ValueError(f"launch under torchrun; unset: {', '.join(missing)}")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    try:
        run(config, dist.group.WORLD, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
