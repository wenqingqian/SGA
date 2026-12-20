#!/usr/bin/env python3
"""Measure multi-bucket AR schedules. Geometry alone is never timing evidence.

The raw observables are CUDA-event wall times.  In particular, this probe does
not claim to identify a pure NCCL fixed-cost intercept named f_bucket/f_wave.
"""
import argparse
import hashlib
import json
import os
import socket
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist


SEQUENCE_ARMS = (
    "v2_bucket",
    "v2_bucket_aa",
    "v2_bucket_deferred_twin2",
    "global_w1_plain",
    "global_w1_twin",
    "global_w2_twin1",
    "global_w2_plain_twin",
    "global_w2_twin2",
    "global_w2_twin2_aa",
    "coalesced_wave",
)
SIZE_ARMS = ("full1_plain", "dual2_twin2")
MODEL_SEEDS = {"llama": 1103, "qwen": 2207, "gpt": 3301}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_view_for_spec(spec, full):
    """Sequence arms cover full, isolated arms cover only their target view."""
    if spec["kind"] == "sequence":
        return full
    if spec["kind"] == "isolated":
        return spec["view"]
    raise ValueError(f"unknown numerical-check kind: {spec['kind']}")


def trim_core(samples):
    ordered = sorted(samples)
    core = ordered[5:35] if len(ordered) >= 40 else ordered[1:-1]
    if not core:
        raise ValueError("at least three timing iterations are required")
    return statistics.fmean(core)


def ratio_key(ratio):
    return f"r{round(ratio * 100):03d}"


def load_json(path):
    with path.open() as handle:
        return json.load(handle)


def validate_runtime_echo(args, geometry, geometry_sha):
    """Bind formal timing to a measured engine echo, never to geometry alone."""
    if args.runtime_echo is None:
        if args.allow_reconstructed_smoke and (args.smoke or args.numeric_only):
            geometry_status = geometry.get("measurement_status", {}).get("geometry")
            if (geometry.get("status") != "PASS"
                    or geometry_status != "RECONSTRUCTED_NOT_RUNTIME_MEASURED"):
                raise ValueError(
                    "development smoke requires a PASS reconstructed geometry; "
                    "measured layouts need their echo and invalid catalog-order "
                    "counterexamples are never accepted"
                )
            return None, "RECONSTRUCTED_NOT_RUNTIME_MEASURED"
        raise ValueError(
            "formal timing requires --runtime-echo; reconstructed geometry is "
            "only valid with --allow-reconstructed-smoke plus --smoke or "
            "--numeric-only"
        )
    if args.allow_reconstructed_smoke:
        raise ValueError("runtime echo and reconstructed-smoke are mutually exclusive")
    echo_path = Path(args.runtime_echo)
    echo = load_json(echo_path)
    if echo.get("schema") != "tpi-runtime-multibucket-echo-v1":
        raise ValueError("unexpected runtime echo schema")
    if echo.get("status") != "PASS":
        raise ValueError("runtime echo has not passed")
    if echo.get("measurement_status") != "MEASURED_RUNTIME_ENGINE":
        raise ValueError("runtime echo is not marked as a real engine measurement")
    if echo.get("geometry_sha256") != geometry_sha:
        raise ValueError("runtime echo is bound to a different geometry SHA")
    model = echo.get("models", {}).get(args.model)
    if model is None:
        raise ValueError(f"runtime echo has no model={args.model}")
    expected = geometry["models"][args.model]
    if model.get("bucket_numel") != expected["bucket_numel"]:
        raise ValueError("runtime/reconstructed bucket numels differ")
    spans_by_bucket = model.get("record_spans_by_bucket")
    if spans_by_bucket is None or len(spans_by_bucket) != len(expected["bucket_numel"]):
        raise ValueError("runtime echo lacks complete per-bucket record spans")
    for bucket_id, (numel, spans) in enumerate(
            zip(expected["bucket_numel"], spans_by_bucket)):
        cursor = 0
        for span in spans:
            if len(span) != 2:
                raise ValueError(f"invalid record span at bucket {bucket_id}")
            start, end = span
            if start != cursor or end <= start or end > numel:
                raise ValueError(f"non-partitioning record span at bucket {bucket_id}")
            cursor = end
        if cursor != numel:
            raise ValueError(f"record spans do not cover bucket {bucket_id}")
    echo_ratios = {
        float(row["ratio_nominal"]): row["per_bucket_k"]
        for row in model.get("ratios", [])
    }
    for row in expected["ratios"]:
        ratio = float(row["ratio_nominal"])
        if ratio in echo_ratios and echo_ratios[ratio] != row["per_bucket_k"]:
            raise ValueError(f"runtime/reconstructed per-bucket k differ at {ratio}")
    for ratio in args.ratios:
        if ratio not in echo_ratios:
            raise ValueError(f"runtime echo lacks requested ratio {ratio}")
    return echo, "MEASURED_RUNTIME_ENGINE"


class Probe:
    def __init__(self, args, geometry, geometry_status):
        self.args = args
        self.geometry = geometry
        self.geometry_status = geometry_status
        self.rank = int(os.environ["RANK"])
        self.world = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        self.device = torch.device("cuda", torch.cuda.current_device())
        dist.init_process_group("nccl")
        self.plain = dist.group.WORLD
        self.streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        self.main = torch.cuda.current_stream()
        self.rows = []
        self.numeric_rows = []
        self.started = datetime.now(timezone.utc).isoformat()
        self._make_groups()

    def _make_groups(self):
        from torch.distributed import ProcessGroupNCCL

        self.twins = []
        for _ in range(2):
            opts = ProcessGroupNCCL.Options()
            opts.is_high_priority_stream = True
            group = dist.new_group(
                ranks=list(range(self.world)), backend="nccl",
                pg_options=opts, device_id=self.device)
            warm = torch.zeros(8 << 20, dtype=torch.float32, device=self.device)
            small = torch.zeros(1, dtype=torch.float32, device=self.device)
            dist.all_reduce(warm, group=group)
            dist.all_reduce(small, group=group)
            dist.all_reduce(warm, group=self.plain)
            dist.all_reduce(small, group=self.plain)
            torch.cuda.synchronize()
            del warm, small
            self.twins.append(group)

    def _launch_pair(self, left, right, pg0, pg1, join=True, ready=False):
        """Two ordinary ARs. Work.wait() establishes stream dependencies."""
        if not ready:
            self.streams[0].wait_stream(self.main)
            self.streams[1].wait_stream(self.main)
        with torch.cuda.stream(self.streams[0]):
            dist.all_reduce(left, op=dist.ReduceOp.AVG, group=pg0,
                            async_op=True).wait()
        with torch.cuda.stream(self.streams[1]):
            dist.all_reduce(right, op=dist.ReduceOp.AVG, group=pg1,
                            async_op=True).wait()
        if join:
            e0 = torch.cuda.Event()
            e1 = torch.cuda.Event()
            e0.record(self.streams[0])
            e1.record(self.streams[1])
            self.main.wait_event(e0)
            self.main.wait_event(e1)

    def _dual2(self, view):
        midpoint = view.numel() // 2
        self._launch_pair(view[:midpoint], view[midpoint:],
                          self.twins[0], self.twins[1])

    def _v2_bucket(self, views):
        for view in views:
            self._dual2(view)

    def _v2_bucket_deferred(self, views):
        self.streams[0].wait_stream(self.main)
        self.streams[1].wait_stream(self.main)
        for index, view in enumerate(views):
            midpoint = view.numel() // 2
            self._launch_pair(view[:midpoint], view[midpoint:],
                              self.twins[0], self.twins[1],
                              join=False, ready=True)
        e0 = torch.cuda.Event()
        e1 = torch.cuda.Event()
        e0.record(self.streams[0])
        e1.record(self.streams[1])
        self.main.wait_event(e0)
        self.main.wait_event(e1)

    def _one(self, view, group):
        dist.all_reduce(view, op=dist.ReduceOp.AVG, group=group,
                        async_op=True).wait()

    def _sequence(self, arm, buckets, waves, full):
        if arm in ("v2_bucket", "v2_bucket_aa"):
            self._v2_bucket(buckets)
        elif arm == "v2_bucket_deferred_twin2":
            self._v2_bucket_deferred(buckets)
        elif arm == "global_w1_plain":
            self._one(full, self.plain)
        elif arm == "global_w1_twin":
            self._one(full, self.twins[0])
        elif arm == "global_w2_twin1":
            self._one(waves[0], self.twins[0])
            self._one(waves[1], self.twins[0])
        elif arm == "global_w2_plain_twin":
            self._launch_pair(waves[0], waves[1], self.plain, self.twins[0])
        elif arm in ("global_w2_twin2", "global_w2_twin2_aa"):
            self._launch_pair(waves[0], waves[1], self.twins[0], self.twins[1])
        elif arm == "coalesced_wave":
            dist.all_reduce_coalesced(
                buckets, op=dist.ReduceOp.AVG, group=self.twins[0],
                async_op=True).wait()
        else:
            raise ValueError(arm)

    @staticmethod
    def _representative_buckets(buckets):
        ordered = sorted(range(len(buckets)), key=lambda i: (buckets[i].numel(), i))
        return {
            "bucket_min": buckets[ordered[0]],
            "bucket_median_lower": buckets[ordered[(len(ordered) - 1) // 2]],
            "bucket_max": buckets[ordered[-1]],
        }

    def _call(self, spec, buckets, waves, full):
        kind = spec["kind"]
        if kind == "sequence":
            self._sequence(spec["arm"], buckets, waves, full)
        elif spec["arm"] == "full1_plain":
            self._one(spec["view"], self.plain)
        elif spec["arm"] == "dual2_twin2":
            self._dual2(spec["view"])
        else:
            raise ValueError(spec)

    def _specs(self, buckets, waves):
        specs = [{"kind": "sequence", "arm": arm, "size_label": "schedule"}
                 for arm in SEQUENCE_ARMS]
        representatives = self._representative_buckets(buckets)
        representatives.update({"wave0": waves[0], "wave1": waves[1]})
        for label, view in representatives.items():
            for arm in SIZE_ARMS:
                specs.append({"kind": "isolated", "arm": arm,
                              "size_label": label, "view": view})
        return specs

    def _reset_normal(self, buf):
        generator = torch.Generator(device=self.device)
        generator.manual_seed(
            MODEL_SEEDS[self.args.model] + self.rank * 1000003
            + round(self.current_ratio * 1000))
        buf.normal_(mean=0.0, std=1.0, generator=generator)

    def _numeric_check(self, buf):
        expected = (self.world + 1) / 2.0
        mismatches = torch.zeros(1, dtype=torch.int64, device=self.device)
        chunk = 16 << 20
        for lo in range(0, buf.numel(), chunk):
            mismatches += torch.count_nonzero(buf[lo:lo + chunk] != expected)
        dist.all_reduce(mismatches, op=dist.ReduceOp.SUM)
        return int(mismatches.item())

    def _time(self, fn):
        for _ in range(self.args.warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(self.args.iters):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record(self.main)
            fn()
            stop.record(self.main)
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(stop))
        return samples

    def _timing_row(self, spec, samples, position, order):
        local = torch.tensor(samples, dtype=torch.float64, device=self.device)
        gathered = [torch.zeros_like(local) for _ in range(self.world)]
        dist.all_gather(gathered, local)
        by_rank = [[float(x) for x in tensor.cpu().tolist()] for tensor in gathered]
        trims = [trim_core(values) for values in by_rank]
        rank_max = max(trims)
        return {
            "model": self.args.model,
            "ratio_nominal": self.current_ratio,
            "pair_id": ratio_key(self.current_ratio),
            "run_id": self.args.run_id,
            "world": self.world,
            "kind": spec["kind"],
            "arm_id": spec["arm"],
            "size_label": spec["size_label"],
            "k_realized": self.current_k,
            "pair_position": position,
            "pair_order": ">".join(order),
            "measurement_status": "MEASURED_CUDA_EVENTS",
            "trim_rule": "sorted[5:35]" if len(samples) >= 40 else "sorted[1:-1]",
            "ms_iter_by_rank": {str(i): values for i, values in enumerate(by_rank)},
            "trim30_by_rank": trims,
            "rank_argmax": trims.index(rank_max),
            "rank_max": rank_max,
        }

    def run_cell(self, ratio):
        model = self.geometry["models"][self.args.model]
        row = next(row for row in model["ratios"]
                   if float(row["ratio_nominal"]) == ratio)
        counts = row["per_bucket_k"]
        wave_indices = row["balanced_w2_bucket_indices"]
        wave_k = row["balanced_w2_k"]
        if sum(counts) != row["k_realized"] or sum(wave_k) != row["k_realized"]:
            raise ValueError("geometry partition counts are inconsistent")
        self.current_ratio = ratio
        self.current_k = row["k_realized"]
        buf = torch.empty(self.current_k, dtype=torch.float32, device=self.device)
        buckets = []
        cursor = 0
        for count in counts:
            buckets.append(buf[cursor:cursor + count])
            cursor += count
        waves = []
        cursor = 0
        for count in wave_k:
            waves.append(buf[cursor:cursor + count])
            cursor += count
        specs = self._specs(buckets, waves)

        # Exact-shape numerical calls also warm every timed message shape.
        for spec in specs:
            buf.fill_(float(self.rank + 1))
            self._call(spec, buckets, waves, buf)
            torch.cuda.synchronize()
            mismatch = self._numeric_check(numeric_view_for_spec(spec, buf))
            numeric = {
                "model": self.args.model, "ratio_nominal": ratio,
                "arm_id": spec["arm"], "kind": spec["kind"],
                "size_label": spec["size_label"],
                "global_mismatch_count": mismatch,
            }
            self.numeric_rows.append(numeric)
            if mismatch:
                raise RuntimeError(f"numerical mismatch: {numeric}")

        if not self.args.numeric_only:
            order = [self._spec_name(spec) for spec in specs]
            shift = (self.cell_index + self.args.run_id) % len(specs)
            specs = specs[shift:] + specs[:shift]
            order = [self._spec_name(spec) for spec in specs]
            for position, spec in enumerate(specs):
                self._reset_normal(buf)
                fn = lambda: self._call(spec, buckets, waves, buf)
                samples = self._time(fn)
                if self.rank == 0:
                    self.rows.append(self._timing_row(
                        spec, samples, position, order))
        del buckets, waves, buf
        torch.cuda.empty_cache()

    @staticmethod
    def _spec_name(spec):
        return f"{spec['kind']}:{spec['size_label']}:{spec['arm']}"

    def run(self):
        torch.cuda.reset_peak_memory_stats(self.device)
        self.cell_index = 0
        for ratio in self.args.ratios:
            self.run_cell(ratio)
            self.cell_index += 1
        torch.cuda.synchronize()
        peak = torch.tensor(torch.cuda.max_memory_allocated(self.device),
                            dtype=torch.int64, device=self.device)
        peaks = [torch.zeros_like(peak) for _ in range(self.world)]
        dist.all_gather(peaks, peak)
        self.max_memory_by_rank = [int(x.item()) for x in peaks]


def parse_ratios(text):
    ratios = tuple(float(x) for x in text.split(",") if x)
    if not ratios or any(x <= 0 or x > 1 for x in ratios):
        raise argparse.ArgumentTypeError("ratios must be in (0,1]")
    return ratios


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--runtime-echo")
    parser.add_argument("--allow-reconstructed-smoke", action="store_true")
    parser.add_argument("--model", choices=("llama", "qwen", "gpt"), required=True)
    parser.add_argument("--ratios", type=parse_ratios, default=(0.2, 0.5))
    parser.add_argument("--run-id", type=int, default=1)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--numeric-only", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.run_id < 1 or args.iters < 3 or args.warmup < 0:
        parser.error("run-id >= 1, iters >= 3 and warmup >= 0 are required")
    if not args.numeric_only and not args.smoke and (args.iters != 40 or args.warmup != 10):
        parser.error("formal timing is frozen at warmup=10 and iters=40")
    if args.smoke and args.ratios != (0.2,):
        parser.error("smoke is restricted to ratio 0.2")

    geometry_path = Path(args.geometry)
    geometry_sha = sha256(geometry_path)
    geometry = load_json(geometry_path)
    echo, geometry_status = validate_runtime_echo(args, geometry, geometry_sha)
    if geometry.get("measurement_status", {}).get("f_bucket") != "NOT_MEASURED":
        raise ValueError("geometry input unexpectedly claims an f_bucket measurement")

    out = Path(args.out)
    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        for marker in ("DONE", "FAIL", "rc"):
            if (out / marker).exists():
                (out / marker).unlink()
    probe = Probe(args, geometry, geometry_status)
    try:
        hosts = [None] * probe.world
        dist.all_gather_object(hosts, socket.gethostname())
        probe.run()
        if probe.rank == 0:
            expected_per_cell = len(SEQUENCE_ARMS) + 5 * len(SIZE_ARMS)
            expected_numeric = expected_per_cell * len(args.ratios)
            if len(probe.numeric_rows) != expected_numeric:
                raise RuntimeError("numeric row-count mismatch")
            expected_rows = 0 if args.numeric_only else expected_numeric
            if len(probe.rows) != expected_rows:
                raise RuntimeError("timing row-count mismatch")
            doc = {
                "schema": "tpi-multibucket-ar-probe-v1",
                "status": "PASS",
                "status_semantics": "completion and numerical identity only; no adoption verdict",
                "geometry": str(geometry_path),
                "geometry_sha256": geometry_sha,
                "geometry_status": geometry_status,
                "runtime_echo": str(args.runtime_echo) if args.runtime_echo else None,
                "runtime_echo_sha256": sha256(Path(args.runtime_echo)) if args.runtime_echo else None,
                "runtime_echo_validated": echo is not None,
                "measurement_status": {
                    "ar_wall_time": ("NOT_MEASURED_NUMERIC_ONLY" if args.numeric_only
                                      else "MEASURED_CUDA_EVENTS"),
                    "f_bucket": "NOT_IDENTIFIED_MODEL_TERM",
                    "f_wave": "NOT_IDENTIFIED_MODEL_TERM",
                    "optimizer_or_training": "NOT_MEASURED",
                },
                "model": args.model,
                "ratios": list(args.ratios),
                "run_id": args.run_id,
                "world": probe.world,
                "hosts": hosts,
                "warmup": args.warmup,
                "iters": args.iters,
                "smoke": args.smoke,
                "numeric_only": args.numeric_only,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "nccl": ".".join(map(str, torch.cuda.nccl.version())),
                "ts_start": probe.started,
                "ts_end": datetime.now(timezone.utc).isoformat(),
                "max_memory_allocated_by_rank": probe.max_memory_by_rank,
                "numeric_rows": probe.numeric_rows,
                "rows": probe.rows,
            }
            tmp = out / "harness_result.json.tmp"
            with tmp.open("w") as handle:
                json.dump(doc, handle, indent=1)
            os.replace(tmp, out / "harness_result.json")
            (out / "DONE").write_text(f"{len(probe.rows)} timing rows\n")
            (out / "rc").write_text("0\n")
        dist.barrier()
    except Exception as exc:
        traceback.print_exc()
        if probe.rank == 0:
            (out / "FAIL").write_text(repr(exc))
            (out / "rc").write_text("1\n")
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "RANK" not in os.environ:
        os.execvp("torchrun", [
            "torchrun", f"--nproc_per_node={os.environ.get('NPROC', '8')}",
            "--standalone", os.path.abspath(__file__)] + sys.argv[1:])
    main()
