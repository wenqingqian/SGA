#!/usr/bin/env python3
# Copyright (c) 2026, SGA framework contributors.
"""Real-data harness for the slice and breakdown scenes.

Per-model native catalogs and states (digests pinned), native |m| scores
with production HistogramSelect(balanced, x=1) element masks, identical on
every rank. Timing uses warmup + iters CUDA-event pairs, trimmed means and
rank maximum with average reduction on one flat fp32 bucket. The scenes
cover dense anchors, slice sweeps, breakdown, and the twin-PG choreography.
"""

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
import traceback
from types import SimpleNamespace

import torch

from tpi_paths import ASSET_ROOT, SGA_ROOT, require_dir  # noqa: E402

from sga.backends.torch_pipelined_index import TorchPipelinedIndexBackend
from sga.config import set_args
from sga.config.validation import sga_defaults
from sga.kernels import pack_selected, scatter_selected
from sga.plugins.selection._histogram import HistogramSelect
from sga.support import BucketSupport

MODEL_ASSETS = {
    "llama": {
        "label": "Llama3-1B",
        "step": 4000, "numel": 1_236_600_832, "spans": 99,
        "catalog_sha256": "3a20a54ca3ed18d06d08eafc17deebf5a6be937208d45f2e8683eb5a6a644520",
        "state_sha256": "1e47c739e3d57cb42177faaf372fef3b7de3dfe3b519f9cba112145ec841d868",
    },
    "qwen": {
        "label": "Qwen3-0.6B",
        "step": 4001, "numel": 596_049_920, "spans": 226,
        "catalog_sha256": "dca3ed06ab84bc684db40be5421e8a1283f79f2474000bce2b83f28781ff337c",
        "state_sha256": "a6e2e38cc961d83a9718fa3d012e5832ef4255ad63c13039f78130a4c409ef2659d",
    },
    "gpt": {
        "label": "GPT-3-1.3B",
        "step": 4001, "numel": 1_314_246_080, "spans": 292,
        "catalog_sha256": "a3e3983631e5ca85415393751dc28413c361a3d84f7c9430e71fad527aa4e0e3",
        "state_sha256": "eb703ee141ab7619e2ecc14dfad9fc72965bb70aff2ed1b08b5de138dddfd806",
    },
}


def model_trace_dir(model):
    """Directory holding catalog.pt and step_<step>_state.pt for one model."""
    trace = ASSET_ROOT / model
    if not trace.is_dir():
        raise RuntimeError(
            f"TPI_ASSET_ROOT has no trace directory for {model}: {trace}")
    return trace
BLOCK = 32
S7_RATIOS = (0.20, 0.30, 0.40)
S7_SLICES = (1, 2, 4, 8)
FIELDS = ["scene", "arm", "layout", "block_size", "emission", "buckets",
          "slices", "dist", "ratio_nominal", "k_realized", "k_blocks",
          "bytes_wire", "ms_iter", "ms_trim30", "ms_med", "ms_std",
          "rank_max", "op", "factor"]
SCENE_ROWS = {"S7slices": ["S7slices"], "S8breakdown": ["S8breakdown"],
              "S7smoke": ["S7smoke"], "S8topo": ["S8topo"]}


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def init_dist():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    device = torch.device("cuda", torch.cuda.current_device())
    torch.distributed.init_process_group("nccl")
    return rank, device, torch.distributed.group.WORLD


class Maskery:
    """Score materialization and production element selection."""

    def __init__(self, device, model="llama"):
        self.device = device
        self.model = model
        self.asset = MODEL_ASSETS[model]
        self.trace = str(model_trace_dir(model))
        self.state_path = os.path.join(
            self.trace, f"step_{self.asset['step']:06d}_state.pt")
        for path in (os.path.join(self.trace, "catalog.pt"), self.state_path):
            if not os.path.isfile(path):
                raise RuntimeError(f"missing model asset: {path}")
        self._scores = {}

        cat = torch.load(os.path.join(self.trace, "catalog.pt"),
                         map_location="cpu", weights_only=False)
        self.catalog = cat["catalog"]
        self.names = list(self.catalog.keys())
        self.offsets, self.spans, off = {}, [], 0
        for n in self.names:
            numel = 1
            for s in self.catalog[n]["shape"]:
                numel *= s
            self.offsets[n] = off
            self.spans.append((off, off + numel))
            off += numel
        self.N = off
        if self.N != self.asset["numel"]:
            raise ValueError(
                f"{model} catalog numel {self.N} != {self.asset['numel']}")
        if len(self.spans) != self.asset["spans"]:
            raise ValueError(
                f"{model} span count {len(self.spans)} != "
                f"{self.asset['spans']}")
        _log(f"catalog {model}: {len(self.names)} params N={self.N} "
             f"state_step={self.asset['step']}")

    @staticmethod
    def _state(path):
        st = torch.load(path, map_location="cpu", weights_only=False,
                        mmap=True)
        return st["payload"], st["meta"]

    def native_abs_m(self):
        if "abs_m" not in self._scores:
            self._scores.clear()
            torch.cuda.empty_cache()
            payload, _ = self._state(self.state_path)
            out = torch.empty(self.N, dtype=torch.float32)
            for n in self.names:
                m = payload["m"][n].reshape(-1)
                out[self.offsets[n]:self.offsets[n] + m.numel()] = \
                    m.abs().to(torch.float32)
            self._scores["abs_m"] = out.to(self.device)
            del payload
            _log(f"native abs_m ready for {self.model}")
        return self._scores["abs_m"]

    def _views(self, flat):
        return [flat[o:o + (e - o)] for (o, e) in self.spans]

    def _flatten(self, masks):
        out = torch.empty(self.N, dtype=torch.uint8, device=self.device)
        for (o, e), m in zip(self.spans, masks):
            out[o:e] = m
        return out

    def select_real(self, r):
        """Production element selection (balanced histogram, x=1) on the
        model-native |m| score."""
        k = max(1, round(self.N * r))
        sel = HistogramSelect(mode="balanced", block_size=1,
                              block_reduce="mean", global_allreduce=False)
        score = self.native_abs_m()
        _, masks = sel.select(self._views(score), k, None)
        return self._flatten(masks)

    def support(self, r):
        return BucketSupport(mask_u8=self.select_real(r))


# ------------------------------------------------------------ timing core
def time_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.distributed.barrier()  # align ranks before timing
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(stop))
    return samples


def _stats(iters):
    s = sorted(iters)
    core = s[5:35] if len(s) >= 40 else s[1:-1]
    return (statistics.fmean(core), statistics.median(core),
            statistics.stdev(core))


def _idx_stats(idx):
    fp = torch.zeros(3, dtype=torch.int64, device=idx.device)
    nonadj = torch.zeros(1, dtype=torch.int64, device=idx.device)
    prev = None
    chunk = 1 << 20
    for lo in range(0, idx.numel(), chunk):
        x = idx[lo:lo + chunk]
        x64 = x.to(torch.int64)
        fp[0] += x.numel()
        fp[1] += x64.sum()
        fp[2] += (x64 * x64).sum()
        if x.numel() > 1:
            nonadj += torch.count_nonzero(x[1:] != x[:-1] + 1)
        if prev is not None:
            nonadj += (x[0] != prev + 1).to(torch.int64)
        prev = x[-1]
    if idx.numel() == 0:
        runs, adjacent = 0, 0
    else:
        runs = 1 + int(nonadj.item())
        adjacent = idx.numel() - 1 - int(nonadj.item())
    return fp, runs, adjacent


def _mask_fingerprint(mask):
    fp = torch.zeros(3, dtype=torch.int64, device=mask.device)
    chunk = 1 << 22
    for lo in range(0, mask.numel(), chunk):
        hi = min(lo + chunk, mask.numel())
        x = mask[lo:hi].to(torch.int64)
        pos = torch.arange(lo, hi, dtype=torch.int64, device=mask.device)
        fp[0] += x.sum()
        fp[1] += (x * pos).sum()
        fp[2] += (x * pos * pos).sum()
    return fp


def _support_metadata(sup, slices):
    idx = sup.idx
    assert idx.numel() == sup.num_selected()
    mask_fp = _mask_fingerprint(sup.mask_u8)
    idx_fp, runs, adjacent = _idx_stats(idx)
    if not torch.equal(mask_fp, idx_fp):
        raise RuntimeError("mask/idx fingerprint mismatch")
    slice_rows = []
    k = sup.num_selected()
    bounds = ([(0, sup.split), (sup.split, k)] if slices == 2 else
              [(i * k // slices, (i + 1) * k // slices)
               for i in range(slices)])
    for lo, hi in bounds:
        slice_rows.append({"lo": lo, "hi": hi, "k": hi - lo,
                           "fingerprint": _idx_stats(idx[lo:hi])[0].tolist()})
    guard = mask_fp.tolist() + idx_fp.tolist() + [runs]
    for row in slice_rows:
        guard.extend(row["fingerprint"])
    metadata = {
        "mask_fingerprint": mask_fp.tolist(),
        "idx_fingerprint": idx_fp.tolist(),
        "idx_runs": runs,
        "idx_adjacent_pair_fraction": (
            adjacent / (idx.numel() - 1) if idx.numel() > 1 else 0.0),
        "slices": slice_rows,
    }
    return metadata, guard


class Runner:
    def __init__(self, args, rank, device, group):
        self.a = args
        self.rank = rank
        self.device = device
        self.group = group
        self.world = torch.distributed.get_world_size()
        self.mask = Maskery(device, args.model)
        self.op = torch.distributed.ReduceOp.AVG
        self.input_gen = torch.Generator(device=device)
        self.bucket = torch.empty(self.mask.N, dtype=torch.float32,
                                  device=device)
        self._reset_bucket()
        self.rows = []
        self._twin = None
        self._side = None
        # Production buffer contract: one persistent, grow-only,
        # 4M-rounded buffer per bucket key, allocated at first use and kept.
        self._probe_buf = None
        self.env = self._env()

    def _gather_buf(self, k):
        cap = -(-k // (4 << 20)) * (4 << 20)
        if (self._probe_buf is None
                or self._probe_buf.numel() < cap):
            self._probe_buf = torch.empty(
                max(cap, 0), dtype=torch.float32, device=self.device)
        return self._probe_buf

    def _reset_bucket(self):
        self.input_gen.manual_seed(20751101 + self.rank)
        self.bucket.normal_(generator=self.input_gen)

    def _env(self):
        shas = {}
        for path, key in ((str(SGA_ROOT), "sga_sha"),):
            try:
                shas[key] = subprocess.run(
                    ["git", "-C", path, "rev-parse", "HEAD"],
                    capture_output=True, text=True, timeout=20).stdout.strip()
            except Exception:
                shas[key] = ""
        hosts = [None] * self.world
        torch.distributed.all_gather_object(hosts, socket.gethostname())
        span_lengths = [e - s for s, e in self.mask.spans]
        return {
            "ts_start": datetime.now(timezone.utc).isoformat(),
            "world": self.world, "hosts": hosts,
            "gpu": torch.cuda.get_device_name(self.device),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "nccl": ".".join(map(str, torch.cuda.nccl.version())),
            "model": self.a.model,
            "model_label": self.mask.asset["label"],
            "run_id": self.a.run_id,
            "bucket_numel": self.mask.N,
            "bucket_gib": round(self.mask.N * 4 / 2**30, 5),
            "span_count": len(span_lengths),
            "span_numel_min": min(span_lengths),
            "span_numel_max": max(span_lengths),
            "span_numel_mean": statistics.fmean(span_lengths),
            "trace_step": self.mask.asset["step"],
            "op": "AVG", "factor": 1.0,
            "iters": self.a.iters, "warmup": self.a.warmup,
            "trace_assets": {
                "catalog": os.path.join(self.mask.trace, "catalog.pt"),
                "state": self.mask.state_path,
                "catalog_sha256": self.mask.asset["catalog_sha256"],
                "state_sha256": self.mask.asset["state_sha256"],
            },
            **shas,
        }

    # ---- row plumbing ------------------------------------------------
    def _agree(self, vals):
        t = torch.tensor(vals, dtype=torch.int64, device=self.device)
        lo, hi = t.clone(), t.clone()
        torch.distributed.all_reduce(lo, torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(hi, torch.distributed.ReduceOp.MAX)
        if not torch.equal(lo, hi):
            raise RuntimeError(f"cross-rank mask drift: {vals}")

    def _emit_row(self, scene, arm, layout, block_size, emission, slices,
                  dist, r, k, kb, wire, ms, opname, extra=None):
        trim, med, std = _stats(ms)
        agg = torch.tensor([trim], dtype=torch.float64, device=self.device)
        torch.distributed.all_reduce(agg, torch.distributed.ReduceOp.MAX)
        row = dict(scene=scene, arm=arm, layout=layout,
                   block_size=block_size, emission=emission, buckets=1,
                   slices=slices, dist=dist, ratio_nominal=r,
                   k_realized=k, k_blocks=kb, bytes_wire=wire,
                   ms_iter=[round(x, 4) for x in ms],
                   ms_trim30=round(trim, 4), ms_med=round(med, 4),
                   ms_std=round(std, 4), rank_max=round(agg.item(), 4),
                   op=opname, factor=1.0)
        assert set(row.keys()) == set(FIELDS)
        if extra:
            row.update(extra)
        self.rows.append(row)
        if self.rank == 0:
            _log(f"  row {len(self.rows):3d} {scene:12s} {arm:14s} "
                 f"r={r:<5} sl={slices} em={emission:9s} k={k:>10} "
                 f"t={trim:8.3f} ms rankmax={agg.item():8.3f}")
        return row

    def _backend(self, emission, slices):
        set_args(SimpleNamespace(**{
            **sga_defaults(),
            "sga_backend": "torch_pipelined_index",
            "sga_backend_layout": "er",
            "sga_backend_emission": emission,
            "sga_backend_index_slices": slices,
            "sga_backend_high_priority_group": False,
        }))
        return TorchPipelinedIndexBackend()

    def _native_extra(self, support_meta=None, **kw):
        out = {"model": self.a.model, "run_id": self.a.run_id,
               "trace_step": self.mask.asset["step"], "transport": "er",
               "selection": "real_element"}
        if support_meta is not None:
            out["support"] = support_meta
        out.update(kw)
        return out

    # ---- twin PG + S2X choreography --------------------------------
    def _twin_group(self):
        if self._twin is None:
            from torch.distributed import ProcessGroupNCCL
            opts = ProcessGroupNCCL.Options()
            opts.is_high_priority_stream = True
            twin = torch.distributed.new_group(
                ranks=list(range(self.world)), backend="nccl",
                pg_options=opts, device_id=self.device)
            warm = torch.zeros(8 << 20, dtype=torch.float32,
                               device=self.device)
            torch.distributed.all_reduce(warm, group=twin)
            small = torch.zeros(1, device=self.device)
            torch.distributed.all_reduce(small, group=twin)
            torch.cuda.synchronize()
            self._twin = twin
        if self._side is None:
            self._side = torch.cuda.Stream()
        return self._twin

    def _s2x_step(self, sup, buf):
        """pack0(main) -> AR0(twin) || pack1(side) -> join -> AR1(twin)."""
        idx = sup.idx
        k = idx.numel()
        k0 = k // 2
        twin = self._twin_group()
        side, main = self._side, torch.cuda.current_stream()
        pack_selected(self.bucket, idx[:k0], buf[:k0], 1.0)
        w0 = torch.distributed.all_reduce(
            buf[:k0], op=self.op, group=twin, async_op=True)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            pack_selected(self.bucket, idx[k0:], buf[k0:], 1.0)
        ev = torch.cuda.Event()
        ev.record(side)
        main.wait_event(ev)
        w1 = torch.distributed.all_reduce(
            buf[k0:], op=self.op, group=twin, async_op=True)
        w0.wait()
        w1.wait()

    def _s2x_wb_step(self, sup, buf):
        """wb overlap: gather0(main) -> AR0(twin) || gather1(side) -> join
        -> AR1(twin) -> scatter0 (hides under AR1) -> scatter1."""
        idx = sup.idx
        k = idx.numel()
        k0 = k // 2
        twin = self._twin_group()
        side, main = self._side, torch.cuda.current_stream()
        torch.index_select(self.bucket, 0, idx[:k0], out=buf[:k0])
        w0 = torch.distributed.all_reduce(
            buf[:k0], op=self.op, group=twin, async_op=True)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            torch.index_select(self.bucket, 0, idx[k0:], out=buf[k0:])
        ev = torch.cuda.Event()
        ev.record(side)
        main.wait_event(ev)
        w1 = torch.distributed.all_reduce(
            buf[k0:], op=self.op, group=twin, async_op=True)
        w0.wait()
        scatter_selected(self.bucket, idx[:k0], buf[:k0])
        w1.wait()
        scatter_selected(self.bucket, idx[k0:], buf[k0:])

    def s2x_row(self, scene, r, sup, support_meta):
        k = sup.num_selected()
        buf = self._gather_buf(k)
        self._reset_bucket()
        if os.environ.get("S7_FASTFN"):
            idx = sup.idx
            k0 = k // 2
            twin = self._twin_group()
            side = self._side
            main = torch.cuda.current_stream()
            bucket = self.bucket
            b = buf[:k]
            rd_ = torch.distributed.ReduceOp.AVG

            def fn():
                pack_selected(bucket, idx[:k0], b[:k0], 1.0)
                w0 = torch.distributed.all_reduce(
                    b[:k0], op=rd_, group=twin, async_op=True)
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    pack_selected(bucket, idx[k0:], b[k0:], 1.0)
                ev = torch.cuda.Event()
                ev.record(side)
                main.wait_event(ev)
                w1 = torch.distributed.all_reduce(
                    b[k0:], op=rd_, group=twin, async_op=True)
                w0.wait()
                w1.wait()
        else:
            fn = lambda: self._s2x_step(sup, buf[:k])  # noqa: E731
        trace_path = os.environ.get("S7_TRACE_S2X")
        if trace_path:
            for _ in range(6):
                fn()
            torch.cuda.synchronize()
            torch.distributed.barrier()
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(12):
                    fn()
                torch.cuda.synchronize()
            torch.distributed.barrier()
            if self.rank == 0:
                prof.export_chrome_trace(trace_path)
        ms = time_fn(fn, self.a.warmup, self.a.iters)
        if os.environ.get("S7_DEBUG_RANKS"):
            loc = _stats(ms)
            allr = [None] * self.world
            torch.distributed.all_gather_object(allr, loc)
            if self.rank == 0:
                print(f"[S2X-RANKS] " + " ".join(
                    f"r{i}:{v[0]:.3f}" for i, v in enumerate(allr)),
                    flush=True)
        row = self._emit_row(
            scene, "abs_m", "element", 1, "compact", 2, "real", r, k, 0,
            k * 4, ms, "sparse_allreduce",
            extra=self._native_extra(
                support_meta, choreography="s2x_twin",
                pair_id=f"r{round(r * 100):03d}_s2x",
                same_support=True))
        return row

    def s2x_wb_row(self, scene, r, sup, support_meta):
        k = sup.num_selected()
        buf = self._gather_buf(k)
        self._reset_bucket()
        fn = lambda: self._s2x_wb_step(sup, buf[:k])  # noqa: E731
        ms = time_fn(fn, self.a.warmup, self.a.iters)
        row = self._emit_row(
            scene, "abs_m", "element", 1, "writeback", 2, "real", r, k, 0,
            k * 4, ms, "sparse_allreduce",
            extra=self._native_extra(
                support_meta, choreography="s2x_twin_wb",
                pair_id=f"r{round(r * 100):03d}_s2x_wb",
                same_support=True))
        return row

    def s2x_smoke(self):
        """Numerical gate for the S2X choreography (fill_(rank+1) trick)."""
        sup = self.mask.support(0.20)
        _, guard = _support_metadata(sup, 2)
        self._agree(guard)
        k = sup.num_selected()
        expected = (self.world + 1) / 2.0
        original = float(self.rank + 1)
        buf = torch.empty(k, dtype=torch.float32, device=self.device)
        self.bucket.fill_(original)
        self._s2x_step(sup, buf)
        torch.cuda.synchronize()
        avg_bad = torch.count_nonzero(buf != expected)
        clear_bad = torch.count_nonzero(self.bucket[sup.idx] != 0)
        chunk = 1 << 22
        un_bad = torch.zeros(1, dtype=torch.int64, device=self.device)
        for lo in range(0, self.mask.N, chunk):
            hi = min(lo + chunk, self.mask.N)
            uns = sup.mask_u8[lo:hi] == 0
            un_bad += torch.count_nonzero(
                (self.bucket[lo:hi] != original) & uns)
        bad = torch.stack([avg_bad, clear_bad, un_bad.reshape(())])
        torch.distributed.all_reduce(bad, torch.distributed.ReduceOp.MAX)
        vals = [int(x) for x in bad.cpu().tolist()]
        if any(vals):
            raise RuntimeError(f"S2X smoke FAIL: {vals}")
        # writeback choreography gate: selected == avg, unselected kept
        self.bucket.fill_(original)
        self._s2x_wb_step(sup, buf)
        torch.cuda.synchronize()
        wb_avg_bad = torch.count_nonzero(self.bucket[sup.idx] != expected)
        wb_un_bad = self._unselected_mismatches(sup, original)
        bad = torch.stack([wb_avg_bad, wb_un_bad.reshape(())])
        torch.distributed.all_reduce(bad, torch.distributed.ReduceOp.MAX)
        vals = [int(x) for x in bad.cpu().tolist()]
        if any(vals):
            raise RuntimeError(f"S2X-wb smoke FAIL: {vals}")
        if self.rank == 0:
            _log(f"S2X smoke PASS cp+wb (k={k}, mismatches all zero)")
        del sup, buf
        torch.cuda.empty_cache()

    # ---- gates -------------------------------------------------------
    def _unselected_mismatches(self, sup, expected):
        bad = torch.zeros(1, dtype=torch.int64, device=self.device)
        chunk = 1 << 22
        for lo in range(0, self.mask.N, chunk):
            hi = min(lo + chunk, self.mask.N)
            unselected = sup.mask_u8[lo:hi] == 0
            bad += torch.count_nonzero(
                (self.bucket[lo:hi] != expected) & unselected)
        return bad.reshape(())

    def numerical_smoke(self):
        sup = self.mask.support(0.20)
        support_meta, guard = _support_metadata(sup, 2)
        self._agree(guard)
        k = sup.num_selected()
        expected = (self.world + 1) / 2.0
        original = float(self.rank + 1)
        rd = torch.distributed.ReduceOp.AVG

        be = self._backend("compact", 2)
        self.bucket.fill_(original)
        compact_out = be.allreduce_sparse(
            self.bucket, sup, self.group, 1.0, rd, key=0)
        torch.cuda.synchronize()
        compact_values = compact_out.clone()
        c_avg = torch.count_nonzero(compact_values != expected)
        c_clear = torch.count_nonzero(self.bucket[sup.idx] != 0)
        c_uns = self._unselected_mismatches(sup, original)
        del be, compact_out

        be = self._backend("writeback", 2)
        self.bucket.fill_(original)
        wb_out = be.allreduce_sparse(
            self.bucket, sup, self.group, 1.0, rd, key=0)
        torch.cuda.synchronize()
        wb_sel = self.bucket[sup.idx]
        w_avg = torch.count_nonzero(wb_sel != expected)
        w_uns = self._unselected_mismatches(sup, original)
        paired = torch.count_nonzero(compact_values != wb_sel)
        none_bad = torch.tensor(int(wb_out is not None),
                                dtype=torch.int64, device=self.device)
        del be, wb_out

        bad = torch.stack([c_avg, c_clear, c_uns, none_bad, w_avg, w_uns,
                           paired]).to(torch.int64)
        torch.distributed.all_reduce(bad, torch.distributed.ReduceOp.MAX)
        vals = [int(x) for x in bad.cpu().tolist()]
        if any(vals):
            raise RuntimeError(f"native ER numerical smoke failed: {vals}")
        self.env["numerical_smoke"] = {
            "status": "PASS", "k": k, "mismatch_counts": vals}
        if self.rank == 0:
            _log(f"numerical smoke PASS: k={k} all mismatch counts zero")
        del sup, compact_values, wb_sel
        torch.cuda.empty_cache()

    def dense_row(self, scene, arm="dense", extra=None):
        n = self.mask.N

        def step():
            torch.distributed.all_reduce(self.bucket, op=self.op)

        ms = time_fn(step, self.a.warmup, self.a.iters)
        return self._emit_row(scene, arm, "dense", 0, "er", 2, "none", 1.0,
                              n, 0, n * 4, ms, "dense_allreduce",
                              extra=extra)

    def native_pair(self, scene, cell_index, r, slices):
        sup = self.mask.support(r)
        support_meta, guard = _support_metadata(sup, slices)
        self._agree(guard)
        k = sup.num_selected()
        pair_id = f"r{round(r * 100):03d}_s{slices}"
        order = ["compact", "writeback"]
        if (cell_index + self.a.run_id - 1) % 2:
            order.reverse()
        rows = []
        for position, emission in enumerate(order):
            self._reset_bucket()
            be = self._backend(emission, slices)
            rd = torch.distributed.ReduceOp.AVG

            def step():
                be.allreduce_sparse(self.bucket, sup, self.group, 1.0, rd,
                                    key=0)

            ms = time_fn(step, self.a.warmup, self.a.iters)
            del be
            torch.cuda.empty_cache()
            extra = self._native_extra(
                support_meta, pair_id=pair_id, pair_position=position,
                pair_order=">".join(order), same_support=True,
                cell_index=cell_index,
                input_restore="deterministic_normal_before_warmup")
            rows.append(self._emit_row(
                scene, "abs_m", "element", 1, emission, slices, "real", r,
                k, 0, k * 4, ms, "sparse_allreduce", extra=extra))
        return rows, sup, support_meta

    # ---- scenes -----------------------------------------------------
    def scene_S7(self, smoke=False):
        scene = "S7smoke" if smoke else "S7slices"
        skip = set(filter(None, os.environ.get("S7_SKIP", "").split(",")))
        if "numerical" not in skip:
            self.numerical_smoke()
        if "s2xsmoke" not in skip:
            self.s2x_smoke()
        if "dense" not in skip:
            self.dense_row(scene, arm="dense_pre", extra={
                **self._native_extra(), "dense_role": "primary"})
        if smoke and os.environ.get("S7_S2XFIRST"):
            sup = self.mask.support(0.20)
            support_meta, guard = _support_metadata(sup, 2)
            self._agree(guard)
            self.s2x_row(scene, 0.20, sup, support_meta)
            self.s2x_wb_row(scene, 0.20, sup, support_meta)
            del sup
            torch.cuda.empty_cache()
        cells = ([(0.20, 2)] if smoke else
                 [(r, s) for r in S7_RATIOS for s in S7_SLICES])
        for cell_index, (r, slices) in enumerate(cells):
            rows, sup, support_meta = self.native_pair(
                scene, cell_index, r, slices)
            if slices == 2:
                # can-s2-beat-s1 probes on the very same support (cp + wb)
                self.s2x_row(scene, r, sup, support_meta)
                self.s2x_wb_row(scene, r, sup, support_meta)
            if not smoke and slices == 1:
                self.scene_S8_on_support(sup, r, support_meta)
            del sup
            torch.cuda.empty_cache()
        self.dense_row(scene, arm="dense_post", extra={
            **self._native_extra(), "dense_role": "drift_sensitivity"})

    def scene_S8topo(self):
        """slice=1 breakdown across topologies: dense anchors + s1 pairs +
        phase rows at r=20/30/40 (one job per world size)."""
        scene = "S8topo"
        self.numerical_smoke()
        self.dense_row(scene, arm="dense_pre", extra={
            **self._native_extra(), "dense_role": "primary"})
        for cell_index, r in enumerate(S7_RATIOS):
            _, sup, meta = self.native_pair(scene, cell_index, r, 1)
            self.scene_S8_on_support(sup, r, meta, scene)
            del sup
            torch.cuda.empty_cache()
        self.dense_row(scene, arm="dense_post", extra={
            **self._native_extra(), "dense_role": "drift_sensitivity"})

    def scene_S8_on_support(self, sup, r, support_meta, scene="S8breakdown"):
        """slice=1 phase decomposition on one shared element support."""
        idx = sup.idx
        k = idx.numel()
        buf = self._gather_buf(k)
        g = self.bucket
        rd = torch.distributed.ReduceOp.AVG
        pack_selected(g, idx, buf, 1.0)   # warm + fill buf for comm_only
        torch.cuda.synchronize()
        base = self._native_extra(support_meta, pair_id=f"r{round(r*100):03d}_s1")

        def k_pack():
            pack_selected(g, idx, buf, 1.0)

        def k_gather():
            torch.index_select(g, 0, idx, out=buf)

        def k_scatter():
            scatter_selected(g, idx, buf)

        def k_comm():
            torch.distributed.all_reduce(
                buf, op=rd, group=self.group, async_op=True).wait()

        for name, fn in (("kernel_pack", k_pack),
                         ("kernel_gather", k_gather),
                         ("comm_only", k_comm),
                         ("kernel_scatter", k_scatter)):
            ms = time_fn(fn, self.a.warmup, self.a.iters)
            self._emit_row(scene, name, "element", 1, "er", 1, "real", r,
                           k, 0, k * 4, ms, "kernel_timing",
                           extra=base)


# ------------------------------------------------------------------- io
def write_status(out_dir, progress, node, extra=None):
    st = {"node": node, "progress": progress,
          "ts": datetime.now(timezone.utc).isoformat()}
    if extra:
        st.update(extra)
    tmp = os.path.join(out_dir, ".status.tmp")
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, os.path.join(out_dir, "status.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="S7slices,S8breakdown")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--model", choices=sorted(MODEL_ASSETS), default="llama")
    ap.add_argument("--run-id", type=int, default=1)
    args = ap.parse_args()
    if args.run_id < 1:
        ap.error("--run-id must be >= 1")
    scene_args = [s.strip() for s in args.scenes.split(",") if s.strip()]

    rank, device, group = init_dist()
    out_dir = os.path.abspath(args.out)
    node = socket.gethostname()
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        for marker in ("DONE", "FAIL", "rc"):
            p = os.path.join(out_dir, marker)
            if os.path.exists(p):
                os.remove(p)
        write_status(out_dir, "boot", node)
    torch.distributed.barrier()

    runner = Runner(args, rank, device, group)
    try:
        for scene in scene_args:
            _log(f"=== scene {scene} start ===")
            if rank == 0:
                write_status(out_dir, f"scene:{scene}", node)
            torch.distributed.barrier()
            fn = {"S7slices": lambda: runner.scene_S7(),
                  "S7smoke": lambda: runner.scene_S7(smoke=True),
                  "S8topo": runner.scene_S8topo,
                  "S8breakdown": lambda: None}[scene]
            fn()
            if rank == 0:
                rows = [r for r in runner.rows
                        if r["scene"] in SCENE_ROWS[scene]]
                doc = {"scene": scene, "env": runner.env, "rows": rows}
                path = os.path.join(out_dir, f"{scene}.json")
                with open(path, "w") as f:
                    json.dump(doc, f, ensure_ascii=False, indent=1)
                _log(f"wrote {path} ({len(rows)} rows)")
        if rank == 0:
            runner.env["ts_end"] = datetime.now(timezone.utc).isoformat()
            with open(os.path.join(out_dir, "harness_result.json"), "w") as f:
                json.dump({"env": runner.env, "rows": runner.rows}, f,
                          ensure_ascii=False, indent=1)
            write_status(out_dir, f"done rows={len(runner.rows)}", node)
            with open(os.path.join(out_dir, "DONE"), "w") as f:
                f.write(f"{len(runner.rows)} rows\n")
            with open(os.path.join(out_dir, "rc"), "w") as f:
                f.write("0\n")
        torch.distributed.barrier()
    except Exception as e:  # noqa: BLE001 — fail-loud attempt contract
        traceback.print_exc()
        if rank == 0:
            with open(os.path.join(out_dir, "FAIL"), "w") as f:
                f.write(repr(e))
            with open(os.path.join(out_dir, "rc"), "w") as f:
                f.write("1\n")
            write_status(out_dir, f"failed: {e!r}", node)
        sys.exit(1)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    if "RANK" not in os.environ:
        nproc = os.environ.get("NPROC", "8")
        os.execvp("torchrun", [
            "torchrun", f"--nproc_per_node={nproc}", "--standalone",
            os.path.abspath(__file__)] + sys.argv[1:])
    main()
