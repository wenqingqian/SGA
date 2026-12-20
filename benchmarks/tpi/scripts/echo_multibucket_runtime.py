#!/usr/bin/env python3
"""Echo the real Megatron multi-bucket layout and per-bucket selected counts.

The bucket layout is produced by the real `_ParamAndGradBuffer` +
`partition_buckets` code path, with parameter order parsed from the DDP
listing emitted by the recorded production run.  Selection uses the
production HistogramSelect over the recorded abs(m) optimizer state.

This is CPU-only.  It replaces the catalog-order reconstruction, which is
not the runtime bucket order: the optimizer record order and the DDP
named_parameter order differ inside each layer.
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from tpi_paths import ASSET_ROOT, DATA_ROOT, EVIDENCE_ROOT, SGA_ROOT  # noqa: E402
_MEGATRON = Path(os.environ.get(
    "MEGATRON_SGA_DIR", str(SGA_ROOT.parent / "Megatron-LM")))
if not (_MEGATRON / "megatron").is_dir():
    raise RuntimeError(
        f"Megatron-LM source not found at {_MEGATRON}; set MEGATRON_SGA_DIR")
if str(_MEGATRON) not in sys.path:
    sys.path.insert(0, str(_MEGATRON))

from sga.plugins.selection._histogram import HistogramSelect  # noqa: E402
from megatron.core.distributed.param_and_grad_buffer import (  # noqa: E402
    _ParamAndGradBuffer,
)
from megatron.core.distributed.distributed_data_parallel_config import (  # noqa: E402
    DistributedDataParallelConfig,
)

OUT_DEFAULT = DATA_ROOT / "multibucket_runtime_echo.json"
GEOMETRY_OUT_DEFAULT = DATA_ROOT / "multibucket_geometry.json"
RATIOS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
BUCKET_SIZE = 40_000_000
ASSETS = {
    "llama": {
        "step": 4000,
        "numel": 1_236_600_832,
        "spans": 99,
        "catalog_sha256": "3a20a54ca3ed18d06d08eafc17deebf5a6be937208d45f2e8683eb5a6a644520",
        "state_sha256": "1e47c739e3d57cb42177faaf372fef3b7de3dfe3b519f9cba112145ec841d868",
    },
    "qwen": {
        "step": 4001,
        "numel": 596_049_920,
        "spans": 226,
        "catalog_sha256": "dca3ed06ab84bc684db40be5421e8a1283f79f2474000bce2b83f28781ff337c",
        "state_sha256": "a6e2e38cc961d83a97b8f012e5832ef4255ad63c13039f78130a4c409ef2659d",
    },
    "gpt": {
        "step": 4001,
        "numel": 1_314_246_080,
        "spans": 292,
        "catalog_sha256": "a3e3983631e5ca85415393751dc28413c361a3d84f7c9430e71fad527aa4e0e3",
        "state_sha256": "eb703ee141ab7619e2ecc14dfad9fc72965bb70aff2ed1b08b5de138dddfd806",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_counts():
    path = EVIDENCE_ROOT / "formal_scaling.json"
    if not path.is_file():
        raise RuntimeError(f"missing reference evidence: {path}")
    judge = json.loads(path.read_text())
    expected = {model: {} for model in ASSETS}
    for run in judge["runs"]:
        if run["topology"] != "dp32" or run["run_id"] != 1:
            continue
        for row in run["rows"]:
            ratio = float(row["ratio_nominal"])
            previous = expected[run["model"]].setdefault(ratio, row["k_realized"])
            assert previous == row["k_realized"]
    assert all(set(values) == set(RATIOS) for values in expected.values())
    return expected


def parse_runtime_order(path, expected_count):
    """First 'Params for bucket 1' block, in the buffer's own order."""
    lines = path.read_text(errors="replace").splitlines()
    start = next(
        (i for i, line in enumerate(lines) if "Params for bucket 1" in line), None
    )
    if start is None:
        raise ValueError(f"no bucket listing in {path}")
    names = []
    for line in lines[start + 1:]:
        if "Params for bucket" in line:
            break
        match = re.search(r"module\.([^\s(]+)", line)
        if match:
            names.append(match.group(1))
    if len(names) != expected_count:
        raise ValueError(
            f"{path}: listing has {len(names)} params, expected {expected_count}"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate parameter names in listing")
    return names


def build_runtime_buffer(names_with_shapes, dp_size=32):
    params = []
    params_with_names = []
    param_to_name = {}
    for name, shape in names_with_shapes:
        param = torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))
        params.append(param)
        params_with_names.append((param, name))
        param_to_name[param] = name

    class Group:
        def size(self):
            return dp_size

    config = DistributedDataParallelConfig(
        use_distributed_optimizer=False,
        overlap_grad_reduce=False,
        bucket_size=None,
        average_in_collective=False,
    )
    with mock.patch("torch.cuda.current_device", return_value="cpu"), \
            mock.patch(
                "megatron.core.distributed.param_and_grad_buffer.log_on_each_pipeline_stage"
            ):
        buffer = _ParamAndGradBuffer(
            ddp_config=config,
            param_dtype=torch.bfloat16,
            grad_dtype=torch.float32,
            params_with_names=params_with_names,
            data_parallel_group=Group(),
            bucket_size=BUCKET_SIZE,
            param_to_name=param_to_name,
            gradient_scaling_factor=1.0,
            param_indices=list(range(len(params))),
            nccl_ub=False,
            pg_collection=mock.MagicMock(),
        )
    return buffer, params


def balanced_waves(values):
    total = sum(values)
    split = min(
        range(1, len(values) + 1),
        key=lambda i: (max(sum(values[:i]), total - sum(values[:i])), i),
    )
    return [list(range(split)), list(range(split, len(values)))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="llama,qwen,gpt")
    parser.add_argument("--out", default=str(OUT_DEFAULT))
    parser.add_argument("--geometry-out", default=str(GEOMETRY_OUT_DEFAULT))
    parser.add_argument("--ratio-set", default=",".join(str(x) for x in RATIOS))
    args = parser.parse_args()
    models = [model for model in args.models.split(",") if model]
    ratios = tuple(float(x) for x in args.ratio_set.split(","))
    if any(model not in ASSETS for model in models):
        raise ValueError("unknown model")
    expected = expected_counts()

    echo_models = {}
    geometry_models = {}
    for model in models:
        asset = ASSETS[model]
        trace = ASSET_ROOT / model
        if not trace.is_dir():
            raise RuntimeError(f"TPI_ASSET_ROOT has no trace directory for {model}: {trace}")
        log_path = trace / "ddp.log"
        catalog_path = trace / "catalog.pt"
        state_path = trace / f"step_{asset['step']:06d}_state.pt"
        for path, expected_sha in (
                (catalog_path, asset["catalog_sha256"]),
                (state_path, asset["state_sha256"])):
            actual = sha256(path)
            if actual != expected_sha:
                raise ValueError(f"{path}: sha256 {actual} != {expected_sha}")

        catalog = torch.load(catalog_path, map_location="cpu", weights_only=False)["catalog"]
        shapes = {name: tuple(meta["shape"]) for name, meta in catalog.items()}
        listing = parse_runtime_order(log_path, asset["spans"])
        if set(listing) != set(shapes):
            raise ValueError(f"{model}: runtime listing and catalog name sets differ")
        if sum(math.prod(shapes[name]) for name in shapes) != asset["numel"]:
            raise ValueError(f"{model}: catalog numel mismatch")

        # named_parameters order: the buffer stores the reverse of it.
        named_order = list(reversed(listing))
        buffer, params = build_runtime_buffer(
            [(name, shapes[name]) for name in named_order]
        )
        if sum(bucket.grad_data.numel() for bucket in buffer.buckets) != asset["numel"]:
            raise ValueError(f"{model}: bucket numel total mismatch")
        if buffer.numel != asset["numel"]:
            raise ValueError(f"{model}: buffer numel mismatch")

        state = torch.load(state_path, map_location="cpu", weights_only=False, mmap=True)
        payload = state["payload"]
        scores = {name: payload["m"][name].reshape(-1).abs().to(torch.float32)
                  for name in shapes}

        # Engine selection meta order: bucket order, then params_list order.
        param_name = {id(param): name for param, name in zip(params, named_order)}
        views = []
        bucket_slices = []
        bucket_numel = []
        bucket_param_counts = []
        bucket_names = []
        spans_by_bucket = []
        for bucket in buffer.buckets:
            local_views = []
            local_names = []
            local_spans = []
            for param in bucket.params_list:
                name = param_name[id(param)]
                view = scores[name]
                if view.numel() != param.numel():
                    raise ValueError(f"{model}/{name}: score numel mismatch")
                local_views.append(view)
                local_names.append(name)
                local_spans.append(list(bucket.param_to_index[param]))
            bucket_slices.append((len(views), len(views) + len(local_views)))
            views.extend(local_views)
            bucket_numel.append(int(bucket.grad_data.numel()))
            bucket_param_counts.append(len(local_views))
            bucket_names.append(local_names)
            spans_by_bucket.append(local_spans)
        if len(views) != len(shapes):
            raise ValueError(f"{model}: view count mismatch")
        if sum(bucket_numel) != asset["numel"]:
            raise ValueError(f"{model}: bucket numel mismatch")

        selector = HistogramSelect(
            mode="balanced", block_size=1, block_reduce="mean", global_allreduce=False
        )
        ratio_rows = []
        geometry_ratios = []
        for ratio in ratios:
            k_requested = max(1, int(round(asset["numel"] * ratio)))
            _, masks = selector.select(views, k_requested, None)
            if len(masks) != len(views):
                raise ValueError(f"{model}/{ratio}: mask count mismatch")
            per_bucket = [0] * len(bucket_numel)
            # Masks are aligned with views, accumulated by bucket slice.
            for (lo, hi), bucket_id in zip(bucket_slices, range(len(bucket_slices))):
                per_bucket[bucket_id] = sum(int(m.sum().item()) for m in masks[lo:hi])
            k_total = sum(per_bucket)
            if k_total != expected[model][ratio]:
                raise ValueError(
                    f"{model}/{ratio}: k_total {k_total} != reference "
                    f"{expected[model][ratio]}"
                )
            wave_indices = balanced_waves(per_bucket)
            wave_k = [sum(per_bucket[i] for i in wave) for wave in wave_indices]
            payloads = [k * 4 / (1 << 20) for k in per_bucket]
            ratio_rows.append({
                "ratio_nominal": ratio,
                "k_requested": k_requested,
                "k_realized": k_total,
                "reference_dp32_k_realized": expected[model][ratio],
                "per_bucket_k": per_bucket,
            })
            geometry_ratios.append({
                "ratio_nominal": ratio,
                "k_realized": k_total,
                "reference_dp32_k_realized": expected[model][ratio],
                "per_bucket_k": per_bucket,
                "per_bucket_payload_mib": payloads,
                "empty_buckets": sum(k == 0 for k in per_bucket),
                "payload_mib_min_median_max": [
                    min(payloads), statistics.median(payloads), max(payloads)],
                "dominant_bucket_fraction_of_selected": max(per_bucket) / k_total,
                "balanced_w2_bucket_indices": wave_indices,
                "balanced_w2_k": wave_k,
                "balanced_w2_max_wave_fraction_of_selected": max(wave_k) / k_total,
            })
            del masks
        del scores, payload, state, views
        torch.cuda.empty_cache()

        echo_models[model] = {
            "bucket_numel": bucket_numel,
            "bucket_param_counts": bucket_param_counts,
            "bucket_param_names": bucket_names,
            "record_spans_by_bucket": spans_by_bucket,
            "bucket_count": len(bucket_numel),
            "ratios": ratio_rows,
            "runtime_order_log": log_path.name,
            "runtime_order_log_sha256": sha256(log_path),
            "runtime_order_listing_sha256": hashlib.sha256(
                "\n".join(listing).encode()).hexdigest(),
            "bucket_size_elements": BUCKET_SIZE,
        }
        geometry_models[model] = {
            "numel": asset["numel"],
            "span_count": asset["spans"],
            "catalog": str(catalog_path.relative_to(ASSET_ROOT)),
            "state": str(state_path.relative_to(ASSET_ROOT)),
            "catalog_sha256": asset["catalog_sha256"],
            "state_sha256": asset["state_sha256"],
            "bucket_count": len(bucket_numel),
            "bucket_numel": bucket_numel,
            "bucket_param_counts": bucket_param_counts,
            "bucket_numel_min_median_max": [
                min(bucket_numel), statistics.median(bucket_numel), max(bucket_numel)],
            "ratios": geometry_ratios,
            "runtime_order_log": log_path.name,
            "runtime_order_log_sha256": sha256(log_path),
        }
        print(f"{model}: B={len(bucket_numel)} N={asset['numel']} ratios={len(ratios)} PASS", flush=True)
        del buffer, params, catalog

    geometry = {
        "schema": "tpi-runtime-multibucket-geometry-v1",
        "status": "PASS",
        "scope": "real Megatron _ParamAndGradBuffer layout with runtime DDP order; production HistogramSelect over recorded abs(m); CPU-only",
        "measurement_status": {
            "geometry": "MEASURED_RUNTIME_ENGINE_LAYOUT",
            "reference_total_k_crosscheck": "PASS",
            "runtime_bucket_echo": "PASS",
            "f_bucket": "NOT_MEASURED",
            "f_wave": "NOT_MEASURED",
            "speedup": "NOT_MEASURED",
        },
        "layout_assumptions": {
            "algorithm": "Megatron _compute_default_per_buffer_param_layout via real _ParamAndGradBuffer; reverse named_parameters order, close at >=bucket_size, no padding",
            "bucket_size_elements": BUCKET_SIZE,
            "order_source": "DDP bucket listing from the recorded training log; named order is its reverse",
            "single_parameter_and_gradient_dtype_group": True,
            "tp_pp_cp_ep": 1,
            "fresh_gpu_run": False,
            "engine_attach_crosscheck": "NOT_RUN",
        },
        "selection": {
            "implementation": "sga.plugins.selection._histogram.HistogramSelect",
            "mode": "balanced",
            "block_size": 1,
            "block_reduce": "mean",
            "global_allreduce": False,
            "score": "abs(recorded optimizer m), upcast to FP32",
            "k_rule": "max(1, int(round(N * ratio)))",
            "engine_meta_order": "bucket order, then bucket.params_list order",
        },
        "models": geometry_models,
    }
    geometry_path = Path(args.geometry_out)
    geometry_path.parent.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    geometry_path.write_text(json.dumps(geometry, indent=2) + "\n")
    geometry_sha = sha256(geometry_path)

    echo = {
        "schema": "tpi-runtime-multibucket-echo-v1",
        "status": "PASS",
        "measurement_status": "MEASURED_RUNTIME_ENGINE",
        "geometry_sha256": geometry_sha,
        "geometry": str(geometry_path.relative_to(DATA_ROOT)
                        if geometry_path.resolve().is_relative_to(DATA_ROOT)
                        else geometry_path.name),
        "scope": "real Megatron buffer layout and production selector on CPU; not a fresh GPU run",
        "fresh_gpu_run": False,
        "models": echo_models,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(echo, indent=2) + "\n")
    print(f"PASS wrote {geometry_path}")
    print(f"PASS wrote {out_path}")


if __name__ == "__main__":
    main()
