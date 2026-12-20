#!/usr/bin/env python3
"""Historical catalog-order counterexample, invalid for per-bucket layout.

The optimizer catalog order is not the DDP runtime parameter order.  This
script is retained only to demonstrate that total-k reconciliation can pass
while bucket numels, per-bucket k and wave partitions are wrong.  Use
``echo_multibucket_runtime.py`` for the measured runtime layout.
"""
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch

from tpi_paths import ASSET_ROOT, DATA_ROOT, EVIDENCE_ROOT, SGA_ROOT  # noqa: E402
from sga.plugins.selection._histogram import HistogramSelect  # noqa: E402

OUT = DATA_ROOT / "multibucket_geometry_reconstructed_catalog_order.json"
RATIOS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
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


def bucket_layout(names, numels, bucket_size=40_000_000):
    """Mirror _compute_default_per_buffer_param_layout (reverse, no padding)."""
    assignment = {}
    sizes = []
    param_counts = []
    bucket_id = 0
    accumulated = 0
    count = 0
    for name in reversed(names):
        assignment[name] = bucket_id
        accumulated += numels[name]
        count += 1
        if accumulated >= bucket_size:
            sizes.append(accumulated)
            param_counts.append(count)
            bucket_id += 1
            accumulated = 0
            count = 0
    if count:
        sizes.append(accumulated)
        param_counts.append(count)
    assert len(sizes) == len(param_counts)
    assert max(assignment.values()) == len(sizes) - 1
    assert set(assignment) == set(names) and sum(sizes) == sum(numels.values())
    return assignment, sizes, param_counts


def expected_counts():
    path = EVIDENCE_ROOT / "formal_scaling.json"
    if not path.is_file():
        raise RuntimeError(f"missing reference evidence: {path}")
    judge = json.loads(path.read_text())
    expected = {model: {} for model in ASSETS}
    for run in judge["runs"]:
        if run["topology"] != "dp32" or run["run_id"] != 1:
            continue
        model = run["model"]
        for row in run["rows"]:
            ratio = row["ratio_nominal"]
            previous = expected[model].setdefault(ratio, row["k_realized"])
            assert previous == row["k_realized"]
    assert all(set(values) == set(RATIOS) for values in expected.values())
    return expected


def balanced_waves(values, waves):
    """Contiguous deterministic partition minimizing the largest wave sum."""
    assert waves >= 1
    if waves == 1:
        return [list(range(len(values)))]
    # The production candidate only needs W=2 for the initial desk analysis.
    assert waves == 2 and values
    total = sum(values)
    split = min(range(1, len(values) + 1),
                key=lambda i: (max(sum(values[:i]), total - sum(values[:i])), i))
    return [list(range(split)), list(range(split, len(values)))]


def main():
    expected = expected_counts()
    result = {
        "schema": "tpi-default-multibucket-geometry-v1",
        "status": "INVALID_FOR_PER_BUCKET_LAYOUT",
        "scope": "historical counterexample: catalog order is not DDP runtime order; only total-k reconciliation remains valid, while bucket numels, per-bucket k and wave partitions must not be used",
        "measurement_status": {
            "geometry": "INVALID_CATALOG_ORDER_NOT_RUNTIME_LAYOUT",
            "reference_total_k_crosscheck": "PASS_TOTAL_K_ONLY",
            "runtime_bucket_echo": "FAILED_CATALOG_ORDER_MISMATCH",
            "f_bucket": "NOT_MEASURED",
            "f_wave": "NOT_MEASURED",
            "speedup": "NOT_MEASURED",
        },
        "layout_assumptions": {
            "algorithm": "Megatron _compute_default_per_buffer_param_layout: reverse parameter order, close bucket at >=bucket_size, no padding",
            "bucket_size_elements": 40_000_000,
            "bucket_size_rule": "max(40M, 1M*dp_size) for dp8/dp16/dp32 = 40M",
            "single_parameter_and_gradient_dtype_group": True,
            "tp_pp_cp_ep": 1,
            "runtime_bucket_count_directly_measured": False,
            "catalog_order_matches_runtime_parameter_order": False,
        },
        "models": {},
    }
    for model, asset in ASSETS.items():
        trace = ASSET_ROOT / model
        if not trace.is_dir():
            raise RuntimeError(f"TPI_ASSET_ROOT has no trace directory for {model}: {trace}")
        catalog_path = trace / "catalog.pt"
        state_path = trace / f"step_{asset['step']:06d}_state.pt"
        assert sha256(catalog_path) == asset["catalog_sha256"]
        assert sha256(state_path) == asset["state_sha256"]
        catalog = torch.load(catalog_path, map_location="cpu", weights_only=False)["catalog"]
        names = list(catalog)
        numels = {name: math.prod(catalog[name]["shape"]) for name in names}
        assert len(names) == asset["spans"] and sum(numels.values()) == asset["numel"]
        assignment, sizes, param_counts = bucket_layout(names, numels)
        state = torch.load(state_path, map_location="cpu", weights_only=False, mmap=True)
        payload = state["payload"]
        scores = [payload["m"][name].reshape(-1).abs().to(torch.float32) for name in names]
        assert sum(score.numel() for score in scores) == asset["numel"]
        model_result = {
            "catalog": str(catalog_path.relative_to(ASSET_ROOT)),
            "state": str(state_path.relative_to(ASSET_ROOT)),
            "catalog_sha256": asset["catalog_sha256"],
            "state_sha256": asset["state_sha256"],
            "bucket_count": len(sizes),
            "bucket_numel": sizes,
            "bucket_param_counts": param_counts,
            "bucket_numel_min_median_max": [min(sizes), statistics.median(sizes), max(sizes)],
            "ratios": [],
        }
        selector = HistogramSelect(mode="balanced", block_size=1,
                                   block_reduce="mean", global_allreduce=False)
        for ratio in RATIOS:
            k_requested = max(1, round(asset["numel"] * ratio))
            _, masks = selector.select(scores, k_requested, None)
            per_bucket = [0] * len(sizes)
            for name, mask in zip(names, masks):
                per_bucket[assignment[name]] += int(mask.sum().item())
            k_total = sum(per_bucket)
            assert k_total == expected[model][ratio], (model, ratio, k_total, expected[model][ratio])
            wave_indices = balanced_waves(per_bucket, 2)
            wave_k = [sum(per_bucket[i] for i in indices) for indices in wave_indices]
            payloads_mib = [k * 4 / (1 << 20) for k in per_bucket]
            model_result["ratios"].append({
                "ratio_nominal": ratio,
                "k_realized": k_total,
                "reference_dp32_k_realized": expected[model][ratio],
                "per_bucket_k": per_bucket,
                "per_bucket_payload_mib": payloads_mib,
                "empty_buckets": sum(k == 0 for k in per_bucket),
                "payload_mib_min_median_max": [min(payloads_mib), statistics.median(payloads_mib), max(payloads_mib)],
                "dominant_bucket_fraction_of_selected": max(per_bucket) / k_total,
                "balanced_w2_bucket_indices": wave_indices,
                "balanced_w2_k": wave_k,
                "balanced_w2_max_wave_fraction_of_selected": max(wave_k) / k_total,
            })
            del masks
        result["models"][model] = model_result
        del scores, payload, catalog
        print(f"{model}: B={len(sizes)} N={asset['numel']} ratios=6 PASS", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"TOTAL_K_ONLY_PASS; PER_BUCKET_LAYOUT_INVALID wrote {OUT}")


if __name__ == "__main__":
    main()
