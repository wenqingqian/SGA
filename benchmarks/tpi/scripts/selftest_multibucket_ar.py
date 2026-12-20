#!/usr/bin/env python3
"""CPU-only contract tests for the multi-bucket echo, probe and judge."""
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tpi_paths import DATA_ROOT, FIXTURE_ROOT, SCRIPTS_DIR  # noqa: E402
DATA = DATA_ROOT
SCRIPTS = SCRIPTS_DIR


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expect_reject(label, fn, checks):
    try:
        fn()
    except (ValueError, KeyError, StopIteration):
        checks.append({"case": label, "status": "PASS_REJECTED"})
        return
    raise AssertionError(f"{label}: invalid input was accepted")


def synthetic_run(path, model="qwen", ratio=0.2, run_id=1, world=32,
                  global_scale=0.9):
    sequence = [
        "v2_bucket", "v2_bucket_aa", "v2_bucket_deferred_twin2",
        "global_w1_plain", "global_w1_twin", "global_w2_twin1",
        "global_w2_plain_twin", "global_w2_twin2", "global_w2_twin2_aa",
        "coalesced_wave",
    ]
    rows = []
    numeric = []
    specs = [("sequence", "schedule", arm) for arm in sequence]
    specs += [
        ("isolated", label, arm)
        for label in ("bucket_min", "bucket_median_lower", "bucket_max", "wave0", "wave1")
        for arm in ("full1_plain", "dual2_twin2")
    ]
    for position, (kind, label, arm) in enumerate(specs):
        base = 10.0
        if arm in ("global_w2_twin2", "global_w2_twin2_aa"):
            base *= global_scale
        samples = [base + (iteration - 20) * 1e-5 for iteration in range(40)]
        by_rank = {str(rank): samples[:] for rank in range(world)}
        rows.append({
            "model": model, "ratio_nominal": ratio, "run_id": run_id,
            "world": world, "kind": kind, "size_label": label, "arm_id": arm,
            "pair_position": position, "measurement_status": "MEASURED_CUDA_EVENTS",
            "ms_iter_by_rank": by_rank,
            "trim30_by_rank": [sorted(samples)[5:35] for _ in range(world)],
            "rank_max": 0.0,
        })
        numeric.append({
            "model": model, "ratio_nominal": ratio, "kind": kind,
            "size_label": label, "arm_id": arm, "global_mismatch_count": 0,
        })
    probe = load_module("selftest_probe_trim", SCRIPTS / "probe_multibucket_ar.py")
    for row in rows:
        trims = [probe.trim_core(values) for values in row["ms_iter_by_rank"].values()]
        row["trim30_by_rank"] = trims
        row["rank_max"] = max(trims)
    doc = {
        "schema": "tpi-multibucket-ar-probe-v1", "status": "PASS",
        "geometry_status": "MEASURED_RUNTIME_ENGINE", "runtime_echo_validated": True,
        "measurement_status": {
            "ar_wall_time": "MEASURED_CUDA_EVENTS",
            "f_bucket": "NOT_IDENTIFIED_MODEL_TERM",
            "f_wave": "NOT_IDENTIFIED_MODEL_TERM",
        },
        "model": model, "ratios": [ratio], "run_id": run_id, "world": world,
        "warmup": 10, "iters": 40, "numeric_only": False,
        "numeric_rows": numeric, "rows": rows,
    }
    path.write_text(json.dumps(doc))


def main():
    checks = []
    probe = load_module("selftest_probe", SCRIPTS / "probe_multibucket_ar.py")
    geometry_path = FIXTURE_ROOT / "multibucket_geometry.json"
    echo_path = FIXTURE_ROOT / "multibucket_runtime_echo.json"
    geometry = json.loads(geometry_path.read_text())
    echo = json.loads(echo_path.read_text())
    geometry_sha = sha256(geometry_path)
    assert echo["geometry_sha256"] == geometry_sha
    assert geometry["status"] == "PASS"
    assert echo["status"] == "PASS"
    for model in ("llama", "qwen", "gpt"):
        args = SimpleNamespace(
            runtime_echo=str(echo_path), allow_reconstructed_smoke=False,
            smoke=False, numeric_only=False, model=model,
            ratios=[0.05, 0.10, 0.20, 0.30, 0.40, 0.50],
        )
        validated, status = probe.validate_runtime_echo(args, geometry, geometry_sha)
        assert validated["schema"] == "tpi-runtime-multibucket-echo-v1"
        assert status == "MEASURED_RUNTIME_ENGINE"
        checks.append({"case": f"accept_{model}_six_ratios", "status": "PASS"})

    full = object()
    isolated_view = object()
    assert probe.numeric_view_for_spec({"kind": "sequence"}, full) is full
    assert probe.numeric_view_for_spec(
        {"kind": "isolated", "view": isolated_view}, full) is isolated_view
    checks.append({"case": "isolated_numeric_checks_only_target_view", "status": "PASS"})

    old_path = FIXTURE_ROOT / "multibucket_geometry_reconstructed_catalog_order.json"
    old = json.loads(old_path.read_text())
    assert old["status"] == "INVALID_FOR_PER_BUCKET_LAYOUT"
    expect_reject(
        "reject_catalog_order_geometry",
        lambda: probe.validate_runtime_echo(
            SimpleNamespace(
                runtime_echo=str(echo_path), allow_reconstructed_smoke=False,
                smoke=False, numeric_only=False, model="llama", ratios=[0.2],
            ), old, sha256(old_path)),
        checks,
    )
    expect_reject(
        "reject_catalog_order_development_smoke",
        lambda: probe.validate_runtime_echo(
            SimpleNamespace(
                runtime_echo=None, allow_reconstructed_smoke=True,
                smoke=True, numeric_only=True, model="llama", ratios=[0.2],
            ), old, sha256(old_path)),
        checks,
    )
    expect_reject(
        "reject_formal_without_echo",
        lambda: probe.validate_runtime_echo(
            SimpleNamespace(
                runtime_echo=None, allow_reconstructed_smoke=False,
                smoke=False, numeric_only=False, model="llama", ratios=[0.2],
            ), geometry, geometry_sha),
        checks,
    )

    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".selftest_", dir=DATA) as tmp_name:
        tmp = Path(tmp_name)
        bad_k = copy.deepcopy(echo)
        bad_k["models"]["llama"]["ratios"][0]["per_bucket_k"][0] += 1
        bad_k["models"]["llama"]["ratios"][0]["per_bucket_k"][-1] -= 1
        bad_k_path = tmp / "bad_k.json"
        bad_k_path.write_text(json.dumps(bad_k))
        expect_reject(
            "reject_total_preserving_per_bucket_k_mismatch",
            lambda: probe.validate_runtime_echo(
                SimpleNamespace(
                    runtime_echo=str(bad_k_path), allow_reconstructed_smoke=False,
                    smoke=False, numeric_only=False, model="llama", ratios=[0.2],
                ), geometry, geometry_sha),
            checks,
        )
        bad_span = copy.deepcopy(echo)
        bad_span["models"]["llama"]["record_spans_by_bucket"][0][0][1] -= 1
        bad_span_path = tmp / "bad_span.json"
        bad_span_path.write_text(json.dumps(bad_span))
        expect_reject(
            "reject_record_span_coverage_gap",
            lambda: probe.validate_runtime_echo(
                SimpleNamespace(
                    runtime_echo=str(bad_span_path), allow_reconstructed_smoke=False,
                    smoke=False, numeric_only=False, model="llama", ratios=[0.2],
                ), geometry, geometry_sha),
            checks,
        )

        for label, scale, expected in (
                ("resolvable", 0.9, "RESOLVABLE"),
                ("unresolved_not_killed", 1.0, "NOT_RESOLVABLE")):
            run1 = tmp / f"{label}_run1.json"
            run2 = tmp / f"{label}_run2.json"
            synthetic_run(run1, run_id=1, global_scale=scale)
            synthetic_run(run2, run_id=2, global_scale=scale)
            out = tmp / f"{label}_verdict.json"
            subprocess.run([
                sys.executable, str(SCRIPTS / "judge_multibucket_ar.py"),
                str(run1), str(run2), "--allow-incomplete", "--out", str(out),
            ], check=True, stdout=subprocess.DEVNULL)
            verdict = json.loads(out.read_text())
            assert verdict["status"] == "PASS"
            cell = verdict["cells"][0]
            assert cell["ar_headroom_status"] == expected
            if expected == "NOT_RESOLVABLE":
                assert cell["route_status"] == "UNDECIDED_PACK_EXPOSURE_BOUND_REQUIRED"
            checks.append({"case": f"judge_{label}", "status": "PASS"})

        drift = tmp / "protocol_drift.json"
        synthetic_run(drift, world=16)
        drift_out = tmp / "protocol_drift_verdict.json"
        rejected = subprocess.run([
            sys.executable, str(SCRIPTS / "judge_multibucket_ar.py"),
            str(drift), str(drift), "--allow-incomplete", "--out", str(drift_out),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert rejected.returncode != 0
        assert json.loads(drift_out.read_text())["status"] == "FAIL"
        checks.append({"case": "judge_reject_protocol_drift", "status": "PASS_REJECTED"})

    for name in (
            "echo_multibucket_runtime.py", "analyze_multibucket_geometry.py",
            "probe_multibucket_ar.py", "judge_multibucket_ar.py",
            "selftest_multibucket_ar.py"):
        source = (SCRIPTS / name).read_text()
        compile(source, str(SCRIPTS / name), "exec")
    checks.append({"case": "python_compile", "status": "PASS"})
    result = {
        "schema": "tpi-multibucket-cpu-selftests-v1",
        "status": "PASS",
        "scope": "synthetic contract tests only; not GPU or performance evidence",
        "geometry_sha256": geometry_sha,
        "runtime_echo_sha256": sha256(echo_path),
        "historical_geometry_status": old["status"],
        "checks": checks,
    }
    out = DATA / "multibucket_cpu_selftests.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS {len(checks)} checks; wrote {out}")


if __name__ == "__main__":
    main()
