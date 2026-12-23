#!/usr/bin/env python3
"""Host-side trial wrapper for the TPI aligned direct-total probe on dp4 GPUs 0-3.

Runs one fresh torchrun job per requested model inside the ``sga-gzlu``
container with ``CUDA_VISIBLE_DEVICES=0,1,2,3`` and ``EXPECTED_WORLD=4``,
holding the official timing protocol fixed (warmup=25, iters=120,
sorted[15:105] mean, rank-MAX). Parses ``harness_result.json`` on the host,
checks every protocol and numeric-gate field, and writes ``metrics.json``
containing ``dense_speedup_avg``, ``naive_topk_speedup_avg`` and
``goal_score = min(dense_speedup_avg / 1.6, naive_topk_speedup_avg / 1.2)``.

Standard library only; runs on the host outside the GPU container.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

SGA_HOST = Path(__file__).resolve().parents[3]
WS_HOST = SGA_HOST.parent
CONTAINER = os.environ.get("SGA_TPI_CONTAINER", "sga-gzlu")
CONT_WS = "/workspace"
CONT_SGA = f"{CONT_WS}/SGA"

WORLD = 4
GPUS = "0,1,2,3"
WARMUP = 25
ITERS = 120
ALL_MODELS = ("llama", "qwen", "gpt")
ALL_RATIOS = (0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5]
TARGET_DENSE = 1.6
TARGET_TOPK = 1.2
INNER_TIMEOUT_MARGIN_S = 120
TOTAL_TRIAL_BUDGET_S = 5100

INNER_SCRIPT = r"""
set -euo pipefail
cd "$CONT_SGA"
source ./env.sh --check >/dev/null
exec timeout -k 15 "$JOB_TIMEOUT" torchrun \
  --nnodes=1 --nproc_per_node="$WORLD" \
  --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:$PORT" \
  benchmarks/tpi/scripts/probe_aligned_target.py \
  --model "$MODEL" --ratios "$RATIOS" --run-id "$RUN_ID" \
  --warmup "$WARMUP" --iters "$ITERS" --out "$OUT_C"
"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Trial config JSON path")
    p.add_argument("--seed", default="", help="Trial seed integer")
    p.add_argument("--metrics-out", required=True, help="Output metrics.json path")
    return p.parse_args()


def load_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("trial config must be a JSON object")
    models_in = raw.get("models", list(ALL_MODELS))
    if isinstance(models_in, str):
        models_in = [m.strip() for m in models_in.split(",") if m.strip()]
    bad_models = [m for m in models_in if m not in ALL_MODELS]
    if bad_models or not models_in:
        raise ValueError(f"invalid models {models_in}; choose from {ALL_MODELS}")
    models = [m for m in ALL_MODELS if m in models_in]

    ratios_in = raw.get("ratios", DEFAULT_RATIOS)
    if isinstance(ratios_in, str):
        ratios_in = [float(x) for x in ratios_in.split(",") if x.strip()]
    ratios = []
    for r in ratios_in:
        rf = float(r)
        if not any(abs(rf - a) < 1e-9 for a in ALL_RATIOS):
            raise ValueError(f"ratio {rf} not in {ALL_RATIOS}")
        if not any(abs(rf - a) < 1e-9 for a in ratios):
            ratios.append(rf)
    ratios.sort()
    if not ratios:
        raise ValueError("ratios must be non-empty")

    for key in ("world", "gpus"):
        if key in raw:
            expected = WORLD if key == "world" else GPUS
            if str(raw[key]) != str(expected):
                raise ValueError(f"scale is fixed at {key}={expected}, got {raw[key]}")

    cooldown_s = float(raw.get("cooldown_s", 30.0))
    if not math.isfinite(cooldown_s) or not (0.0 <= cooldown_s <= 300.0):
        raise ValueError("cooldown_s must be in [0, 300]")

    canonical = {
        "models": models,
        "ratios": ratios,
        "cooldown_s": cooldown_s,
        "world": WORLD,
        "gpus": GPUS,
    }
    return canonical


def host_to_container(path):
    rel = Path(path).resolve().relative_to(WS_HOST.resolve())
    return str(Path(CONT_WS) / rel).replace(os.sep, "/")


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sga_code_digest():
    entries = []
    for p in sorted((SGA_HOST / "sga").rglob("*.py")):
        rel = p.relative_to(SGA_HOST).as_posix()
        entries.append((rel, sha256_file(p)))
    blob = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), len(entries)


def gpu_edge_temps():
    hy_smi = "/opt/hyhal/bin/hy-smi"
    if not Path(hy_smi).is_file():
        return {}
    try:
        out = subprocess.run(
            [hy_smi, "--showtemp"], capture_output=True, text=True, timeout=8)
        temps = {}
        cur = None
        for line in out.stdout.splitlines():
            m = re.search(r"HCU\[(\d+)\]", line)
            if m:
                cur = int(m.group(1))
            elif "Temperature (Sensor edge)" in line and cur is not None:
                m2 = re.search(r":\s*([0-9.]+)", line)
                if m2:
                    temps[str(cur)] = float(m2.group(1))
        return temps
    except Exception:
        return {}


def cleanup_model_jobs(model):
    pattern = f"probe_aligned_target.py --model {model} "
    try:
        subprocess.run(
            ["docker", "exec", CONTAINER, "pkill", "-9", "-f", pattern],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except Exception:
        pass


def run_model_job(model, ratios_str, run_id, trial_host_dir, cooldown_left, deadline):
    if cooldown_left > 0:
        print(f"[wrapper] cooldown {cooldown_left:.0f}s before {model}", flush=True)
        time.sleep(cooldown_left)
    now = time.monotonic()
    remaining = deadline - now
    if remaining < 300:
        raise RuntimeError(f"insufficient trial budget left for {model}: {remaining:.0f}s")
    # Leave room for INNER_TIMEOUT_MARGIN_S and one final cleanup pass.
    job_timeout = int(max(240.0, min(2100.0, remaining - INNER_TIMEOUT_MARGIN_S)))

    out_host = trial_host_dir / f"{model}_run{run_id}"
    if out_host.exists():
        shutil.rmtree(out_host)
    out_host.mkdir(parents=True, exist_ok=False)
    out_c = host_to_container(out_host)
    log_host = out_host / "console_wrapper.log"

    env_pairs = {
        "CUDA_VISIBLE_DEVICES": GPUS,
        "ROCR_VISIBLE_DEVICES": GPUS,
        "HIP_VISIBLE_DEVICES": GPUS,
        "EXPECTED_WORLD": str(WORLD),
        "WORLD_SIZE": str(WORLD),
        "SGA_ROOT": CONT_SGA,
        "TPI_ASSET_ROOT": f"{CONT_WS}/tpi_assets",
        "TPI_DATA_ROOT": f"{CONT_WS}/tpi_data",
        "TPI_FIXTURE_ROOT": f"{CONT_SGA}/benchmarks/tpi/fixtures",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": "1",
        "CONT_SGA": CONT_SGA,
        "OUT_C": out_c,
        "MODEL": model,
        "RATIOS": ratios_str,
        "RUN_ID": str(run_id),
        "WARMUP": str(WARMUP),
        "ITERS": str(ITERS),
        "JOB_TIMEOUT": str(job_timeout),
    }
    port = str(free_port())
    env_pairs["PORT"] = port

    argv = ["docker", "exec", "-w", CONT_SGA]
    for k, v in env_pairs.items():
        argv.extend(["-e", f"{k}={v}"])
    argv.extend([CONTAINER, "bash", "-c", INNER_SCRIPT, "bash"])

    temps_before = gpu_edge_temps()
    t0 = time.monotonic()
    print(f"[wrapper] start model={model} run_id={run_id} job_timeout={job_timeout}s "
          f"port={port} out={out_host} edge_temps={temps_before}", flush=True)
    rc = None
    timed_out_host = False
    with open(log_host, "wb") as lf:
        proc = subprocess.Popen(
            argv, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        last_hb = t0
        while True:
            try:
                rc = proc.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                pass
            elapsed = time.monotonic() - t0
            if elapsed > job_timeout + 60:
                timed_out_host = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
                proc.wait(timeout=10)
                rc = -signal.SIGKILL
                break
            if elapsed - (last_hb - t0) >= 120:
                last_hb = time.monotonic()
                print(f"[wrapper] running model={model} elapsed={elapsed:.0f}s",
                      flush=True)

    duration_s = round(time.monotonic() - t0, 2)
    temps_after = gpu_edge_temps()
    result_path = out_host / "harness_result.json"
    if timed_out_host or rc != 0:
        cleanup_model_jobs(model)
        tail = ""
        try:
            tail = log_host.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            tail = "\n".join(tail)
        except Exception:
            pass
        print(f"[wrapper] job failed model={model} rc={rc} duration={duration_s}s\n{tail}",
              flush=True)
        raise RuntimeError(f"{model} job failed rc={rc} timed_out={timed_out_host}")
    if not result_path.is_file():
        raise RuntimeError(f"{model} exited 0 but missing {result_path}")

    data = json.loads(result_path.read_text(encoding="utf-8"))
    if data.get("status") != "PASS":
        raise RuntimeError(f"{model} status={data.get('status')}")
    if data.get("measurement_status") != "MEASURED_CUDA_EVENTS":
        raise RuntimeError(f"{model} measurement_status={data.get('measurement_status')}")
    if (data.get("numeric_gates") or {}).get("status") != "PASS":
        raise RuntimeError(f"{model} numeric_gates not PASS")
    if data.get("numeric_only") or data.get("smoke"):
        raise RuntimeError(f"{model} numeric_only/smoke flag set")
    if data.get("warmup") != WARMUP or data.get("iters") != ITERS:
        raise RuntimeError(f"{model} warmup/iters mismatch: {data.get('warmup')}/{data.get('iters')}")
    if data.get("world") != WORLD or data.get("scale") != f"dp{WORLD}":
        raise RuntimeError(f"{model} world/scale mismatch: {data.get('world')}/{data.get('scale')}")
    if int(data.get("run_id")) != int(run_id):
        raise RuntimeError(f"{model} run_id mismatch: {data.get('run_id')} != {run_id}")

    req_ratios = sorted(float(x) for x in ratios_str.split(","))
    got_ratios = sorted(float(x) for x in data.get("ratios", []))
    if len(req_ratios) != len(got_ratios) or any(
            abs(a - b) > 1e-9 for a, b in zip(req_ratios, got_ratios)):
        raise RuntimeError(f"{model} ratios mismatch: {got_ratios} != {req_ratios}")

    rows = {}
    for row in data.get("rows", []):
        arm = row.get("arm")
        if arm in ("dense_pre", "dense_post"):
            rows[(None, arm)] = row
        elif row.get("r") is not None:
            rows[(round(float(row["r"]), 6), arm)] = row

    cells = []
    for rf in req_ratios:
        key = round(rf, 6)
        needed = ("dense", "baseline", "candidate", "candidate_aa",
                  "baseline_aa", "reference_ours", "fused_compact")
        for arm in needed:
            if (key, arm) not in rows or "total_ms" not in rows[(key, arm)]:
                raise RuntimeError(f"{model} r={rf} missing arm {arm} total_ms")
        d = float(rows[(key, "dense")]["total_ms"])
        b = float(rows[(key, "baseline")]["total_ms"])
        c = float(rows[(key, "candidate")]["total_ms"])
        if d <= 0 or b <= 0 or c <= 0:
            raise RuntimeError(f"{model} r={rf} non-positive total_ms")
        cells.append({
            "model": model,
            "r": rf,
            "dense_total_ms": round(d, 6),
            "baseline_total_ms": round(b, 6),
            "candidate_total_ms": round(c, 6),
            "reference_ours_total_ms": round(float(rows[(key, "reference_ours")]["total_ms"]), 6),
            "fused_compact_total_ms": round(float(rows[(key, "fused_compact")]["total_ms"]), 6),
            "dense_comm_ms": round(float(rows[(key, "dense")]["comm_ms"]), 6),
            "candidate_comm_ms": round(float(rows[(key, "candidate")]["comm_ms"]), 6),
            "s_dense": d / c,
            "s_topk": b / c,
            "aa_cand_rel": abs(float(rows[(key, "candidate_aa")]["total_ms"]) - c) / c,
            "aa_base_rel": abs(float(rows[(key, "baseline_aa")]["total_ms"]) - b) / b,
        })

    dpre = rows.get((None, "dense_pre"), {}).get("comm_ms")
    dpost = rows.get((None, "dense_post"), {}).get("comm_ms")
    print(f"[wrapper] done model={model} duration={duration_s}s "
          f"mean_s_dense={sum(x['s_dense'] for x in cells) / len(cells):.4f} "
          f"mean_s_topk={sum(x['s_topk'] for x in cells) / len(cells):.4f} "
          f"dense_pre/post={dpre}/{dpost} edge_temps={temps_after}", flush=True)
    return {
        "model": model,
        "duration_s": duration_s,
        "result_json_host": str(result_path),
        "result_json_sha256": sha256_file(result_path),
        "console_log_host": str(log_host),
        "reference_assets_sha256": data.get("reference_assets_sha256", {}),
        "dense_pre_comm_ms": dpre,
        "dense_post_comm_ms": dpost,
        "edge_temps_before": temps_before,
        "edge_temps_after": temps_after,
        "max_memory_allocated_gib_rank_max": data.get("max_memory_allocated_gib_rank_max"),
        "cells": cells,
    }


def main():
    args = parse_args()
    cfg = load_config(args.config)
    seed_str = str(args.seed).strip()
    seed_val = int(seed_str) if seed_str else 1
    run_id = abs(seed_val) if abs(seed_val) >= 1 else 1

    exp_id = os.environ.get("AGENTSPACE_PLAN_ID", "manual")
    run_label = os.environ.get("AGENTSPACE_RUN_ID", "") or f"manual_{int(time.time())}"
    cfg_hash = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    trial_host_dir = (
        WS_HOST / "tpi_data" / "envelope_trials"
        / f"{exp_id}_{run_label}_s{seed_val}_{cfg_hash}"
    )
    trial_host_dir.mkdir(parents=True, exist_ok=True)
    (trial_host_dir / "trial_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sga_digest, sga_files = sga_code_digest()
    print(f"[wrapper] trial dir={trial_host_dir} cfg={cfg} run_id={run_id} "
          f"sga_code_sha256={sga_digest} ({sga_files} files)", flush=True)

    deadline = time.monotonic() + TOTAL_TRIAL_BUDGET_S
    ratios_str = ",".join(f"{r:g}" for r in cfg["ratios"])
    jobs = []
    all_cells = []
    for i, model in enumerate(cfg["models"]):
        cooldown = cfg["cooldown_s"] if i > 0 else 0.0
        job = run_model_job(model, ratios_str, run_id, trial_host_dir,
                            cooldown, deadline)
        jobs.append(job)
        all_cells.extend(job["cells"])
        post_digest, _ = sga_code_digest()
        if post_digest != sga_digest:
            raise RuntimeError("sga/ python sources changed during trial execution")

    s_dense_avg = sum(c["s_dense"] for c in all_cells) / len(all_cells)
    s_topk_avg = sum(c["s_topk"] for c in all_cells) / len(all_cells)
    goal_score = min(s_dense_avg / TARGET_DENSE, s_topk_avg / TARGET_TOPK)

    per_model = {}
    for model in cfg["models"]:
        mcells = [c for c in all_cells if c["model"] == model]
        md = sum(c["s_dense"] for c in mcells) / len(mcells)
        mt = sum(c["s_topk"] for c in mcells) / len(mcells)
        per_model[model] = {
            "dense_speedup_avg": round(md, 6),
            "naive_topk_speedup_avg": round(mt, 6),
            "goal_score": round(min(md / TARGET_DENSE, mt / TARGET_TOPK), 6),
            "s_dense_by_ratio": {f"{c['r']:g}": round(c["s_dense"], 4) for c in mcells},
            "s_topk_by_ratio": {f"{c['r']:g}": round(c["s_topk"], 4) for c in mcells},
            "max_aa_cand_rel": round(max(c["aa_cand_rel"] for c in mcells), 6),
            "max_aa_base_rel": round(max(c["aa_base_rel"] for c in mcells), 6),
        }

    metrics = {
        "goal_score": round(goal_score, 6),
        "dense_speedup_avg": round(s_dense_avg, 6),
        "naive_topk_speedup_avg": round(s_topk_avg, 6),
        "goal_score_unrounded": goal_score,
        "dense_speedup_avg_unrounded": s_dense_avg,
        "naive_topk_speedup_avg_unrounded": s_topk_avg,
        "per_model": per_model,
        "config": cfg,
        "seed": seed_val,
        "run_id": run_id,
        "world": WORLD,
        "gpus": GPUS,
        "warmup": WARMUP,
        "iters": ITERS,
        "sga_code_sha256": sga_digest,
        "jobs": jobs,
    }
    out_path = Path(args.metrics_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    (trial_host_dir / "summary.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[wrapper] goal_score={goal_score:.6f} "
          f"dense_speedup_avg={s_dense_avg:.6f} "
          f"naive_topk_speedup_avg={s_topk_avg:.6f}", flush=True)
    print(json.dumps({
        "goal_score": metrics["goal_score"],
        "dense_speedup_avg": metrics["dense_speedup_avg"],
        "naive_topk_speedup_avg": metrics["naive_topk_speedup_avg"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
