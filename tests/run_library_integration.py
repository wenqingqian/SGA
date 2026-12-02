#!/usr/bin/env python3
"""Opt-in real Megatron integration smoke; default mode only renders commands.

All paths are supplied by the caller. Run inside the configured training
Python environment; a node/resource-lock wrapper belongs outside this runner.
No production functions are replaced except a test-only observer around the
engine optimizer entry, which delegates exactly once without changing inputs.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import time


BRANCH, WINDOW, ENDPOINT, CHECKPOINT = 2, 6, 8, 7
ARMS = ("abs_m_r20_T3", "abs_g_r20_T3")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("path must be absolute")
    return path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("dry-run", "run", "self-test"), default="dry-run")
    p.add_argument("--sga-root", type=absolute, required=True)
    p.add_argument("--megatron-root", type=absolute, required=True)
    p.add_argument("--tokenizer", type=absolute, required=True)
    p.add_argument("--data-prefix", type=absolute, required=True)
    p.add_argument("--output-root", type=absolute, required=True,
                   help="new direct child of SGA/.cache/library_integration")
    p.add_argument("--python", type=absolute, required=True)
    p.add_argument("--reuse-capture-root", type=absolute,
                   help="completed capture in a prior root; reused read-only after argv validation")
    p.add_argument("--stage-timeout", type=int, default=600)
    return p


def check_paths(a):
    base = (a.sga_root / ".cache/library_integration").resolve()
    require(a.output_root.parent.resolve() == base,
            "output root must be a direct child of SGA/.cache/library_integration")
    require(not os.path.lexists(a.output_root), "output root already exists")
    require(a.stage_timeout > 0, "stage timeout must be positive")
    for path in (a.python, a.sga_root / "sga/train_gpt.py",
                 a.megatron_root / "pretrain_gpt.py", a.tokenizer,
                 Path(str(a.data_prefix) + ".bin"), Path(str(a.data_prefix) + ".idx")):
        require(path.exists(), "missing input: " + str(path))
    require(CHECKPOINT + 1 == ENDPOINT == BRANCH + WINDOW,
            "day-zero state/checkpoint phase mismatch")


def common(a, stage):
    r = a.output_root
    return ["--num-layers", "2", "--hidden-size", "128", "--ffn-hidden-size", "512",
            "--num-attention-heads", "4", "--seq-length", "64",
            "--max-position-embeddings", "64", "--bf16",
            "--tensor-model-parallel-size", "1", "--pipeline-model-parallel-size", "1",
            "--context-parallel-size", "1", "--micro-batch-size", "1",
            "--global-batch-size", "8", "--train-iters", "10",
            "--lr", "0.0001", "--min-lr", "0.0001", "--lr-decay-style", "constant",
            "--weight-decay", "0.01", "--clip-grad", "1.0", "--seed", "1234",
            "--rerun-mode", "disabled", "--optimizer", "adam",
            "--attention-dropout", "0", "--hidden-dropout", "0",
            "--untie-embeddings-and-output-weights", "--transformer-impl", "transformer_engine",
            "--tokenizer-type", "HuggingFaceTokenizer", "--tokenizer-model", str(a.tokenizer),
            "--data-path", str(a.data_prefix), "--split", "99,1,0",
            "--data-cache-path", str(r / "data_cache" / stage), "--num-workers", "0",
            "--ckpt-format", "torch_dist", "--load", str(r / "checkpoints" / (stage + "_empty")),
            "--save", str(r / "checkpoints" / stage), "--save-interval", "1000",
            "--eval-interval", "1000", "--eval-iters", "0", "--log-interval", "1",
            "--timing-log-level", "0", "--log-memory-interval", "1"]


def replace(flags, key, value):
    flags[flags.index(key) + 1] = str(value)


def sga_flags():
    return ["--sga-enabled", "true", "--sga-score", "abs_m",
            "--sga-selection-method", "histogram", "--sga-selection-histogram-mode", "balanced",
            "--sga-selection-ratio-percent", "20", "--sga-cycle-period", "3",
            "--sga-cycle-start-iter", "0", "--sga-optimizer", "adamw",
            "--sga-optimizer-residual-mean", "false",
            "--sga-optimizer-full-sync-inactive-lr-scale", "1",
            "--sga-backend", "torch_pipelined_index", "--sga-backend-emission", "compact"]


def launch(a, stage, flags, observe=False):
    target = [str(a.sga_root / "sga/train_gpt.py")]
    if observe:
        target = [str(Path(__file__).resolve()), "_worker", str(a.output_root / "evidence" / stage),
                  str(a.sga_root / "sga/train_gpt.py")]
    return [str(a.python), "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc-per-node=8"] + target + flags


def eval_command(a, name, state, assert_match=False, output=None):
    flags = common(a, name)
    replace(flags, "--load", a.output_root / "checkpoints/scaffold")
    replace(flags, "--eval-iters", 10)
    flags += ["--num-query-groups", "4",
              "--eval-global-batch-size", "8", "--eval-micro-batch-size", "1",
              "--skip-train", "--no-load-optim", "--no-load-rng",
              "--sga-eval-trace-state", str(state), "--sga-eval-output",
              str(output or a.output_root / "eval" / name),
              "--sga-eval-arm", name, "--sga-eval-checkpoint-iteration", str(CHECKPOINT),
              "--sga-eval-assert-template-match", str(assert_match).lower()]
    return launch(a, name, flags)


def commands(a):
    r = a.output_root
    capture = common(a, "capture") + sga_flags()
    replace(capture, "--save-interval", CHECKPOINT)
    capture += ["--sga-shadow", "true", "--sga-trace-dir", str(r / "trace"),
                "--sga-trace-branch-points", "2,8", "--sga-trace-window", "6",
                "--sga-trace-dump-dtype", "fp32"]
    result = [("capture", launch(a, "capture", capture))]
    result.append(("replay", [str(a.python), "-m", "sga.replay", "--trace-dir", str(r / "trace"),
                              "--branch-point", "2", "--window", "6", "--horizons", "6",
                              "--device", "cpu", "--fused", "--fused-shards", "2",
                              "--chunk-mb", "8", "--replay-mode", "cycle", "--cycle-len", "3",
                              "--score-names", "abs_m,abs_g", "--ratios", "20", "--optimizer", "adamw",
                              "--fold", "off", "--dual-lr", "1", "--trace-dtype", "fp32",
                              "--replay-dtype", "fp32", "--norm-dtype", "fp32",
                              "--selection-semantics", "balanced-histogram",
                              "--dense-cache", str(r / "replay_cache"),
                              "--export-endpoints", str(r / "endpoints"), "--out", str(r / "replay.json")]))
    native = r / "trace/step_000008_state.pt"
    for name in ("native", "native_repeat"):
        result.append((name, eval_command(a, name, native, True)))
    for arm in ARMS:
        result.append((arm, eval_command(a, arm, r / "endpoints" / arm / "trace/step_000008_state.pt")))
    result.append(("existing_output", eval_command(a, "existing_output", native, True,
                                                  r / "eval/existing_output")))
    for name in ("concurrent", "serial"):
        flags = common(a, name) + sga_flags()
        if name == "serial":
            flags += ["--sga-backend-schedule", "serial", "--sga-backend-join", "eager"]
        result.append((name, launch(a, name, flags, True)))
    return result


def environment(a):
    env = dict(os.environ)
    r = a.output_root
    env.update(PYTHONPATH=os.pathsep.join(map(str, (a.sga_root, a.megatron_root))),
               MEGATRON_SGA_DIR=str(a.megatron_root), PYTHONUNBUFFERED="1",
               PYTHONPYCACHEPREFIX=str(r / "runtime_cache/pycache"),
               HF_HOME=str(r / "runtime_cache/hf"), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TRITON_CACHE_DIR=str(r / "runtime_cache/triton"),
               TORCH_EXTENSIONS_DIR=str(r / "runtime_cache/extensions"),
               XDG_CACHE_HOME=str(r / "runtime_cache/xdg"), TOKENIZERS_PARALLELISM="false",
               SGA_REPLAY_EXPORT_SPEC=str(r / "export_spec.json"),
               OMP_NUM_THREADS="1", CUDA_DEVICE_MAX_CONNECTIONS="1")
    for key in ("SGA_REPLAY_EXPORT_DIR", "SGA_PORT_LOCAL_GPUS"):
        env.pop(key, None)
    return env


def gpu_empty():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    rows = list(csv.reader(output.splitlines()))
    require(len(rows) == 8, "expected exactly eight readable GPUs")
    require({int(row[0]) for row in rows} == set(range(8)), "GPU indices incomplete")
    require(all(int(row[1]) == 0 and int(row[2]) == 0 for row in rows), "GPUs not empty")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True)
    require(not apps.strip(), "compute applications present")


def execute(a, name, cmd, env, negative=False):
    if name != "replay":
        gpu_empty()
    started = time.monotonic()
    log = a.output_root / "logs" / (name + ".log")
    stage_env = dict(env)
    if name == "replay":
        stage_env["CUDA_VISIBLE_DEVICES"] = ""
    with log.open("x") as handle:
        proc = subprocess.Popen(cmd, env=stage_env, cwd=a.sga_root, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=a.stage_timeout)
        except BaseException:
            import signal
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
    dump(a.output_root / "evidence" / (name + "_process.json"),
         {"argv": cmd, "rc": rc, "observed_wall_s": time.monotonic() - started})
    if negative:
        require(rc != 0 and "eval output must be a new directory" in log.read_text(),
                "existing eval directory was not safely rejected")
        require(not list((a.output_root / "eval/existing_output").iterdir()),
                "negative output was mutated")
    else:
        require(rc == 0, name + " failed; see " + str(log))
    # Process-group teardown must finish before another GPU job is considered.
    if name != "replay":
        deadline = time.monotonic() + 120
        while True:
            try:
                gpu_empty()
                break
            except (RuntimeError, subprocess.SubprocessError):
                require(time.monotonic() < deadline, "GPU teardown did not drain")
                time.sleep(2)


def prepare_replay(a):
    import torch
    sys.path[:0] = [str(a.sga_root), str(a.megatron_root)]
    from sga.replay.export import layout_fingerprint
    catalog_file = torch.load(a.output_root / "trace/catalog.pt", weights_only=False, map_location="cpu")
    cat = catalog_file["catalog"]
    require(catalog_file.get("g_dtype") == "fp32", "capture dtype mismatch")
    for step in range(BRANCH, ENDPOINT):
        require((a.output_root / "trace" / f"step_{step:06d}_g.pt").is_file(), "trace gradient gap")
    native = torch.load(a.output_root / "trace/step_000008_state.pt", weights_only=False,
                        map_location="cpu", mmap=True)
    require(native["meta"]["step"] == ENDPOINT, "native state phase mismatch")
    names = list(cat)
    dump(a.output_root / "export_spec.json", {
        "schema": "sga-replay-export-spec-v1", "branch_point": BRANCH,
        "window": WINDOW, "horizons": [WINDOW], "cycle_lens": [3],
        "selection_semantics": "balanced-histogram", "trace_dtype": "fp32",
        "replay_dtype": "fp32", "norm_dtype": "fp32", "score_names": ["abs_m", "abs_g"],
        "ratios": [20.0], "optimizers": ["adamw"], "folds": [False], "dual_lrs": ["1"],
        "parameter_count": len(names),
        "parameter_numel": sum(math.prod(cat[n]["shape"]) for n in names),
        "catalog_layout_sha256": layout_fingerprint(names, cat),
        "allowed_output_root": str(a.output_root / "endpoints")})
    # A fresh scaffold view pins the tracker without editing the source checkpoint.
    source = a.output_root / "checkpoints/capture" / f"iter_{CHECKPOINT:07d}"
    require(source.is_dir(), "same-phase checkpoint missing")
    scaffold = a.output_root / "checkpoints/scaffold"
    scaffold.mkdir()
    (scaffold / source.name).symlink_to(source, target_is_directory=True)
    (scaffold / "latest_checkpointed_iteration.txt").write_text(str(CHECKPOINT))


def worker():
    evidence, target = Path(sys.argv[2]), sys.argv[3]
    sys.argv = [target] + sys.argv[4:]
    from sga.engine import SGAEngine
    original = SGAEngine.optimizer_step
    evidence.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["RANK"])

    def observed(engine, optimizer, models, iteration):
        full = bool(engine._step_full)
        boundary = engine._cycle.reselect_boundary(iteration)
        result = original(engine, optimizer, models, iteration)
        row = {"iteration": iteration, "phase": "reselection" if boundary else "full" if full else "sparse",
               "success": bool(result[0]), "grad_norm": float(result[1]),
               "buckets": len(engine._bucket_states), "records": len(engine._records or []),
               "optimizer_overlap_steps": engine.optimizer_overlap_steps,
               "schedule": engine.backend.resolved_schedule,
               "scaler_absent": engine._mp_opt.grad_scaler is None,
               "peak_allocated_bytes": __import__("torch").cuda.max_memory_allocated()}
        with (evidence / f"rank_{rank}.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        return result

    SGAEngine.optimizer_step = observed
    runpy.run_path(target, run_name="__main__")


def audit(a):
    r = a.output_root
    evaluations = []
    for name in ("native", "native_repeat") + ARMS:
        root = r / "eval" / name
        require((root / "DONE").is_file() and not (root / "FAILED").exists(), "eval incomplete")
        result = json.loads((root / "result.json").read_text())
        rows = list(csv.DictReader((root / "val_iterations.tsv").open(), delimiter="\t"))
        require(result["eval_iterations"] == len(rows) == 10 and result["eval_sequences"] == 80,
                "fixed validation denominator mismatch")
        require(result["training_steps"] == 0 and result["audit"]["checkpoint_save_disabled"],
                "validation trained or saved")
        require(result["trace_step"] == ENDPOINT and result["iteration"] == CHECKPOINT,
                "endpoint phase mismatch")
        require(math.isfinite(result["lm_loss"]), "nonfinite eval loss")
        require(result["audit"]["after_injection"]["verified_parameters"] == result["model_key_count"],
                "injection coverage incomplete")
        evaluations.append((result, rows))
    sample_chains = {item[0]["validation_samples_sha256"] for item in evaluations}
    require(len(sample_chains) == 1 and re.fullmatch(r"[0-9a-f]{64}", next(iter(sample_chains))),
            "validation sample chain mismatch")
    for _, rows in evaluations[1:]:
        require([(x["sample_digest"], x["loss_count"]) for x in rows] ==
                [(x["sample_digest"], x["loss_count"]) for x in evaluations[0][1]], "sample/token rows differ")
    require(evaluations[0][0]["audit"]["after_injection"]["template_match_asserted"], "native phase oracle absent")
    require([x["lm_loss"] for x in evaluations[0][1]] == [x["lm_loss"] for x in evaluations[1][1]],
            "native repeated validation differs")
    require({p.name for p in (r / "endpoints").iterdir() if p.is_dir()} == set(ARMS),
            "unexpected endpoint set")
    import torch
    for arm in ARMS:
        endpoint = r / "endpoints" / arm
        require((endpoint / "DONE").is_file(), "endpoint incomplete")
        exported = json.loads((endpoint / "result.json").read_text())
        require(exported, "endpoint result missing")
        state = torch.load(endpoint / "trace/step_000008_state.pt", weights_only=False,
                           map_location="cpu", mmap=True)
        require(state["meta"]["step"] == ENDPOINT and bool(state["payload"]["w"]), "export phase/weights missing")
        require(all(t.dtype == torch.float32 and bool(torch.isfinite(t).all())
                    for t in state["payload"]["w"].values()), "export weights invalid")
    arms = {}
    for arm in ("concurrent", "serial"):
        arms[arm] = []
        for rank in range(8):
            rows = [json.loads(line) for line in (r / "evidence" / arm / f"rank_{rank}.jsonl").read_text().splitlines()]
            require([x["iteration"] for x in rows] == list(range(1, 11)), "training update coverage incomplete")
            require([x["phase"] for x in rows] == ["full", "full", "reselection", "sparse", "sparse",
                                                    "reselection", "sparse", "sparse", "reselection", "sparse"],
                    "training phase calendar mismatch")
            require(all(x["success"] and x["buckets"] >= 1 and x["records"] > 1 and
                        x["scaler_absent"] and math.isfinite(x["grad_norm"]) for x in rows), "invalid geometry/update")
            require(all(x["schedule"] == arm for x in rows), "resolved schedule mismatch")
            require((rows[-1]["optimizer_overlap_steps"] > 0) if arm == "concurrent" else
                    rows[-1]["optimizer_overlap_steps"] == 0, "optimizer overlap counter mismatch")
            arms[arm].append(rows)
    differences = []
    for rank in range(8):
        for left, right in zip(arms["concurrent"][rank], arms["serial"][rank]):
            x, y = left["grad_norm"], right["grad_norm"]
            require(math.isclose(x, y, abs_tol=1e-4, rel_tol=1e-3), "grad_norm tolerance exceeded")
            differences.append(abs(x-y))
    losses = {}
    for arm in arms:
        text = (r / "logs" / (arm + ".log")).read_text()
        losses[arm] = [float(x) for x in re.findall(r"lm loss:\s*([0-9.eE+\-]+)", text)]
        require(len(losses[arm]) == 10 and all(map(math.isfinite, losses[arm])), "loss coverage incomplete")
    for x, y in zip(losses["concurrent"], losses["serial"]):
        require(math.isclose(x, y, abs_tol=1e-3, rel_tol=1e-4), "loss tolerance exceeded")
    return {"status": "PASS", "phase": "state@8=checkpoint7; replay gradients2..7",
            "eval_iterations_per_arm": 10, "cpu_replay_shards": 2,
            "max_grad_norm_abs_difference": max(differences),
            "max_loss_abs_difference": max(abs(x-y) for x,y in zip(*losses.values())),
            "training_evidence": arms, "performance_claim": False}


def parameter_tests(a, plan):
    require(len(plan) == 9, "stage count mismatch")
    for name, cmd in plan:
        if name == "replay":
            require(cmd[cmd.index("--fused-shards")+1] == "2" and cmd[cmd.index("--device")+1] == "cpu",
                    "CPU replay geometry mismatch")
            continue
        require("--overlap-grad-reduce" not in cmd and "--ddp-bucket-size" not in cmd,
                "native flat geometry must not be overridden")
        require("--bf16" in cmd and "--loss-scale" not in cmd, "BF16/scaler contract mismatch")
        require(cmd[cmd.index("--data-cache-path")+1].startswith(str(a.output_root) + "/"), "cache escapes root")
        if "--sga-eval-output" in cmd:
            dest = Path(cmd[cmd.index("--sga-eval-output")+1])
            require(not dest.exists(), "eval output pre-created")
            require(cmd[cmd.index("--eval-iters")+1] == "10", "validation budget changed")
    sys.path[:0] = [str(a.sga_root), str(a.megatron_root)]
    from sga.config.arguments import add_sga_args
    p = add_sga_args(argparse.ArgumentParser())
    for _, cmd in plan:
        flags = []
        for i, value in enumerate(cmd):
            if value.startswith("--sga-"):
                flags.extend([value, cmd[i+1]])
        ns = p.parse_args(flags)
        require(ns.sga_backend_schedule == ("serial" if "serial" == _ else "concurrent"), "schedule default changed")
    from megatron.training.arguments import add_megatron_arguments, validate_args
    full_parser = add_sga_args(add_megatron_arguments(argparse.ArgumentParser(allow_abbrev=False)))
    for name, cmd in plan:
        if name == "replay":
            continue
        start = cmd.index("--num-layers")
        parsed = full_parser.parse_args(cmd[start:])
        parsed.rank, parsed.world_size = 0, 8
        parsed._is_global_batch_size_explicitly_specified = True
        parsed = validate_args(parsed)
        require(not parsed.overlap_grad_reduce and parsed.ddp_bucket_size is None,
                "production native bucket geometry changed")
        require(parsed.rerun_mode == "disabled" and parsed.optimizer == "adam",
                "rerun must be disabled and optimizer must be AdamW-style adam")
        require(not parsed.ddp_average_in_collective and getattr(parsed, "decoupled_weight_decay", True),
                "SUM collective/decoupled AdamW configuration mismatch")
        require(parsed.loss_scale is None and parsed.timing_log_level == 0, "overlap prerequisites changed")
        require(parsed.split == "99,1,0" and parsed.ckpt_format == "torch_dist" and parsed.seed == 1234,
                "data/checkpoint template mismatch")
        require(parsed.data_path == [str(a.data_prefix)] and parsed.tokenizer_model == str(a.tokenizer),
                "input template mismatch")
        if "--sga-eval-output" in cmd:
            require(parsed.eval_global_batch_size == 8 and parsed.eval_micro_batch_size == 1,
                    "explicit eval GBS8/MBS1 required")
            require(parsed.eval_iters == 10 and parsed.eval_iters * parsed.eval_global_batch_size == 80,
                    "validation sample denominator mismatch")
            require(parsed.skip_train and parsed.no_load_optim and parsed.bf16 and not parsed.fp16,
                    "eval-only BF16 contract mismatch")
            require(parsed.sga_eval_checkpoint_iteration == CHECKPOINT and
                    parsed.load == str(a.output_root / "checkpoints/scaffold"), "scaffold phase mismatch")
            require(parsed.tensor_model_parallel_size == parsed.pipeline_model_parallel_size ==
                    parsed.context_parallel_size == 1, "validation topology mismatch")
        if parsed.sga_enabled:
            from megatron.training import global_vars
            from megatron.core import rerun_state_machine as rerun
            from sga.runtime import _assert_args_compatible
            require(parsed.accumulate_allreduce_grads_in_fp32, "BF16 validation must enable FP32 accumulation")
            old_args = global_vars._GLOBAL_ARGS
            old_rerun = rerun._GLOBAL_RERUN_STATE_MACHINE
            try:
                global_vars._GLOBAL_ARGS = parsed
                rerun.destroy_rerun_state_machine()
                rerun.initialize_rerun_state_machine(mode=rerun.RerunMode(parsed.rerun_mode))
                _assert_args_compatible()
            finally:
                global_vars._GLOBAL_ARGS = old_args
                rerun.destroy_rerun_state_machine()
                rerun._GLOBAL_RERUN_STATE_MACHINE = old_rerun
    from sga import replay
    require(replay.parse_optimizer_set("adamw") == ["adamw"], "replay optimizer changed")
    require(replay.parse_fold_set("off") == [False], "replay fold changed")
    require(replay.parse_dual_lr_set("1", [3]) == ["1"], "replay dual-lr changed")
    return {"status": "PASS", "stages": len(plan), "gpu_started": False,
            "native_bucket_geometry": True, "same_phase_checkpoint": CHECKPOINT}


def cpu_action(a, action):
    """Keep framework import side effects out of the GPU-checking controller."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(map(str, (a.sga_root, a.megatron_root)))
    payload = {key: str(value) if isinstance(value, Path) else value
               for key, value in vars(a).items()}
    proc = subprocess.run(
        [str(a.python), str(Path(__file__).resolve()), "_cpu", action],
        input=json.dumps(payload), text=True, stdout=subprocess.PIPE,
        env=env, cwd=a.sga_root, timeout=a.stage_timeout, check=True)
    require("torch" not in sys.modules and "megatron" not in sys.modules,
            "controller imported a CUDA-capable framework")
    lines = proc.stdout.splitlines()
    marker = "LIBRARY_CPU_RESULT="
    require(bool(lines) and lines[-1].startswith(marker), "CPU action result missing")
    return json.loads(lines[-1][len(marker):])


def reuse_capture(a, plan):
    source = a.reuse_capture_root
    require(source.parent.resolve() == a.output_root.parent.resolve(), "reuse root escapes integration cache")
    old = json.loads((source / "manifest.json").read_text())
    require(old["mode"] == "run", "reuse requires a real capture")
    previous = dict(old["commands"])["capture"]
    expected = dict(plan)["capture"]
    require([x.replace(str(source), str(a.output_root)) for x in previous] == expected,
            "capture command changed; cannot reuse")
    evidence = json.loads((source / "evidence/capture_process.json").read_text())
    require(evidence["rc"] == 0 and evidence["argv"] == previous, "capture did not succeed")
    for relative in ("trace", "checkpoints/capture"):
        origin = source / relative
        require(origin.is_dir(), "capture artifact missing: " + relative)
        dest = a.output_root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(origin, target_is_directory=True)
    hashes = {}
    for origin in sorted((source / "trace").glob("*")):
        if origin.is_file():
            hashes[str(origin)] = hashlib.file_digest(origin.open("rb"), "sha256").hexdigest()
    dump(a.output_root / "evidence/capture_reuse.json", {
        "source_root": str(source), "source_manifest_sha256":
        hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "capture_process": evidence, "trace_sha256": hashes,
        "new_capture_launched": False})


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_cpu":
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU action requires hidden GPUs")
        values = json.loads(sys.stdin.read())
        for key in ("sga_root", "megatron_root", "tokenizer", "data_prefix", "output_root", "python"):
            values[key] = Path(values[key])
        if values.get("reuse_capture_root") is not None:
            values["reuse_capture_root"] = Path(values["reuse_capture_root"])
        a = argparse.Namespace(**values)
        action = sys.argv[2]
        if action == "parameters":
            result = parameter_tests(a, commands(a))
        elif action == "prepare":
            prepare_replay(a)
            result = {"status": "PASS"}
        elif action == "audit":
            result = audit(a)
        else:
            raise RuntimeError("unknown CPU action")
        print("LIBRARY_CPU_RESULT=" + json.dumps(result))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        worker()
        return
    a = parser().parse_args()
    check_paths(a)
    plan = commands(a)
    tests = cpu_action(a, "parameters")
    if a.mode == "self-test":
        print(json.dumps(tests, indent=2))
        return
    if a.mode == "run":
        require(os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"), "GPUs are hidden")
        require(all(os.environ.get(k, "0") == "0" for k in
                    ("CUDA_LAUNCH_BLOCKING", "TORCH_NCCL_BLOCKING_WAIT")), "blocking launch environment")
        gpu_empty()
    a.output_root.mkdir(parents=True, exist_ok=False)
    for directory in ("logs", "evidence", "eval", "runtime_cache"):
        (a.output_root / directory).mkdir()
    dump(a.output_root / "manifest.json", {"mode": a.mode, "commands": plan, "parameter_tests": tests,
         "environment": {k: v for k, v in environment(a).items() if k in
                         ("PYTHONPATH", "PYTHONPYCACHEPREFIX", "HF_HOME", "TRITON_CACHE_DIR",
                          "TORCH_EXTENSIONS_DIR", "SGA_REPLAY_EXPORT_SPEC")},
         "phase": {"branch": BRANCH, "window": WINDOW, "endpoint": ENDPOINT, "checkpoint": CHECKPOINT},
         "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    for name, cmd in plan:
        print(name + " " + shlex.join(cmd), flush=True)
    if a.mode != "run":
        print("DRY_RUN_PASS: commands rendered; no training or replay launched")
        return
    try:
        env = environment(a)
        if a.reuse_capture_root is not None:
            reuse_capture(a, plan)
        for name, cmd in plan:
            if name == "capture" and a.reuse_capture_root is not None:
                continue
            if name == "replay":
                cpu_action(a, "prepare")
            if name == "existing_output":
                (a.output_root / "eval/existing_output").mkdir()
            execute(a, name, cmd, env, negative=name == "existing_output")
        dump(a.output_root / "verdict.json", cpu_action(a, "audit"))
    except BaseException as exc:
        dump(a.output_root / "failure.json", {"status": "FAIL", "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
