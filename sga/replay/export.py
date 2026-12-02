# Copyright (c) 2026, SGA framework contributors.
"""Optional complete sparse-weight endpoint export for fused cycle replay.

Production exports require an explicit JSON specification covering the branch,
window, dtypes, candidate cycles, model layout, and allowed output root.
"""

import hashlib
import itertools
import json
import math
import os
import re
import tempfile
import time

import torch
import torch.distributed as dist

import sga.replay as R


EXPORT_SCHEMA = "sga-replay-endpoint-v1"
RESULT_SCHEMA = "sga-replay-endpoint-result-v1"
_ARM_RE = re.compile(r"[A-Za-z0-9_.=-]+")


def layout_fingerprint(names, catalog):
    """Stable identity of canonical parameter order and full model shapes."""
    layout = [[name, list(catalog[name]["shape"])] for name in names]
    blob = json.dumps(
        layout, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _numel(shape):
    return math.prod(int(dim) for dim in shape)


def _load_export_spec():
    path = os.environ.get("SGA_REPLAY_EXPORT_SPEC")
    if not path:
        raise ValueError(
            "endpoint export requires SGA_REPLAY_EXPORT_SPEC with an explicit "
            "branch/window/dtype/layout/output-root specification")
    path = os.path.abspath(path)
    with open(path, "rb") as handle:
        raw = handle.read()
    spec = json.loads(raw.decode("utf-8"))
    if not isinstance(spec, dict) or spec.get("schema") != "sga-replay-export-spec-v1":
        raise ValueError("invalid endpoint export specification schema")
    return path, hashlib.sha256(raw).hexdigest(), spec


def make_export_request(export_dir, *, cfg, ctx, window_steps, eff_horizons):
    """Validate and serialize one explicitly specified production request.

    This runs before dense-cache population so an unsupported request cannot
    launch an expensive replay and fail only at its endpoint.
    """
    spec_path, spec_sha256, spec = _load_export_spec()
    problems = []
    branch = int(cfg["t0"])
    window = int(cfg["window"])
    expected_steps = list(range(branch, branch + window))
    if spec.get("branch_point") != branch:
        problems.append(f"branch point does not match spec: {branch}")
    if spec.get("window") != window or len(window_steps) != window:
        problems.append(f"window does not match spec: {window}/{len(window_steps)}")
    if window_steps != expected_steps:
        problems.append(
            f"window must be contiguous {expected_steps[0]}..{expected_steps[-1]}")
    if (cfg["horizons"] != [window] or eff_horizons != [window]
            or spec.get("horizons") != [window]):
        problems.append(
            f"endpoint horizon must equal window {window}: "
            f"{cfg['horizons']!r}/{eff_horizons!r}/{spec.get('horizons')!r}")
    if cfg["selection_semantics"] != spec.get("selection_semantics"):
        problems.append("selection semantics do not match spec")
    if cfg["selection_semantics"] not in {"balanced-histogram", "topk"}:
        problems.append(f"unsupported selection semantics {cfg['selection_semantics']}")
    for key in ("trace_dtype", "replay_dtype"):
        if cfg[key] != spec.get(key):
            problems.append(f"{key} does not match spec: {cfg[key]}")
    if cfg["trace_dtype"] not in {"fp32", "bf16"}:
        problems.append(f"unsupported trace dtype {cfg['trace_dtype']}")
    if cfg["replay_dtype"] not in {"fp32", "fp64"}:
        problems.append(f"unsupported replay dtype {cfg['replay_dtype']}")
    norm_dtype = "fp32" if cfg["norm_fp32"] else "fp64"
    if norm_dtype != spec.get("norm_dtype", "fp32"):
        problems.append(f"norm dtype does not match spec: {norm_dtype}")
    if (not cfg["score_names"]
            or not set(cfg["score_names"]).issubset(R.all_score_names())):
        problems.append(f"unsupported score set {cfg['score_names']}")
    if (not cfg["ratios"] or any(
            not math.isfinite(float(r)) or not 0 < float(r) <= 100
            for r in cfg["ratios"])):
        problems.append(f"ratios must be finite and in (0,100]: {cfg['ratios']}")
    try:
        R.parse_optimizer_set(",".join(cfg["optimizers"]))
        if not cfg["folds"] or any(type(f) is not bool for f in cfg["folds"]):
            raise ValueError("folds must be a non-empty boolean list")
        R.parse_dual_lr_set(",".join(cfg["dual_lrs"]), cfg["cycle_lens"])
    except ValueError as exc:
        problems.append(str(exc))
    # Omitted allowlists impose no extra experiment-specific restrictions.
    for key in ("score_names", "ratios", "optimizers", "folds", "dual_lrs"):
        if key not in spec:
            continue
        allowed = spec[key]
        if not isinstance(allowed, list) or not allowed:
            problems.append(f"spec {key} must be a non-empty allowlist")
        elif any(value not in allowed for value in cfg[key]):
            problems.append(f"{key} {cfg[key]} is not covered by spec {allowed}")
    allowed_cycles = {int(cycle) for cycle in spec.get("cycle_lens", [])}
    if (not allowed_cycles or not cfg["cycle_lens"]
            or not set(cfg["cycle_lens"]).issubset(allowed_cycles)):
        problems.append(
            f"cycle set {cfg['cycle_lens']} is not covered by {sorted(allowed_cycles)}")

    names, catalog = ctx["names"], ctx["catalog"]
    layout_sha256 = layout_fingerprint(names, catalog)
    total_numel = sum(_numel(catalog[name]["shape"]) for name in names)
    if len(names) != spec.get("parameter_count"):
        problems.append(
            f"parameter count does not match spec: {len(names)} != "
            f"{spec.get('parameter_count')}")
    if total_numel != spec.get("parameter_numel"):
        problems.append(
            f"parameter numel does not match spec: {total_numel} != "
            f"{spec.get('parameter_numel')}")
    if layout_sha256 != spec.get("catalog_layout_sha256"):
        problems.append(
            f"canonical names/shapes fingerprint mismatch: {layout_sha256}")
    bad_dtypes = {
        name: catalog[name].get("dtype") for name in names
        if catalog[name].get("dtype") != "torch.float32"
    }
    if bad_dtypes:
        problems.append(f"canonical main params must be fp32: {bad_dtypes}")
    if ctx["N"] != total_numel:
        problems.append(
            f"catalog N mismatch: ctx={ctx['N']} shapes={total_numel}")

    root = os.path.realpath(os.path.abspath(export_dir))
    allowed_root_value = spec.get("allowed_output_root")
    if not isinstance(allowed_root_value, str) or not os.path.isabs(allowed_root_value):
        problems.append("spec allowed_output_root must be an absolute path")
        allowed_root = None
    else:
        allowed_root = os.path.realpath(allowed_root_value)
        try:
            inside = os.path.commonpath([root, allowed_root]) == allowed_root
        except ValueError:
            inside = False
        if not inside:
            problems.append(
                f"export root {root} is outside allowed output root {allowed_root}")
    if os.path.lexists(root) and not os.path.isdir(root):
        problems.append(f"endpoint export root is not a directory: {root}")
    if not problems:
        arms = set()
        for config in itertools.product(
                cfg["score_names"], cfg["ratios"], cfg["cycle_lens"],
                cfg["optimizers"], cfg["folds"], cfg["dual_lrs"]):
            arm = endpoint_arm(config)
            if arm in arms:
                problems.append(f"endpoint arm collision: {arm}")
            arms.add(arm)
            if os.path.lexists(os.path.join(root, arm)):
                problems.append(f"destination already exists: {os.path.join(root, arm)}")
    if problems:
        raise ValueError("endpoint export request rejected: " + "; ".join(problems))

    trace_step = window_steps[-1] + 1
    return {
        "root": root,
        "trace_step": trace_step,
        "horizon": window,
        "layout": {
            "names": len(names),
            "numel": total_numel,
            "catalog_layout_sha256": layout_sha256,
            "parameter_storage": "canonical-full-shape-fp32-main-param",
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
        },
        "provenance": {
            "trace_dir": cfg["trace_dir"],
            "branch_state": ctx["state_files"][cfg["t0"]],
            "branch_point": cfg["t0"],
            "window_first_step": window_steps[0],
            "window_last_step": window_steps[-1],
            "window_len": len(window_steps),
            "dense_cache": cfg["dense_cache"],
            "replay_semantic_version": R.REPLAY_SEMANTIC_VERSION,
            "export_spec_path": spec_path,
            "export_spec_sha256": spec_sha256,
            "export_spec": spec,
            "allowed_output_root": allowed_root,
        },
    }


def endpoint_arm(config):
    """Keep legacy default names; encode nondefault axes without ambiguity."""
    score, ratio, cycle, optimizer, fold, dual_lr = config
    arm = f"{score}_r{float(ratio):g}_T{cycle}"
    if optimizer != "adamw" or fold or str(dual_lr) != "1":
        # Hex preserves token spelling (including '/' and exponent signs)
        # without path separators or collisions between distinct tokens.
        token = str(dual_lr).encode("utf-8").hex()
        arm += f"_opt={optimizer}_fold={int(fold)}_dlhex={token}"
    if _ARM_RE.fullmatch(arm) is None:
        raise ValueError(f"unsafe endpoint arm name: {arm!r}")
    return arm


def _atomic_write_text(path, text):
    fd, tmp = tempfile.mkstemp(
        prefix="." + os.path.basename(path) + ".tmp.", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _validate_saved_state(path, names, catalog, trace_step):
    """Smoke the exact mmap consumer contract before publishing the file."""
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if state.get("trace_step") != trace_step:
        raise ValueError("serialized endpoint trace_step mismatch")
    if state.get("meta", {}).get("step") != trace_step:
        raise ValueError("serialized endpoint meta.step mismatch")
    payload = state.get("payload")
    if not isinstance(payload, dict) or set(payload) != {"w"}:
        raise ValueError("serialized endpoint payload must contain only w")
    weights = payload["w"]
    if set(weights) != set(names):
        raise ValueError("serialized endpoint canonical key set mismatch")
    for name in names:
        tensor = weights[name]
        if tensor.dtype != torch.float32:
            raise ValueError(f"serialized endpoint {name} is not fp32")
        if tuple(tensor.shape) != tuple(catalog[name]["shape"]):
            raise ValueError(f"serialized endpoint {name} shape mismatch")
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"serialized endpoint {name} has non-finite fp32 values")


def _publish_endpoint(root, arm, state, result, names, catalog, trace_step):
    """Atomically publish state and result, with DONE strictly last."""
    os.makedirs(root, exist_ok=True)
    arm_dir = os.path.join(root, arm)
    trace_dir = os.path.join(arm_dir, "trace")
    os.mkdir(arm_dir)
    os.mkdir(trace_dir)
    state_path = os.path.join(trace_dir, f"step_{trace_step:06d}_state.pt")
    result_path = os.path.join(arm_dir, "result.json")
    done_path = os.path.join(arm_dir, "DONE")
    tmp_state = None
    state_published = False
    timing = dict(result.get("timing", {}))
    try:
        fd, tmp_state = tempfile.mkstemp(
            prefix=".endpoint.", suffix=".tmp", dir=trace_dir)
        started = time.perf_counter()
        with os.fdopen(fd, "wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        timing["serialize_and_fsync_s"] = time.perf_counter() - started
        started = time.perf_counter()
        _validate_saved_state(tmp_state, names, catalog, trace_step)
        timing["reload_validate_s"] = time.perf_counter() - started
        state_bytes = os.path.getsize(tmp_state)
        started = time.perf_counter()
        state_sha256 = _file_sha256(tmp_state)
        timing["sha256_s"] = time.perf_counter() - started
        timing["sha256_bytes_per_s"] = (
            state_bytes / timing["sha256_s"] if timing["sha256_s"] > 0 else None)
        started = time.perf_counter()
        os.replace(tmp_state, state_path)
        timing["state_publish_s"] = time.perf_counter() - started
        tmp_state = None
        state_published = True
        result = dict(
            result,
            schema=RESULT_SCHEMA,
            complete=True,
            state_file=state_path,
            state_bytes=state_bytes,
            state_sha256=state_sha256,
            timing=timing,
        )
        _atomic_write_text(
            result_path,
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        _atomic_write_text(done_path, "DONE\n")
        return result
    except BaseException:
        for path in (done_path, result_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        if state_published:
            try:
                os.unlink(state_path)
            except FileNotFoundError:
                pass
        if tmp_state is not None:
            try:
                os.unlink(tmp_state)
            except FileNotFoundError:
                pass
        raise


def _config_record(config, cfg, window_len, distortion):
    score, ratio, cycle, optimizer, fold, dual_lr = config
    return {
        "score": score,
        "ratio": float(ratio),
        "cycle_len": int(cycle),
        "optimizer": optimizer,
        "fold": bool(fold),
        "dual_lr": str(dual_lr),
        "dual_lr_scale": R.resolve_dual_lr_token(dual_lr, cycle),
        "t0": int(cfg["t0"]),
        "window": int(window_len),
        "horizons": list(cfg["horizons"]),
        "selection_semantics": cfg["selection_semantics"],
        "replay_dtype": cfg["replay_dtype"],
        "trace_dtype": cfg["trace_dtype"],
        "norm_dtype": "fp32" if cfg["norm_fp32"] else "fp64",
        "chunk_mb": int(cfg["chunk_mb"]),
        "g_residency": bool(cfg.get("g_residency")),
        "dev_reduce": bool(cfg.get("dev_reduce")),
        "seed": int(cfg["seed"]),
        "distortion": distortion,
    }


def _collective_local(comms, phase, callback):
    """Coordinate catchable local errors before any rank enters the next phase."""
    error = None
    result = None
    try:
        result = callback()
    except BaseException as exc:
        error = exc
    if not comms.vote_unanimous(error is None):
        if error is not None:
            raise error
        raise RuntimeError(f"endpoint export {phase} failed on another rank")
    return result


def _gather_weights(comms, local):
    """Gather CPU payloads with allocation votes between collectives.

    Transport errors still belong to the launcher's process-group teardown;
    votes cover local preparation/allocation failures, not dead processes.
    """
    if not comms.distributed:
        return [local]

    def sizes():
        n = torch.tensor([local.numel()], dtype=torch.int64)
        ns = [torch.zeros(1, dtype=torch.int64) for _ in range(comms.world)]
        return n, ns

    n, ns = _collective_local(comms, "gather size allocation", sizes)
    dist.all_gather(ns, n)

    def buffers():
        size = max(int(value.item()) for value in ns)
        buffer = torch.zeros(size, dtype=local.dtype)
        buffer[:local.numel()] = local
        parts = [torch.zeros(size, dtype=local.dtype) for _ in range(comms.world)]
        return buffer, parts

    buffer, parts = _collective_local(comms, "gather buffer allocation", buffers)
    dist.all_gather(parts, buffer)
    return _collective_local(
        comms, "gather unpadding",
        lambda: [part[:int(size.item())] for part, size in zip(parts, ns)])


def _local_weights(config, states, sp, names, catalog, offsets, root,
                   rank0, replay_dtype):
    arm = endpoint_arm(config)
    if rank0 and os.path.lexists(os.path.join(root, arm)):
        raise ValueError(f"destination already exists: {os.path.join(root, arm)}")
    entries = {entry["name"]: entry for entry in sp.entries}
    state = states.get(config)
    if not isinstance(state, dict) or set(state) != set(entries):
        raise ValueError("local canonical state key coverage mismatch")
    weights = {}
    for name in names:
        begin = max(offsets[name], sp.lo)
        end = min(offsets[name] + _numel(catalog[name]["shape"]), sp.hi)
        expected_n = max(0, end - begin)
        entry = entries.get(name)
        if not expected_n:
            if entry is not None:
                raise ValueError(f"unexpected out-of-shard state for {name}")
            continue
        if (entry is None or int(entry["p_off"]) != begin - offsets[name]
                or int(entry["n"]) != expected_n):
            raise ValueError(f"shard layout mismatch for {name}")
        tensor = state[name].get("ws")
        if (not torch.is_tensor(tensor) or tensor.dtype != replay_dtype
                or tensor.numel() != expected_n):
            raise ValueError(f"dtype/numel mismatch for {name}; expected {replay_dtype}")
        tensor = tensor.reshape(-1)
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"non-finite ws for {name}")
        weights[name] = tensor
    return arm, weights


def _assemble_parameter(parts, name, catalog, offsets, bounds, dtype, rank0):
    for rank, part in enumerate(parts):
        lo, hi = bounds[rank]
        begin = max(offsets[name], lo)
        end = min(offsets[name] + _numel(catalog[name]["shape"]), hi)
        expected_n = max(0, end - begin)
        if part.numel() != expected_n or part.dtype != dtype:
            raise ValueError(f"gathered shard {rank} layout mismatch for {name}")
    if not rank0:
        return None
    whole = parts[0] if len(parts) == 1 else torch.cat(parts)
    if whole.numel() != _numel(catalog[name]["shape"]):
        raise ValueError(f"incomplete gathered parameter {name}")
    value = whole.float().reshape(catalog[name]["shape"])
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"non-finite fp32 endpoint for {name}")
    return value


def export_group_endpoints(group, states, *, sp, names, catalog, bounds,
                           comms, cfg, window_len, num_at, den_at,
                           branch_meta):
    """Gather and publish every config's final sparse ``ws`` collectively.

    Every rank executes the same catalog-order gather sequence. Rank 0 is the
    sole writer; a final unanimous vote propagates publication failure before
    any rank releases its states or advances to another config group.
    """
    def prepare_layout():
        request = cfg["export"]
        horizon = int(request.get("horizon", window_len))
        if horizon != window_len:
            raise ValueError(
                f"endpoint export requires the final horizon {window_len}, "
                f"got {horizon}")
        dtype = R.resolve_replay_dtype(cfg.get("replay_dtype", "fp32"))
        offsets = {}
        total = 0
        for name in names:
            offsets[name] = total
            total += _numel(catalog[name]["shape"])
        return request, int(request["trace_step"]), horizon, dtype, offsets, total

    request, trace_step, horizon, replay_torch_dtype, offsets, total = (
        _collective_local(comms, "layout validation", prepare_layout))
    root = request["root"]
    rank0 = comms.global_rank == 0
    for config in group:
        preflight_started = time.perf_counter()
        arm, local_weights = _collective_local(
            comms, "preflight",
            lambda: _local_weights(config, states, sp, names, catalog, offsets,
                                   root, rank0, replay_torch_dtype))
        preflight_s = time.perf_counter() - preflight_started

        gather_started = time.perf_counter()
        weights = {}
        for name in names:
            def prepare_local():
                local = local_weights.get(name)
                return (torch.empty(0, dtype=replay_torch_dtype) if local is None
                        else local.detach().cpu())

            local = _collective_local(comms, f"CPU transfer for {name}", prepare_local)
            parts = _gather_weights(comms, local)
            def assemble():
                value = _assemble_parameter(parts, name, catalog, offsets, bounds,
                                            replay_torch_dtype, rank0)
                if rank0:
                    weights[name] = value

            _collective_local(comms, f"assembly for {name}", assemble)
            del parts, local
        gather_s = time.perf_counter() - gather_started

        publish_error = None
        if rank0:
            try:
                opt = config[3]
                num = num_at[config].get(horizon)
                den = den_at[opt].get(horizon)
                if num is None or den is None:
                    raise ValueError(
                        f"final horizon {horizon} has no completed distortion")
                distortion = num / den if den > 0 else None
                record = _config_record(config, cfg, window_len, distortion)
                provenance = dict(
                    request["provenance"],
                    export_rank=0,
                    gather_protocol="catalog-order-gloo-all-gather",
                    fused_shards=comms.world,
                )
                meta = {
                    "step": trace_step,
                    "trace_step": trace_step,
                    "branch_point": int(cfg["t0"]),
                    "window_len": int(window_len),
                    "state_absent": bool(branch_meta.get("state_absent", False)),
                }
                state = {
                    "schema": EXPORT_SCHEMA,
                    "trace_step": trace_step,
                    "arm": arm,
                    "config": record,
                    "catalog": catalog,
                    "layout": request["layout"],
                    "provenance": provenance,
                    "meta": meta,
                    "payload": {"w": weights},
                }
                result = {
                    "arm": arm,
                    "trace_step": trace_step,
                    "config": record,
                    "catalog_layout_sha256":
                        request["layout"]["catalog_layout_sha256"],
                    "layout": request["layout"],
                    "provenance": provenance,
                    "parameter_count": len(names),
                    "parameter_numel": total,
                    "timing": {
                        "preflight_s": preflight_s,
                        "collective_gather_s": gather_s,
                    },
                }
                published = _publish_endpoint(
                    root, arm, state, result, names, catalog, trace_step)
                print(
                    f"[fused-export] {arm} trace_step={trace_step} "
                    f"params={len(names)} bytes={published['state_bytes']} "
                    f"sha256={published['state_sha256']} "
                    f"path={published['state_file']}", flush=True)
            except BaseException as exc:
                publish_error = exc
        if not comms.vote_unanimous(publish_error is None):
            if publish_error is not None:
                raise publish_error
            raise RuntimeError(f"endpoint export failed on rank 0 for {arm}")
        weights.clear()
