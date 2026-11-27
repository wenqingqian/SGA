#!/usr/bin/env python3
"""CPU tests for optional fused-replay sparse endpoint export."""

import datetime
import hashlib
import io
import itertools
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sga import replay as soa
from sga import replay_export
from sga import replay_fused
from sga.plugins import scores
from sga.replay_fused import Comms
from test_replay_cycle import BASE_META, reference_cycle


T0 = 900
WINDOW = 6
NAMES = ["encoder.weight", "decoder.bias"]
SHAPES = [[2, 3], [4]]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _make_trace(root):
    root = Path(root)
    rng = torch.Generator().manual_seed(8080)
    catalog = {
        name: {"shape": shape, "dtype": "torch.float32", "param_group": 0}
        for name, shape in zip(NAMES, SHAPES)
    }
    torch.save({"catalog": catalog, "g_dtype": "fp32"}, root / "catalog.pt")
    w0 = {
        name: torch.randn(shape, generator=rng)
        for name, shape in zip(NAMES, SHAPES)
    }
    m0 = {
        name: torch.randn(shape, generator=rng) * 0.1
        for name, shape in zip(NAMES, SHAPES)
    }
    v0 = {
        name: torch.rand(shape, generator=rng) * 0.01 + 1e-4
        for name, shape in zip(NAMES, SHAPES)
    }
    g0 = {
        name: torch.randn(shape, generator=rng) * 0.2
        for name, shape in zip(NAMES, SHAPES)
    }
    torch.save({
        "meta": dict(BASE_META, step=T0),
        "payload": {"w": w0, "m": m0, "v": v0, "g": g0},
    }, root / f"step_{T0:06d}_state.pt")

    logged = []
    grad_norms = []
    lrs = []
    clip = 0.2
    for step_index in range(WINDOW):
        step = T0 + step_index
        pre = {
            name: torch.randn(shape, generator=rng) * 0.5
            for name, shape in zip(NAMES, SHAPES)
        }
        norm = sum(float((tensor ** 2).sum()) for tensor in pre.values()) ** 0.5
        coef = min(1.0, clip / (norm + 1.0e-6))
        payload = {name: tensor * coef for name, tensor in pre.items()}
        lr = 5e-5 * (1.0 + step_index * 0.01)
        torch.save({
            "meta": dict(BASE_META, step=step, lr=[lr], grad_norm=norm,
                         clip_grad=clip),
            "payload": payload,
        }, root / f"step_{step:06d}_g.pt")
        logged.append(torch.cat([payload[name].reshape(-1) for name in NAMES]))
        grad_norms.append(norm)
        lrs.append(lr)
    return {
        "w0": torch.cat([w0[name].reshape(-1) for name in NAMES]),
        "m0": torch.cat([m0[name].reshape(-1) for name in NAMES]),
        "v0": torch.cat([v0[name].reshape(-1) for name in NAMES]),
        "g0": torch.cat([g0[name].reshape(-1) for name in NAMES]),
        "logged": logged,
        "grad_norms": grad_norms,
        "lrs": lrs,
        "clip": clip,
    }


def _args(trace, cache, *, ratios="20,40,60", max_configs="2"):
    return [
        "--trace-dir", str(trace), "--branch-point", str(T0),
        "--window", str(WINDOW), "--horizons", str(WINDOW),
        "--ratios", ratios, "--score-names", "abs_g",
        "--replay-mode", "cycle", "--cycle-len", "2",
        "--selection-semantics", "topk", "--dense-cache", str(cache),
        "--device", "cpu", "--chunk-mb", "1", "--fused-shards", "1",
        "--fused-max-configs", max_configs,
    ]


def _run(argv):
    with redirect_stdout(io.StringIO()):
        return soa.main(argv)


def _test_request(export_dir, trace):
    layout_sha = replay_export.layout_fingerprint(
        NAMES, torch.load(Path(trace) / "catalog.pt", weights_only=False)["catalog"])
    return {
        "root": str(export_dir),
        "trace_step": T0 + WINDOW,
        "horizon": WINDOW,
        "layout": {
            "names": len(NAMES),
            "numel": 10,
            "catalog_layout_sha256": layout_sha,
            "parameter_storage": "canonical-full-shape-fp32-main-param",
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
        },
        "provenance": {
            "trace_dir": str(trace),
            "branch_state": str(Path(trace) / f"step_{T0:06d}_state.pt"),
            "branch_point": T0,
            "window_first_step": T0,
            "window_last_step": T0 + WINDOW - 1,
            "window_len": WINDOW,
            "dense_cache": str(Path(trace) / "dense_cache"),
            "replay_semantic_version": soa.REPLAY_SEMANTIC_VERSION,
        },
    }


def _write_spec(root, **updates):
    root = Path(root)
    catalog = torch.load(root / "catalog.pt", weights_only=False)["catalog"]
    spec = {
        "schema": "sga-replay-export-spec-v1",
        "branch_point": T0,
        "window": WINDOW,
        "horizons": [WINDOW],
        "selection_semantics": "topk",
        "trace_dtype": "fp32",
        "replay_dtype": "fp32",
        "norm_dtype": "fp32",
        "cycle_lens": [2],
        "parameter_count": len(NAMES),
        "parameter_numel": 10,
        "catalog_layout_sha256": replay_export.layout_fingerprint(NAMES, catalog),
        "allowed_output_root": str(root),
    }
    spec.update(updates)
    path = root / "export_spec.json"
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    return path


def test_default_off_zero_export_and_byte_identical_cache_report(
        tmp_path, monkeypatch):
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    fixture = _make_trace(tmp_path)
    assert fixture["w0"].numel() == 10
    cache = tmp_path / "dense_cache"
    export = tmp_path / "endpoints"
    monkeypatch.setattr(
        replay_export, "export_group_endpoints",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("default-off path invoked exporter")))
    _run(_args(tmp_path, cache, ratios="20"))
    cache_before = {
        path.name: _sha256(path) for path in cache.glob("*.pt")}
    out1 = tmp_path / "report_hit1.json"
    out2 = tmp_path / "report_hit2.json"
    hit1 = _run(_args(tmp_path, cache, ratios="20") + ["--out", str(out1)])
    cache_hit1 = {
        path.name: _sha256(path) for path in cache.glob("*.pt")}
    hit2 = _run(_args(tmp_path, cache, ratios="20") + ["--out", str(out2)])
    cache_hit2 = {
        path.name: _sha256(path) for path in cache.glob("*.pt")}
    assert out1.read_bytes() == out2.read_bytes()
    assert cache_before == cache_hit1 == cache_hit2
    assert "export_endpoints" not in hit1["config"]
    assert "export_endpoints" not in hit2["config"]
    assert hit1["branch_results"][str(T0)]["replay"]["dense_cache_hit"] is True
    assert not export.exists()
    assert not list(tmp_path.glob("**/step_000906_state.pt"))


def test_final_sparse_endpoint_matches_independent_reference_and_paths(
        tmp_path, monkeypatch):
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    fixture = _make_trace(tmp_path)
    export = tmp_path / "endpoints"
    monkeypatch.setattr(
        replay_export, "make_export_request",
        lambda export_dir, **kwargs: _test_request(export_dir, tmp_path))
    report = _run(_args(tmp_path, tmp_path / "dense_cache") + [
        "--export-endpoints", str(export)])
    assert report["config"]["export_endpoints"] == str(export)

    state_paths = []
    for ratio in (20, 40, 60):
        arm = f"abs_g_r{ratio}_T2"
        state_path = export / arm / "trace" / "step_000906_state.pt"
        result_path = export / arm / "result.json"
        done_path = export / arm / "DONE"
        assert state_path.is_file() and result_path.is_file() and done_path.is_file()
        state_paths.append(state_path)
        state = torch.load(
            state_path, map_location="cpu", weights_only=False, mmap=True)
        assert state["trace_step"] == T0 + WINDOW
        assert state["meta"]["step"] == T0 + WINDOW
        assert set(state["payload"]) == {"w"}
        assert set(state["payload"]["w"]) == set(NAMES)
        assert state["config"]["t0"] == T0
        assert state["config"]["distortion"] == pytest.approx(
            report["branch_results"][str(T0)]["per_ratio"][str(float(ratio))]
            ["scores"]["abs_g"]["distortion"][str(WINDOW)], abs=1e-8)
        k = max(1, int(round(ratio / 100.0 * fixture["w0"].numel())))
        _dense, sparse = reference_cycle(
            fixture["w0"], fixture["m0"], fixture["v0"], fixture["logged"],
            fixture["grad_norms"], fixture["lrs"], fixture["clip"], T0,
            "abs_g", k, 2, branch_grad=fixture["g0"])
        offset = 0
        for name, shape in zip(NAMES, SHAPES):
            tensor = state["payload"]["w"][name]
            nelt = tensor.numel()
            assert tensor.dtype == torch.float32
            assert list(tensor.shape) == shape
            assert bool(torch.isfinite(tensor).all())
            expected = sparse[-1][offset:offset + nelt].reshape(shape)
            assert torch.equal(tensor, expected), (arm, name, tensor, expected)
            offset += nelt
        result = json.loads(result_path.read_text())
        assert result["complete"] is True
        assert result["arm"] == arm
        assert result["state_bytes"] == state_path.stat().st_size
        assert result["state_sha256"] == _sha256(state_path)
        assert result["config"]["score"] == "abs_g"
        assert result["config"]["optimizer"] == "adamw"
        assert result["config"]["fold"] is False
        assert result["config"]["dual_lr"] == "1"
    assert len(set(state_paths)) == 3
    first = torch.load(state_paths[0], weights_only=False, mmap=True)["payload"]["w"]
    second = torch.load(state_paths[1], weights_only=False, mmap=True)["payload"]["w"]
    assert any(not torch.equal(first[name], second[name]) for name in NAMES)


def test_world2_cross_shard_endpoint_matches_independent_reference(
        tmp_path, monkeypatch):
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    fixture = _make_trace(tmp_path)
    args = SimpleNamespace(
        replay_mode="cycle", self_check=None, replay_dtype="fp32",
        norm_dtype="fp32", dense_cache=str(tmp_path / "dense_cache"),
        fused_max_configs=1, ratios=[40.0], device="cpu",
        score_names=["abs_g"], fused_shards=2, fused_state_budget_mb=0.0,
        cycle_len=2, cycle_lens=[2], optimizer_set=["adamw"],
        fold_set=[False], dual_lr_set=["1"], trace_dtype="fp32",
        selection_semantics="topk", window=WINDOW, horizons=[WINDOW],
        chunk_mb=1, fused_g_residency=False, fused_dev_reduce=False,
        seed=1234, verbose=False, nodes=None, export_endpoints=None)
    catalog, names, offsets, n_total, state_files, g_files = soa.discover_trace(
        str(tmp_path))
    ctx = {
        "trace_dir": str(tmp_path), "names": names, "offsets": offsets,
        "N": n_total, "state_files": state_files, "g_files": g_files,
        "catalog": catalog,
    }
    score_names = replay_fused._common_gates(args)
    cfg = replay_fused._fused_cfg(args, ctx, T0, score_names)
    cfg["export"] = _test_request(tmp_path / "endpoints", tmp_path)
    replay_fused._populate_dense_cache(args, ctx, cfg, T0)
    frag = tmp_path / "branch.pt"
    frag.touch()
    mp.spawn(
        replay_fused._worker,
        args=(2, cfg, replay_fused._free_port(), str(frag)),
        nprocs=2, join=True)
    state_path = (
        tmp_path / "endpoints" / "abs_g_r40_T2" / "trace"
        / "step_000906_state.pt")
    state = torch.load(
        state_path, map_location="cpu", weights_only=False, mmap=True)
    k = max(1, int(round(0.40 * fixture["w0"].numel())))
    _dense, sparse = reference_cycle(
        fixture["w0"], fixture["m0"], fixture["v0"], fixture["logged"],
        fixture["grad_norms"], fixture["lrs"], fixture["clip"], T0,
        "abs_g", k, 2, branch_grad=fixture["g0"])
    offset = 0
    for name, shape in zip(NAMES, SHAPES):
        tensor = state["payload"]["w"][name]
        expected = sparse[-1][offset:offset + tensor.numel()].reshape(shape)
        assert torch.equal(tensor, expected), name
        offset += tensor.numel()
    result = json.loads((state_path.parents[1] / "result.json").read_text())
    assert result["provenance"]["fused_shards"] == 2


def test_atomic_publication_failure_and_no_overwrite(tmp_path, monkeypatch):
    names = ["weight"]
    catalog = {"weight": {"shape": [2, 2], "dtype": "torch.float32"}}
    state = {
        "trace_step": 2,
        "meta": {"step": 2},
        "payload": {"w": {"weight": torch.ones(2, 2)}},
    }
    result = {"arm": "arm", "trace_step": 2}
    root = tmp_path / "published"
    published = replay_export._publish_endpoint(
        str(root), "arm", state, result, names, catalog, 2)
    state_path = root / "arm" / "trace" / "step_000002_state.pt"
    original_hash = _sha256(state_path)
    assert published["state_sha256"] == original_hash
    assert (root / "arm" / "DONE").is_file()
    with pytest.raises(FileExistsError):
        replay_export._publish_endpoint(
            str(root), "arm", state, result, names, catalog, 2)
    assert _sha256(state_path) == original_hash

    real_atomic_write = replay_export._atomic_write_text

    def fail_done(path, text):
        if os.path.basename(path) == "DONE":
            raise OSError("injected DONE failure")
        return real_atomic_write(path, text)

    monkeypatch.setattr(replay_export, "_atomic_write_text", fail_done)
    failed_root = tmp_path / "failed"
    with pytest.raises(OSError, match="injected DONE failure"):
        replay_export._publish_endpoint(
            str(failed_root), "arm", state, result, names, catalog, 2)
    assert not (failed_root / "arm" / "DONE").exists()
    assert not (failed_root / "arm" / "result.json").exists()
    assert not (failed_root / "arm" / "trace" / "step_000002_state.pt").exists()
    assert not [
        path for path in failed_root.rglob("*")
        if path.suffix == ".tmp" or ".tmp." in path.name
    ]


def test_nonfinite_endpoint_rejected_before_publication(tmp_path):
    config = ("abs_g", 100.0, 1, "adamw", False, "1")
    sp = SimpleNamespace(
        entries=[{"name": "p", "p_off": 0, "n": 1}], lo=0, hi=1)
    cfg = {"export": {
        "root": str(tmp_path / "endpoints"), "trace_step": 2, "horizon": 1,
        "layout": {}, "provenance": {},
    }}
    with pytest.raises(ValueError, match="non-finite ws"):
        replay_export.export_group_endpoints(
            [config], {config: {"p": {"ws": torch.tensor([float("nan")])}}},
            sp=sp, names=["p"], catalog={"p": {"shape": [1]}}, bounds=[(0, 1)],
            comms=Comms(0, 1, 0), cfg=cfg, window_len=1,
            num_at={config: {1: 1.0}}, den_at={"adamw": {1: 1.0}},
            branch_meta={})
    assert not (tmp_path / "endpoints").exists()


def test_fp64_export_requires_opt_in_and_matches_reference(tmp_path, monkeypatch):
    fixture = _make_trace(tmp_path)
    monkeypatch.delenv("SGA_REPLAY_EXPORT_SPEC", raising=False)
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    implicit_cache = tmp_path / "implicit_cache"
    with pytest.raises(ValueError, match="fp64 is reserved for --self-check"):
        _run(_args(tmp_path, implicit_cache, ratios="20") + [
            "--replay-dtype", "fp64"])
    assert not implicit_cache.exists()

    spec_path = _write_spec(tmp_path, replay_dtype="fp64")
    export = tmp_path / "fp64_endpoints"
    monkeypatch.setenv("SGA_REPLAY_EXPORT_SPEC", str(spec_path))
    monkeypatch.setenv("SGA_REPLAY_EXPORT_DIR", str(export))
    report = _run(_args(tmp_path, tmp_path / "fp64_cache", ratios="20") + [
        "--replay-dtype", "fp64"])
    assert report["config"]["replay_dtype"] == "fp64"
    state_path = export / "abs_g_r20_T2" / "trace" / "step_000906_state.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    assert state["config"]["replay_dtype"] == "fp64"
    result = json.loads((state_path.parents[1] / "result.json").read_text())
    assert result["provenance"]["export_spec"]["replay_dtype"] == "fp64"

    _dense, sparse = reference_cycle(
        fixture["w0"].double(), fixture["m0"].double(), fixture["v0"].double(),
        [gradient.double() for gradient in fixture["logged"]],
        fixture["grad_norms"], fixture["lrs"], fixture["clip"], T0,
        "abs_g", 2, 2, branch_grad=fixture["g0"].double())
    offset = 0
    for name, shape in zip(NAMES, SHAPES):
        tensor = state["payload"]["w"][name]
        expected = sparse[-1][offset:offset + tensor.numel()].reshape(shape).float()
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor, expected), name
        offset += tensor.numel()


def test_production_gate_and_environment_switch_fail_closed(
        tmp_path, monkeypatch):
    _make_trace(tmp_path)
    monkeypatch.delenv("SGA_REPLAY_EXPORT_SPEC", raising=False)
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    cache = tmp_path / "dense_cache"
    export = tmp_path / "endpoints"
    with pytest.raises(ValueError, match="SGA_REPLAY_EXPORT_SPEC"):
        _run(_args(tmp_path, cache, ratios="20") + [
            "--export-endpoints", str(export)])
    assert not cache.exists()

    spec_path = _write_spec(tmp_path)
    monkeypatch.setenv("SGA_REPLAY_EXPORT_SPEC", str(spec_path))
    monkeypatch.setenv("SGA_REPLAY_EXPORT_DIR", str(export))
    report = _run(_args(tmp_path, cache, ratios="20"))
    assert report["config"]["export_endpoints"] == str(export)
    state_path = export / "abs_g_r20_T2" / "trace" / "step_000906_state.pt"
    result = json.loads((state_path.parents[1] / "result.json").read_text())
    assert result["trace_step"] == T0 + WINDOW
    assert result["provenance"]["window_first_step"] == T0
    assert result["provenance"]["window_last_step"] == T0 + WINDOW - 1
    assert result["provenance"]["export_spec_sha256"] == _sha256(spec_path)
    assert result["provenance"]["export_spec"]["branch_point"] == T0
    assert result["timing"]["preflight_s"] >= 0
    assert result["timing"]["collective_gather_s"] >= 0
    assert result["timing"]["serialize_and_fsync_s"] >= 0
    assert result["timing"]["reload_validate_s"] >= 0
    assert result["timing"]["sha256_s"] >= 0
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR")

    _write_spec(tmp_path, branch_point=T0 + 1)
    mismatch_cache = tmp_path / "mismatch_cache"
    with pytest.raises(ValueError, match="branch point does not match spec"):
        _run(_args(tmp_path, mismatch_cache, ratios="20") + [
            "--export-endpoints", str(tmp_path / "mismatch_endpoints")])
    assert not mismatch_cache.exists()

    _write_spec(tmp_path, allowed_output_root=str(tmp_path / "allowed"))
    outside_cache = tmp_path / "outside_cache"
    with pytest.raises(ValueError, match="outside allowed output root"):
        _run(_args(tmp_path, outside_cache, ratios="20") + [
            "--export-endpoints", str(tmp_path / "outside")])
    assert not outside_cache.exists()

    with pytest.raises(ValueError, match="requires --replay-mode cycle"):
        _run([
            "--trace-dir", str(tmp_path), "--branch-point", str(T0),
            "--window", str(WINDOW), "--horizons", str(WINDOW),
            "--export-endpoints", str(tmp_path / "allowed" / "endpoints"),
        ])


def test_generic_axes_preserve_old_spec_and_match_reference(tmp_path, monkeypatch):
    fixture = _make_trace(tmp_path)
    monkeypatch.setenv("SGA_REPLAY_EXPORT_SPEC", str(_write_spec(tmp_path)))
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    export = tmp_path / "endpoints"
    _run(_args(tmp_path, tmp_path / "cache", ratios="25") + [
        "--optimizer", "adamw,adams", "--fold", "off,on",
        "--dual-lr", "1,T/4", "--export-endpoints", str(export)])
    configs = list(itertools.product(
        ["abs_g"], [25.0], [2], ["adamw", "adams"], [False, True], ["1", "T/4"]))
    arms = [replay_export.endpoint_arm(config) for config in configs]
    assert len(set(arms)) == len(configs)
    assert "abs_g_r25_T2" in arms
    for config, arm in zip(configs, arms):
        state = torch.load(export / arm / "trace" / "step_000906_state.pt",
                           weights_only=False)
        assert state["config"]["dual_lr"] == config[5]
        scale = soa.resolve_dual_lr_token(config[5], config[2])
        assert state["config"]["dual_lr_scale"] == scale
        _, sparse = reference_cycle(
            fixture["w0"], fixture["m0"], fixture["v0"], fixture["logged"],
            fixture["grad_norms"], fixture["lrs"], fixture["clip"], T0,
            "abs_g", 2, 2, branch_grad=fixture["g0"], optimizer=config[3],
            fold=config[4], dual_lr=scale)
        actual = torch.cat([state["payload"]["w"][name].reshape(-1) for name in NAMES])
        torch.testing.assert_close(actual, sparse[-1], rtol=2e-6, atol=1e-7)


def test_registry_score_is_exportable(tmp_path, monkeypatch):
    _make_trace(tmp_path)
    monkeypatch.setitem(scores._SCORES, "custom_score", scores.get_score_spec("abs_g"))
    monkeypatch.setenv("SGA_REPLAY_EXPORT_SPEC", str(_write_spec(tmp_path)))
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    export = tmp_path / "endpoints"
    _run(_args(tmp_path, tmp_path / "cache", ratios="60") + [
        "--score-names", "custom_score", "--export-endpoints", str(export)])
    assert (export / "custom_score_r60_T2" / "DONE").is_file()


@pytest.mark.parametrize("key,value", [
    ("score_names", ["abs_m"]), ("ratios", [30.0]),
    ("optimizers", ["adams"]), ("folds", [True]), ("dual_lrs", ["T"]),
    ("ratios", []), ("folds", "off"),
])
def test_optional_axis_allowlists_reject_before_cache(tmp_path, monkeypatch, key, value):
    _make_trace(tmp_path)
    monkeypatch.setenv("SGA_REPLAY_EXPORT_SPEC", str(_write_spec(tmp_path, **{key: value})))
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match=key):
        _run(_args(tmp_path, cache, ratios="20") + [
            "--export-endpoints", str(tmp_path / "endpoints")])
    assert not cache.exists()


@pytest.mark.parametrize("mode", ["collision", "existing"])
def test_all_arm_destinations_are_preflighted(tmp_path, monkeypatch, mode):
    _make_trace(tmp_path)
    monkeypatch.setenv("SGA_REPLAY_EXPORT_SPEC", str(_write_spec(tmp_path)))
    monkeypatch.delenv("SGA_REPLAY_EXPORT_DIR", raising=False)
    export = tmp_path / "endpoints"
    if mode == "existing":
        (export / "abs_g_r20_T2").mkdir(parents=True)
    cache = tmp_path / "cache"
    ratios = "20.0000001,20.0000002" if mode == "collision" else "20"
    with pytest.raises(ValueError, match="collision|already exists"):
        _run(_args(tmp_path, cache, ratios=ratios) + ["--export-endpoints", str(export)])
    assert not cache.exists()


def test_fp32_overflow_and_serialized_nonfinite_are_rejected(tmp_path):
    catalog = {"p": {"shape": [1]}}
    with pytest.raises(ValueError, match="non-finite fp32"):
        replay_export._assemble_parameter(
            [torch.tensor([1e100], dtype=torch.float64)], "p", catalog,
            {"p": 0}, [(0, 1)], torch.float64, True)
    path = tmp_path / "bad.pt"
    torch.save({"trace_step": 2, "meta": {"step": 2},
                "payload": {"w": {"p": torch.tensor([float("inf")])}}}, path)
    with pytest.raises(ValueError, match="non-finite fp32"):
        replay_export._validate_saved_state(path, ["p"], catalog, 2)


def _export_failure_worker(rank, rendezvous, root, mode):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=datetime.timedelta(seconds=15))
    comms = Comms.__new__(Comms)
    comms.rank = comms.global_rank = rank
    comms.world = 2
    comms.distributed = True
    root = Path(root)
    config = ("abs_g", 20.0, 2, "adamw", False, "1")
    sp = SimpleNamespace(entries=[{"name": "p", "p_off": rank, "n": 1}],
                         lo=rank, hi=rank + 1)
    dtype = torch.float64 if mode == "dtype" and rank == 1 else torch.float32
    states = {config: {"p": {"ws": torch.ones(1, dtype=dtype)}}}
    if mode == "validation" and rank == 1:
        states[config]["p"]["ws"][0] = float("nan")
    if mode == "concat" and rank == 0:
        def fail_cat(*args, **kwargs):
            raise MemoryError("injected rank0 concat error")
        torch.cat = fail_cat
    if mode == "buffer" and rank == 1:
        original_zeros = torch.zeros

        def fail_buffer(*args, **kwargs):
            if kwargs.get("dtype") == torch.float32:
                raise MemoryError("injected rank1 buffer error")
            return original_zeros(*args, **kwargs)
        torch.zeros = fail_buffer
    if mode == "publish" and rank == 0:
        def fail_publish(*args, **kwargs):
            raise OSError("injected rank0 publish error")
        replay_export._publish_endpoint = fail_publish
    cfg = {"export": {"root": str(root / "endpoints"), "trace_step": 2,
                      "horizon": 1, "layout": {"catalog_layout_sha256": "x"},
                      "provenance": {}},
           "t0": 1, "horizons": [1], "selection_semantics": "topk",
           "replay_dtype": "fp32", "trace_dtype": "fp32", "norm_fp32": True,
           "chunk_mb": 1, "seed": 1}
    outcome = "unexpected success"
    try:
        replay_export.export_group_endpoints(
            [config], states, sp=sp, names=["p"], catalog={"p": {"shape": [2]}},
            bounds=[(0, 1), (1, 2)], comms=comms, cfg=cfg, window_len=1,
            num_at={config: {1: 1.0}}, den_at={"adamw": {1: 1.0}}, branch_meta={})
    except (ValueError, RuntimeError, MemoryError, OSError) as exc:
        outcome = str(exc)
    finally:
        (root / f"outcome-{rank}").write_text(outcome)
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["concat", "validation", "dtype", "buffer", "publish"])
def test_world2_export_local_errors_exit_together(tmp_path, mode):
    context = mp.spawn(
        _export_failure_worker,
        args=(f"file://{tmp_path / 'rdzv'}", str(tmp_path), mode),
        nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=1):
            assert time.monotonic() < deadline, "Gloo export failure did not exit"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    outcomes = [(tmp_path / f"outcome-{rank}").read_text() for rank in range(2)]
    assert all(outcome != "unexpected success" for outcome in outcomes)
    assert all("timed out" not in outcome.lower() for outcome in outcomes)
    failing_rank = 0 if mode in {"concat", "publish"} else 1
    expected = {"concat": "concat error", "validation": "non-finite ws",
                "dtype": "dtype/numel mismatch", "buffer": "buffer error",
                "publish": "publish error"}[mode]
    assert expected in outcomes[failing_rank]
    assert "failed" in outcomes[1 - failing_rank]
    assert not list(tmp_path.rglob("DONE"))
