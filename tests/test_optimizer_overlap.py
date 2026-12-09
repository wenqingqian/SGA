# Copyright (c) 2026, SGA framework contributors.
"""Per-block optimizer overlap and communication dependency tests."""

import copy
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch

from sga.backends.aligned_ranges import build_aligned_ranges
from sga.backends.torch_pipelined_index import CompactLaunch
from sga.engine import SGAEngine, SGAEngineError
from sga.plugins.optimizer import OptContext, ParamRecord
from sga.support import BucketSupport, Support
from test_engine_unit import (
    _ABS_M, _FakeChunk, _FakeMPOpt, _ReplicaWorld, _accumulate_into_bucket,
    _build_engine,
)


def _fixture(monkeypatch, overlap=True, clip_scope="global"):
    torch.manual_seed(310)
    chunk = _FakeChunk()
    engine = _build_engine(_ABS_M)
    engine._clip_scope = clip_scope
    mp = _FakeMPOpt(chunk)
    mp.state_dict = lambda: mp.optimizer.state_dict()
    mp.sharded_state_dict = lambda: mp.optimizer.state_dict()
    chunk.state_dict = lambda *a, **k: {"model": chunk.params[0]}
    chunk.sharded_state_dict = lambda *a, **k: {"sharded": chunk.params[0]}
    chunk.state_dict_for_save_checkpoint = lambda *a, **k: {"legacy": chunk.params[0]}
    chunk.module.state_dict = lambda *a, **k: {"module": chunk.params[0]}
    chunk.module.sharded_state_dict = lambda *a, **k: {"module_sharded": chunk.params[0]}
    chunk.module.state_dict_for_save_checkpoint = lambda *a, **k: {"module_legacy": chunk.params[0]}
    engine.attach(chunk)
    with _ReplicaWorld(world=1):
        for step in range(1, 6):
            _accumulate_into_bucket(chunk)
            engine.grad_sync(chunk, False)
            engine.optimizer_step(mp, [chunk], step)
    events = []
    original_prepare = mp.prepare_grads
    mp.prepare_grads = lambda: (events.append("prepare"), original_prepare())[1]
    original_launch = engine.backend.launch_compact

    def launch(*args, **kwargs):
        handle = original_launch(*args, **kwargs)
        handle.pack_ready = ("pack",)
        handle.ar_done = ("ar",)
        events.append("launch")
        return handle

    monkeypatch.setattr(engine.backend, "launch_compact", launch)
    if overlap:
        monkeypatch.setattr(CompactLaunch, "_wait", staticmethod(
            lambda deps, stream: events.extend(deps)))
    engine.backend.step_join = overlap
    if overlap:
        monkeypatch.setattr(engine.backend, "_resolve", lambda pair: "concurrent")
    engine._overlap_eligible = lambda step: overlap
    engine._validate_overlap_aliases = lambda *args, **kwargs: events.append("alias")
    for name in ("sparse_range_step", "sparse_step"):
        original = getattr(engine.opt, name)
        def phase(ctx, *args, _original=original, _name=name, **kwargs):
            events.append(_name)
            return _original(ctx, *args, **kwargs)
        monkeypatch.setattr(engine.opt, name, phase)
    return engine, chunk, mp, events


@pytest.mark.parametrize("clip,certified", [(0.01, False), (100000.0, True)])
def test_per_range_step_matches_joined(monkeypatch, clip, certified):
    """certified c=1 steps and the certificate-failed fallback are both
    bitwise the joined global-clip path; the overlap engine differs only in
    WHEN the per-bucket values are consumed."""
    overlap, chunk, mp, events = _fixture(monkeypatch)
    joined, ref_chunk, ref_mp, _ = _fixture(monkeypatch, overlap=False)
    mp.config.clip_grad = ref_mp.config.clip_grad = clip
    # Identical backward payload; compare every tensor including residuals.
    payload = torch.linspace(-2, 3, chunk.bucket.grad_data.numel())
    with _ReplicaWorld(world=1):
        chunk.bucket.grad_data.add_(payload)
        ref_chunk.bucket.grad_data.add_(payload)
        overlap.grad_sync(chunk, False)
        assert "ar" not in events and "prepare" not in events
        joined.grad_sync(ref_chunk, False)
        a = overlap.optimizer_step(mp, [chunk], 6)
        b = joined.optimizer_step(ref_mp, [ref_chunk], 6)
    assert a == b
    assert events.index("pack") < events.index("prepare")
    assert events.index("alias") < events.index("ar")
    if certified:
        assert events.index("ar") < events.index("sparse_range_step")
        assert "sparse_step" not in events
        assert overlap.optimizer_overlap_steps == 1
        assert overlap.certified_c1_steps == 1
    else:
        assert events.index("ar") < events.index("sparse_step")
        assert "sparse_range_step" not in events
        assert overlap.optimizer_overlap_steps == 0
        assert overlap.certified_c1_steps == 0
    for p, q in zip(mp.main_params, ref_mp.main_params):
        assert torch.equal(p, q)
        for key in mp.optimizer.state[p]:
            assert torch.equal(torch.as_tensor(mp.optimizer.state[p][key]),
                               torch.as_tensor(ref_mp.optimizer.state[q][key]))
    assert [r.step for r in overlap._records] == [6, 6]
    assert torch.equal(chunk.bucket.grad_data, ref_chunk.bucket.grad_data)
    assert not overlap.backend.pending_handles


def test_block_clip_scope_uses_per_bucket_coefficients(monkeypatch):
    """clip_scope=block: each range's coefficient comes from its own
    reduced values, and the certified-c=1 counter stays zero."""
    engine, chunk, mp, events = _fixture(monkeypatch, clip_scope="block")
    mp.config.clip_grad = 0.01
    coeffs = []
    original = engine.opt.sparse_range_step

    def record(ctx, bucket_state, dense_lo, dense_hi, coeff):
        coeffs.append(coeff)
        return original(ctx, bucket_state, dense_lo, dense_hi, coeff)

    monkeypatch.setattr(engine.opt, "sparse_range_step", record)
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        ok, grad_norm, _ = engine.optimizer_step(mp, [chunk], 6)
    assert ok and grad_norm is not None
    assert coeffs and all(c < 1.0 for c in coeffs), coeffs
    assert engine.optimizer_overlap_steps == 1
    assert engine.certified_c1_steps == 0
    assert "sparse_range_step" in events and "sparse_step" not in events


def _direct_range_fixture(clip_scope, coords, values, n, clip_grad):
    engine = _build_engine(_ABS_M)
    engine._clip_scope = clip_scope
    mask = torch.zeros(n, dtype=torch.uint8)
    mask[torch.tensor(coords)] = 1
    bucket = BucketSupport(mask)
    values = torch.tensor(values, dtype=torch.float32)
    k = len(coords)
    bounds = ((0, k // 2), (k // 2, k))
    handle = CompactLaunch(values, bounds, (None, None), None, bucket)
    bs = SimpleNamespace(grad_data=torch.zeros(n))
    engine._compact_handles = {id(bs): handle}
    ctx = SimpleNamespace(
        records=[SimpleNamespace(bucket_state=bs)],
        compact_values={id(bs): values})
    mp = SimpleNamespace(config=SimpleNamespace(clip_grad=clip_grad))
    return engine, ctx, mp, bs, bucket, values, bounds


def test_block_clip_selected_empty_range_has_unit_coefficient():
    engine, ctx, mp, bs, bucket, values, bounds = _direct_range_fixture(
        "block", [1500, 1600], [100.0, 1.0], 4096, 1.0)
    coeffs = []
    engine.opt = SimpleNamespace(
        sparse_range_step=lambda _ctx, _bs, lo, hi, coeff: coeffs.append(
            (lo, hi, coeff)))
    grad_norm = engine._per_range_update(ctx, mp)
    expected = 1.0 / ((100.0 ** 2 + 1.0) ** 0.5 + 1.0e-6)
    assert len(coeffs) == 2
    assert coeffs[0] == (0, 1024, 1.0)
    assert coeffs[1][0:2] == (1024, 4096)
    assert coeffs[1][2] == pytest.approx(expected, rel=1e-6)
    assert grad_norm == pytest.approx((100.0 ** 2 + 1.0) ** 0.5, rel=1e-6)


@pytest.mark.parametrize("scope,clip", [("global", 1.0), ("global", 0.0),
                                       ("block", 0.0)])
def test_non_block_norm_never_reads_block_ranges(monkeypatch, scope, clip):
    engine, ctx, mp, bs, bucket, values, bounds = _direct_range_fixture(
        scope, [5, 2500, 8500, 9000], [1.0, 100.0, 2.0, 3.0], 10000, clip)
    def forbidden(_self):
        raise AssertionError("block metadata read outside active block clipping")
    monkeypatch.setattr(CompactLaunch, "block_ranges", property(forbidden),
                        raising=False)
    engine.opt = SimpleNamespace(
        sparse_range_step=lambda *_args, **_kwargs: None)
    grad_norm = engine._per_range_update(ctx, mp)
    assert grad_norm == pytest.approx(values.norm().item(), rel=1e-6)


def test_block_clip_geometric_ranges_drive_coefficients_and_state(monkeypatch):
    n = 10000
    coords = [5, 2500, 8500, 9000, 9500, 9999]
    values = torch.tensor([1.0, 100.0, 2.0, 3.0, 4.0, 5.0])
    mask = torch.zeros(n, dtype=torch.uint8)
    mask[torch.tensor(coords)] = 1
    bucket = BucketSupport(mask)
    support = Support([bucket])
    bounds = ((0, 3), (3, 6))

    chunk = _FakeChunk(n_params=2, numel_per=5000)
    engine = _build_engine(_ABS_M)
    engine._clip_scope = "block"
    engine.attach(chunk)
    bs = engine._bucket_states[0]
    bs.active_mask_u8 = mask
    bs.support_index = 0
    mp = _FakeMPOpt(chunk)
    mp.config.clip_grad = 0.01
    residual = torch.linspace(-0.1, 0.1, n)
    residual[torch.tensor(coords)] = 0.0
    chunk.bucket.grad_data.copy_(residual)

    records = []
    references = []
    hyper = ((1.0e-3, 0.9, 0.95, 1.0e-2),
             (2.0e-3, 0.8, 0.9, 2.0e-2))
    for p, (lr, beta1, beta2, weight_decay) in zip(chunk.params, hyper):
        start, end = chunk.bucket.param_to_index[p]
        main = p.main_param
        main.grad = p.main_grad.float()
        state = {
            "exp_avg": torch.randn_like(main) * 0.01,
            "exp_avg_sq": torch.rand_like(main) * 0.1 + 0.01,
        }
        records.append(ParamRecord(
            model_param=p, main_param=main, bucket_state=bs,
            start=start, end=end, lr=lr, beta1=beta1, beta2=beta2,
            eps=1.0e-8, weight_decay=weight_decay, step=1, _state=state))
        references.append({
            "p": main.detach().clone().view(-1),
            "m": state["exp_avg"].clone().view(-1),
            "v": state["exp_avg_sq"].clone().view(-1),
            "start": start, "end": end,
            "lr": lr, "beta1": beta1, "beta2": beta2,
            "weight_decay": weight_decay,
        })

    expected = []
    idx = bucket.idx
    for aligned in build_aligned_ranges(bucket, bounds):
        inside = (idx >= aligned.dense_lo) & (idx < aligned.dense_hi)
        norm_sq = values[inside].pow(2).sum()
        coeff = min(1.0, mp.config.clip_grad / (float(norm_sq.sqrt()) + 1.0e-6))
        expected.append((aligned.dense_lo, aligned.dense_hi, coeff))
        for rec, ref in zip(records, references):
            lo = max(rec.start, aligned.dense_lo)
            hi = min(rec.end, aligned.dense_hi)
            if hi <= lo:
                continue
            grad = torch.zeros(hi - lo)
            for j in torch.nonzero(inside).flatten().tolist():
                coord = int(idx[j])
                if lo <= coord < hi:
                    grad[coord - lo] = values[j] * coeff
            beta1, beta2 = ref["beta1"], ref["beta2"]
            local_lo, local_hi = lo - rec.start, hi - rec.start
            m = ref["m"][local_lo:local_hi]
            v = ref["v"][local_lo:local_hi]
            param = ref["p"][local_lo:local_hi]
            m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            m_hat = m / (1.0 - beta1 ** rec.step)
            v_hat = v / (1.0 - beta2 ** rec.step)
            update = (ref["weight_decay"] * param
                      + m_hat / (v_hat.sqrt() + rec.eps))
            param.sub_(rec.lr * update)

    handle = CompactLaunch(values, bounds, (None, None), None, bucket)
    engine._compact_handles = {id(bs): handle}
    ctx = OptContext(
        records=records, phase="sparse", support=support, bucket_states=[bs],
        fold_window=50, next_step_is_full=False,
        compact_values={id(bs): values})
    actual = []
    original = engine.opt.sparse_range_step
    def record_coeff(ctx, bucket_state, dense_lo, dense_hi, coeff):
        actual.append((dense_lo, dense_hi, coeff))
        return original(ctx, bucket_state, dense_lo, dense_hi, coeff)
    monkeypatch.setattr(engine.opt, "sparse_range_step", record_coeff)

    grad_norm = engine._per_range_update(ctx, mp)

    assert len(actual) == len(expected) == 2
    for (alo, ahi, acoeff), (elo, ehi, ecoeff) in zip(actual, expected):
        assert (alo, ahi) == (elo, ehi)
        assert acoeff == pytest.approx(ecoeff, rel=1e-6)
        assert acoeff < 1.0
    assert grad_norm == pytest.approx(values.norm().item(), rel=1e-6)
    assert torch.equal(chunk.bucket.grad_data, residual)
    for rec, ref in zip(records, references):
        torch.testing.assert_close(rec.main_param.view(-1), ref["p"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(rec.m.view(-1), ref["m"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(rec.v.view(-1), ref["v"], rtol=1e-5, atol=1e-6)
        assert rec.step == 1


def test_block_clip_scope_refuses_trace_steps(monkeypatch):
    """A trace dump needs one uniform post-clip view; block clip has a
    per-bucket coefficient, so the step is refused loudly (global scope is
    the replay/trace path)."""
    engine, chunk, mp, events = _fixture(monkeypatch, clip_scope="block")
    engine._trace = SimpleNamespace(wants=lambda step: (True, False))
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        with pytest.raises(SGAEngineError, match="trace dumps"):
            engine.optimizer_step(mp, [chunk], 6)


def test_found_inf_drains_without_advancing_or_writing(monkeypatch):
    engine, chunk, mp, events = _fixture(monkeypatch)
    before = copy.deepcopy(mp.optimizer.state_dict())
    mp.prepare_grads = lambda: True
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        assert engine.optimizer_step(mp, [chunk], 6) == (False, None, None)
    after = mp.optimizer.state_dict()
    for key, state in before["state"].items():
        for name, value in state.items():
            assert torch.equal(torch.as_tensor(value), torch.as_tensor(after["state"][key][name]))
    assert "ar" in events
    assert not engine.backend.pending_handles
    assert not engine._poisoned


@pytest.mark.parametrize("where", ["refresh", "range", "copy"])
def test_partial_step_exception_drains_poison_and_blocks_export(monkeypatch, where):
    engine, chunk, mp, events = _fixture(monkeypatch)
    monkeypatch.setattr(engine, "_certify_c1", lambda mp_opt: True)
    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")
    owner, name = {
        "refresh": (engine, "_refresh_records"),
        "range": (engine.opt, "sparse_range_step"),
        "copy": (mp, "_copy_main_params_to_model_params"),
    }[where]
    monkeypatch.setattr(owner, name, fail)
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        with pytest.raises(RuntimeError, match="injected"):
            engine.optimizer_step(mp, [chunk], 6)
    assert "ar" in events and not engine.backend.pending_handles
    assert engine._poisoned
    with pytest.raises(SGAEngineError, match="poisoned"):
        engine.grad_sync(chunk, False)
    with pytest.raises(SGAEngineError, match="poisoned"):
        engine.optimizer_step(mp, [chunk], 7)
    with pytest.raises(SGAEngineError, match="poisoned"):
        mp.state_dict()
    with pytest.raises(SGAEngineError, match="poisoned"):
        mp.sharded_state_dict()
    for owner in (chunk, chunk.module):
        for name in ("state_dict", "sharded_state_dict", "state_dict_for_save_checkpoint"):
            with pytest.raises(SGAEngineError, match="poisoned"):
                getattr(owner, name)()


def test_pack_wait_is_not_values_wait():
    observed = []
    stream = SimpleNamespace(wait_event=observed.append)
    h = CompactLaunch(torch.empty(0), (), ("ar0", "ar1"), "pack1", None,
                      pack_ready=("pack0", "pack1"))
    h.wait_packed(stream)
    assert observed == ["pack0", "pack1"]
    h.wait_values(stream)
    assert observed == ["pack0", "pack1", "ar0", "ar1"]


def test_pending_key_reuse_requires_drain(monkeypatch):
    engine, chunk, mp, events = _fixture(monkeypatch)
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        bs = engine._bucket_states[0]
        support = engine._active_support.buckets[0]
        with pytest.raises(RuntimeError, match="reused before drain"):
            engine.backend.launch_compact(bs.grad_data, support, None, 1.0,
                                          torch.distributed.ReduceOp.SUM,
                                          key=id(chunk.bucket))
        engine.backend.join_pending()
    assert not engine.backend.pending_handles


def _eligibility_fixture(monkeypatch):
    engine, chunk, mp, events = _fixture(monkeypatch)
    # Exercise the real eligibility function with canonical identities supplied
    # by isolated stand-ins; no Megatron globals or CUDA initialization.
    from sga.engine import SGAEngine
    engine._overlap_eligible = SGAEngine._overlap_eligible.__get__(engine)
    engine._validate_overlap_aliases = lambda *a, **k: None
    class DummyTimer:
        pass
    timer = DummyTimer()
    timers = lambda *a, **k: timer
    class Canonical(type(mp)):
        pass
    canonical_module = ModuleType("megatron.core.optimizer.optimizer")
    canonical_module.Float16OptimizerWithFloat16Params = type(mp)
    canonical_module.MixedPrecisionOptimizer = SimpleNamespace(
        prepare_grads=type(mp).prepare_grads)
    monkeypatch.setattr(type(mp), "_copy_model_grads_to_main_grads",
                        lambda self: None, raising=False)
    mp.prepare_grads = type(mp).prepare_grads.__get__(mp)
    mp.grad_scaler = None
    mp.is_stub_optimizer = False
    mp.config.timers = timers
    args = SimpleNamespace(timing_log_level=0)
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    training.get_timers = lambda: timers
    timer_module = ModuleType("megatron.core.timers")
    timer_module.DummyTimer = DummyTimer
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    monkeypatch.setitem(sys.modules, "megatron.core.timers", timer_module)
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer.optimizer", canonical_module)
    engine.backend.join_request = "optimizer"
    engine.backend.resolved_schedule = "concurrent"
    engine._step_full = False
    return engine, mp, args


@pytest.mark.parametrize("key,value", [
    ("timing_log_level", 2), ("empty_unused_memory_level", 1),
    ("calculate_per_token_loss", True), ("fine_grained_activation_offloading", True),
    ("tensor_model_parallel_size", 2), ("vision_pretraining", True),
])
def test_runtime_capability_fallback(monkeypatch, capsys, key, value):
    engine, mp, args = _eligibility_fixture(monkeypatch)
    setattr(args, key, value)
    assert not engine._overlap_eligible(6)
    assert "optimizer overlap disabled" in capsys.readouterr().out


@pytest.mark.parametrize("wants", [(True, False), (False, True)])
def test_state_and_gradient_trace_requests_force_joined(monkeypatch, wants):
    engine, mp, args = _eligibility_fixture(monkeypatch)
    engine._trace = SimpleNamespace(wants=lambda step: wants)
    assert not engine._overlap_eligible(6)


def test_non_dump_trace_and_dummy_timers_allow_overlap(monkeypatch):
    engine, mp, args = _eligibility_fixture(monkeypatch)
    engine._trace = SimpleNamespace(wants=lambda step: (False, False))
    assert engine._overlap_eligible(6)
    mp.config.timers = lambda *a, **k: object()
    assert not engine._overlap_eligible(6)


@pytest.mark.parametrize("variable", ["CUDA_LAUNCH_BLOCKING", "TORCH_NCCL_BLOCKING_WAIT"])
def test_blocking_launch_environment_disables_overlap(monkeypatch, variable):
    engine, mp, args = _eligibility_fixture(monkeypatch)
    monkeypatch.setenv(variable, "1")
    assert not engine._overlap_eligible(6)


def test_capability_verdict_is_cached_while_step_gates_apply(monkeypatch):
    engine, mp, args = _eligibility_fixture(monkeypatch)
    calls = []
    check = SGAEngine._check_overlap_capability

    def counted(self):
        calls.append(1)
        return check(self)

    monkeypatch.setattr(SGAEngine, "_check_overlap_capability", counted)
    engine._trace = SimpleNamespace(wants=lambda step: (step == 7, step == 7))
    assert engine._overlap_eligible(6)
    assert engine._overlap_eligible(6)
    assert len(calls) == 1
    assert not engine._overlap_eligible(7)
    assert len(calls) == 1


def test_alias_validation_is_cached_until_a_new_optimizer(monkeypatch):
    engine, chunk, mp, _ = _fixture(monkeypatch)
    engine._overlap_alias_validated.clear()
    engine._overlap_capability = None
    calls = []
    engine._validate_overlap_aliases = (
        lambda opt, prepared=False: calls.append(prepared))
    engine._ensure_overlap_aliases(mp, prepared=True)
    engine._ensure_overlap_aliases(mp, prepared=True)
    engine._ensure_overlap_aliases(mp)
    engine._ensure_overlap_aliases(mp)
    assert calls == [True, False]
    engine._overlap_capability = ("sentinel", True, None)
    engine._unwrap_optimizer(_FakeMPOpt(chunk))
    assert not engine._overlap_alias_validated
    assert engine._overlap_capability is None


def test_alias_validation_checks_bucket_offset_and_shared_storage(monkeypatch):
    from sga.engine import SGAEngine
    engine, chunk, mp, events = _fixture(monkeypatch)
    validate = SGAEngine._validate_overlap_aliases.__get__(engine)
    for p in chunk.params:
        p.data = p.data.to(torch.bfloat16)
    validate(mp)
    mp.prepare_grads()
    validate(mp, prepared=True)
    old = mp.main_params[0].grad
    mp.main_params[0].grad = old.clone()
    with pytest.raises(SGAEngineError, match="bucket offset"):
        validate(mp, prepared=True)
    mp.main_params[0].grad = old
    mp.main_params[1].data = mp.main_params[0].data
    with pytest.raises(SGAEngineError, match="shared parameter storage"):
        validate(mp)


def test_successful_export_guards_preserve_content_and_binding(monkeypatch):
    import inspect
    engine, chunk, mp, events = _fixture(monkeypatch)
    original = chunk.state_dict
    expected = original()
    model_expected = {
        (id(owner), name): getattr(owner, name)(prefix="test")
        for owner in (chunk, chunk.module)
        for name in ("state_dict", "sharded_state_dict", "state_dict_for_save_checkpoint")}
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        wrapped = chunk.state_dict
        assert inspect.signature(wrapped) == inspect.signature(original)
        engine._install_export_guards()
        assert chunk.state_dict is wrapped
        engine.optimizer_step(mp, [chunk], 6)
    assert chunk.state_dict() == expected
    for owner in (chunk, chunk.module):
        for name in ("state_dict", "sharded_state_dict", "state_dict_for_save_checkpoint"):
            assert getattr(owner, name)(prefix="test") == model_expected[(id(owner), name)]
    assert mp.state_dict()["param_groups"] == mp.optimizer.state_dict()["param_groups"]


def test_joined_mode_does_not_wrap_export_methods(monkeypatch):
    engine, chunk, mp, events = _fixture(monkeypatch, overlap=False)
    original = chunk.state_dict
    original_mp = mp.state_dict
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        engine.optimizer_step(mp, [chunk], 6)
    assert chunk.state_dict is original
    assert mp.state_dict is original_mp


@pytest.mark.parametrize("entry", ["sharded_state_dict", "state_dict_for_save_checkpoint"])
def test_model_only_checkpoint_guards_unwrapped_leaf(monkeypatch, entry):
    """Checkpointing may remove both DDP and precision wrappers before export."""
    import inspect
    engine, chunk, mp, events = _fixture(monkeypatch)
    payload = {"weights": chunk.params[0]}
    calls = []

    class Model:
        def state_dict(self, prefix="", *, keep_vars=False):
            calls.append((prefix, keep_vars))
            return payload

        sharded_state_dict = state_dict
        state_dict_for_save_checkpoint = state_dict

    leaf = Model()
    precision_wrapper = Model()
    precision_wrapper.module = leaf
    chunk.module = precision_wrapper
    originals = {id(owner): getattr(owner, entry)
                 for owner in (chunk, precision_wrapper, leaf)}
    # Joined/bootstrap steps have not installed any export wrappers.
    assert getattr(leaf, entry).__func__ is Model.state_dict
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        for owner in (chunk, precision_wrapper, leaf):
            assert inspect.signature(getattr(owner, entry)) == inspect.signature(originals[id(owner)])
        wrapped = getattr(leaf, entry)
        engine._install_export_guards()
        assert getattr(leaf, entry) is wrapped
        # Simulate no_save_optim: export only the model after unwrapping.
        assert wrapped("checkpoint", keep_vars=True) is payload
        assert calls[-1] == ("checkpoint", True)
        engine.optimizer_step(mp, [chunk], 6)
    assert getattr(leaf, entry)(prefix="healthy") is payload
    engine._poisoned = True
    for owner in (chunk, precision_wrapper, leaf):
        for name in ("state_dict", "sharded_state_dict", "state_dict_for_save_checkpoint"):
            with pytest.raises(SGAEngineError, match="poisoned"):
                getattr(owner, name)()


def test_export_guard_wrapper_cycle_terminates(monkeypatch):
    engine, chunk, mp, events = _fixture(monkeypatch)
    # Malformed wrapper cycles must not hang checkpoint guard installation.
    chunk.module.module = chunk
    with _ReplicaWorld(world=1):
        _accumulate_into_bucket(chunk)
        engine.grad_sync(chunk, False)
        engine._install_export_guards()
        engine.optimizer_step(mp, [chunk], 6)
    assert len(engine._guarded_exports) == 8
