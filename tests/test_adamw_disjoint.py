# Copyright (c) 2026, SGA framework contributors.
"""Disjoint compact AdamW phases, with optional CUDA conformance tests."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sga.plugins.optimizer import OptContext, ParamRecord
from sga.plugins.optimizer import adamw
from sga.support import BucketSupport


_SPANS = ((7, 1023), (1023, 3077), (3077, 3093), (3093, 3093), (3093, 4130))
_INTERVAL = 7.0


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        if not adamw._HAS_TRITON or not torch.cuda.is_available():
            pytest.skip("CUDA and Triton are required for compact kernel tests")
    return request.param


def _hyperparameters(index):
    return dict(lr=0.003 / (index + 1), beta1=0.9 - index * 0.02,
                beta2=0.95 + index * 0.005, eps=1e-8 * (index + 1),
                weight_decay=0.01 * (index + 1), step=7 + index)


def _inputs(selection):
    generator = torch.Generator().manual_seed(41)
    n = 4163
    param = torch.randn(n, generator=generator)
    grad = torch.randn(n, generator=generator)
    m = torch.randn(n, generator=generator) * 0.1
    v = torch.rand(n, generator=generator) * 0.1 + 0.01
    coords = torch.arange(n)
    if selection == "empty":
        selected = torch.zeros(n, dtype=torch.bool)
    elif selection == "full":
        selected = torch.ones(n, dtype=torch.bool)
    else:
        selected = ((coords % 11 == 0)
                    | ((coords >= 950) & (coords < 3107)))
    idx = selected.nonzero(as_tuple=True)[0].to(torch.int32)
    values = torch.randn(idx.numel(), generator=generator)
    grad[selected] = 0.0
    return (param, grad, m, v), selected, idx, values


def _clone(buffers, device="cpu"):
    return tuple(buffer.to(device).clone() for buffer in buffers)


def _record_mask(n):
    covered = torch.zeros(n, dtype=torch.bool)
    for start, end in _SPANS:
        covered[start:end] = True
    return covered


def _table(idx, n, search):
    if search == "bisection":
        return None
    if idx.is_cuda:
        return adamw.build_dir_table(idx, n)
    keys = torch.arange((n >> 10) + 2, dtype=torch.int32) * 1024
    return torch.searchsorted(idx, keys).to(torch.int32)


def _run_records(buffers, idx, values, table, **kwargs):
    for index, (start, end) in enumerate(_SPANS):
        adamw.adamw_grad_correct_compact(
            *(buffer[start:end] for buffer in buffers),
            idx, values, start, **_hyperparameters(index),
            dir_table=table, **kwargs,
        )


def _oracle(buffers, selected, values, coeff, fold, *, cuda_fold=False):
    param, grad, m, v = _clone(buffers)
    committed = torch.zeros_like(param)
    committed[selected] = values * coeff if coeff != 1.0 else values
    for index, (start, end) in enumerate(_SPANS):
        hp = _hyperparameters(index)
        g = committed[start:end]
        m_new = hp["beta1"] * m[start:end] + (1.0 - hp["beta1"]) * g
        v_new = hp["beta2"] * v[start:end] + (1.0 - hp["beta2"]) * g * g
        m_hat = m_new / (1.0 - hp["beta1"] ** hp["step"])
        v_hat = v_new / (1.0 - hp["beta2"] ** hp["step"])
        update = hp["weight_decay"] * param[start:end] + m_hat / (
            torch.sqrt(v_hat) + hp["eps"])
        param[start:end] = param[start:end] - hp["lr"] * update
        m[start:end], v[start:end] = m_new, v_new
    if fold:
        inactive = _record_mask(param.numel()) & ~selected
        if cuda_fold:
            inverse = float((torch.ones(1, dtype=torch.float32) / _INTERVAL).item())
            grad[inactive] = grad[inactive] * inverse
        else:
            grad[inactive] = grad[inactive] / _INTERVAL
    return param, grad, m, v


def _assert_numerics(got, expected, device):
    for actual, reference in zip(got, expected):
        actual = actual.cpu()
        if device == "cpu":
            assert torch.equal(actual, reference)
        else:
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("selection", ("empty", "full", "partial"))
@pytest.mark.parametrize("search", ("bisection", "table"))
@pytest.mark.parametrize("coeff", (1.0, 0.25))
@pytest.mark.parametrize("fold", (False, True))
def test_disjoint_phases_match_single_pass_and_oracle(
        device, selection, search, coeff, fold):
    initial, selected, idx_cpu, values_cpu = _inputs(selection)
    idx, values = idx_cpu.to(device), values_cpu.to(device)
    table = _table(idx, initial[0].numel(), search)
    split, single = _clone(initial, device), _clone(initial, device)
    expected = _oracle(initial, selected, values_cpu, coeff, fold,
                       cuda_fold=device == "cuda")
    covered = _record_mask(initial[0].numel())
    active = covered & selected
    inactive = covered & ~selected

    pending = torch.full_like(values, float("nan"))
    _run_records(split, idx, pending, table, phase="inactive",
                 coeff=float("nan"), fold=True, interval=float("nan"))
    for index in (0, 2, 3):
        actual = split[index].cpu()
        assert torch.isfinite(actual).all()
        assert torch.equal(actual[~inactive], initial[index][~inactive])
        _assert_numerics((actual[inactive],), (expected[index][inactive],), device)
    assert torch.equal(split[1].cpu(), initial[1])
    after_inactive = _clone(split)

    pending.copy_(values)
    _run_records(split, idx, pending, table, phase="selected",
                 coeff=coeff, fold=fold, interval=_INTERVAL)
    _run_records(single, idx, values, table,
                 coeff=coeff, fold=fold, interval=_INTERVAL)
    _assert_numerics(split, expected, device)
    if device == "cuda":
        for name, actual, reference in zip(("param", "grad", "m", "v"), split, single):
            assert torch.equal(actual.view(torch.int32), reference.view(torch.int32)), (
                f"{name}: split and all differ bitwise")
    else:
        _assert_numerics(split, tuple(buffer.cpu() for buffer in single), device)
    for index in (0, 2, 3):
        assert torch.equal(split[index].cpu()[~active], after_inactive[index][~active])
        assert torch.equal(split[index].cpu()[~covered], initial[index][~covered])
    assert torch.equal(split[1].cpu(), expected[1])
    assert torch.equal(values.cpu(), values_cpu)
    assert torch.equal(pending.cpu(), values_cpu)


class _StateWriteGuard(TorchDispatchMode):
    def __init__(self, buffers, write_mask):
        super().__init__()
        self.state_pointers = {buffer.untyped_storage().data_ptr() for buffer in buffers}
        self.write_mask = write_mask
        self.writes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (func._schema.is_mutable and isinstance(args[0], torch.Tensor)
                and args[0].untyped_storage().data_ptr() in self.state_pointers):
            assert func == torch.ops.aten.index_put_.default
            indices = args[1]
            assert len(indices) == 1 and torch.equal(indices[0], self.write_mask)
            self.writes += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("phase", ("inactive", "selected"))
def test_fallback_writes_only_the_phase_coordinates(phase):
    initial, selected, idx, values = _inputs("partial")
    start, end = _SPANS[1]
    buffers = _clone(tuple(buffer[start:end] for buffer in initial))
    write_mask = selected[start:end] if phase == "selected" else ~selected[start:end]
    guard = _StateWriteGuard((buffers[0], buffers[2], buffers[3]), write_mask)
    with guard:
        adamw.adamw_grad_correct_compact(
            *buffers, idx, values, start, **_hyperparameters(1), phase=phase,
        )
    assert guard.writes == 3


class _UnreadableValues(torch.Tensor):
    @staticmethod
    def __new__(cls, tensor):
        return tensor.as_subclass(cls)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.Tensor.is_contiguous:
            return True
        raise AssertionError(f"pending values read by {func.__name__}")


@pytest.mark.parametrize("search", ("bisection", "table"))
def test_inactive_never_reads_pending_values(search):
    initial, selected, idx, values = _inputs("partial")
    table = _table(idx, initial[0].numel(), search)
    result = _clone(initial)
    pending = _UnreadableValues(torch.full_like(values, float("nan")))
    _run_records(result, idx, pending, table, phase="inactive",
                 coeff=float("nan"), fold=True, interval=0.0)
    expected = _oracle(initial, selected, values, 0.25, False)
    inactive = _record_mask(initial[0].numel()) & ~selected
    for index in (0, 2, 3):
        assert torch.equal(result[index][inactive], expected[index][inactive])
    assert torch.equal(result[1], initial[1])
    with pytest.raises(AssertionError, match="pending values read"):
        pending[0:1]


@pytest.mark.parametrize("search", ("bisection", "table"))
def test_selected_preserves_inactive_state_and_selected_grad(search):
    initial, selected, idx, values = _inputs("partial")
    result = _clone(initial)
    table = _table(idx, initial[0].numel(), search)
    covered = _record_mask(initial[0].numel())
    inactive = covered & ~selected
    _run_records(result, idx, values, table, phase="inactive")
    for index, sentinel in ((0, -19.0), (2, 21.0), (3, 31.0)):
        result[index][inactive] = sentinel
    result[1][selected] = 29.0
    before = _clone(result)
    _run_records(result, idx, values, table, phase="selected",
                 coeff=0.25, fold=True, interval=_INTERVAL)
    for index in (0, 2, 3):
        assert torch.equal(result[index][inactive], before[index][inactive])
    assert torch.equal(result[1][selected], before[1][selected])
    assert torch.equal(result[1][inactive], before[1][inactive] / _INTERVAL)
    for actual, previous in zip(result, before):
        assert torch.equal(actual[~covered], previous[~covered])


def _optimizer(monkeypatch, search, residual_mean):
    args = SimpleNamespace(sga_optimizer_residual_mean=residual_mean,
                           sga_optimizer_compact_search=search,
                           sga_optimizer_full_sync_inactive_lr_scale=1.0,
                           sga_score="update")
    monkeypatch.setattr(adamw, "get_args", lambda: args)
    return adamw.SgaAdamW()


def _context(buffers, selected, idx, values, coeff, next_full):
    bucket = SimpleNamespace(support_index=0)
    support = SimpleNamespace(buckets=[BucketSupport(selected.to(torch.uint8), _idx=idx)])
    records = []
    param, grad, m, v = buffers
    for index, (start, end) in enumerate(_SPANS):
        main_param = SimpleNamespace(data=param[start:end], grad=grad[start:end])
        records.append(ParamRecord(
            model_param=None, main_param=main_param, bucket_state=bucket,
            start=start, end=end, **_hyperparameters(index),
            _state={"exp_avg": m[start:end], "exp_avg_sq": v[start:end]},
        ))
    return OptContext(records=records, phase="sparse", support=support,
                      compact_values={id(bucket): values}, apply_coeff=coeff,
                      next_step_is_full=next_full, fold_window=_INTERVAL)


class _PendingCoefficient:
    def __float__(self):
        raise AssertionError("clip coefficient is not ready")


@pytest.mark.parametrize("selection", ("empty", "full", "partial"))
@pytest.mark.parametrize("search", ("bisection", "table"))
@pytest.mark.parametrize("residual_mean,next_full",
                         ((False, False), (False, True), (True, False), (True, True)))
def test_optimizer_shares_frozen_records_and_fold_timing(
        monkeypatch, selection, search, residual_mean, next_full):
    optimizer = _optimizer(monkeypatch, search, residual_mean)
    initial, selected, idx, values = _inputs(selection)
    result = _clone(initial)
    pending = torch.full_like(values, float("nan"))
    ctx = _context(result, selected, idx, pending, _PendingCoefficient(), next_full)
    ctx.fold_window = _PendingCoefficient()
    records = ctx.records
    identities = tuple((id(rec), rec.step, id(rec._state),
                        id(rec._state["exp_avg"]), id(rec._state["exp_avg_sq"]))
                       for rec in records)
    optimizer.sparse_inactive_step(ctx)
    assert torch.equal(result[1], initial[1])
    for index in (0, 2, 3):
        assert torch.isfinite(result[index]).all()

    pending.copy_(values)
    ctx.apply_coeff = 0.25
    ctx.fold_window = _INTERVAL
    optimizer.sparse_selected_step(ctx)
    expected = _oracle(initial, selected, values, 0.25, residual_mean and next_full)
    _assert_numerics(result, expected, "cpu")
    assert ctx.records is records
    assert identities == tuple((id(rec), rec.step, id(rec._state),
                                id(rec._state["exp_avg"]), id(rec._state["exp_avg_sq"]))
                               for rec in records)

    legacy = _clone(initial)
    optimizer.sparse_step(_context(legacy, selected, idx, values, 0.25, next_full))
    _assert_numerics(result, legacy, "cpu")


def test_maskless_record_is_deferred_and_state_is_initialized_once(monkeypatch):
    optimizer = _optimizer(monkeypatch, "table", True)
    initial, selected, idx, values = _inputs("partial")
    result = _clone(initial)
    ctx = _context(result, selected, idx, values, 0.25, True)
    rec = ctx.records[0]
    rec._state.clear()
    initial[2][_SPANS[0][0]:_SPANS[0][1]] = 0.0
    initial[3][_SPANS[0][0]:_SPANS[0][1]] = 0.0
    main_param = SimpleNamespace(data=torch.ones(5), grad=torch.full((5,), 0.2))
    dense = ParamRecord(model_param=None, main_param=main_param,
                        bucket_state=SimpleNamespace(support_index=None),
                        start=0, end=5, **_hyperparameters(0), _state={})
    ctx.records.append(dense)
    optimizer.sparse_inactive_step(ctx)
    state_ids = tuple(id(rec._state[name]) for name in ("exp_avg", "exp_avg_sq"))
    assert dense._state == {}
    assert torch.equal(main_param.data, torch.ones(5))
    optimizer.sparse_selected_step(ctx)
    expected = _oracle(initial, selected, values, 0.25, True)
    _assert_numerics(result[:2], expected[:2], "cpu")
    for index, record in enumerate(ctx.records[:-1]):
        start, end = _SPANS[index]
        _assert_numerics((record.m, record.v),
                         (expected[2][start:end], expected[3][start:end]), "cpu")
    assert state_ids == tuple(id(rec._state[name])
                              for name in ("exp_avg", "exp_avg_sq"))
    reference = (torch.ones(5), torch.full((5,), 0.2),
                 torch.zeros(5), torch.zeros(5))
    adamw.adamw_grad_correct(*reference, **_hyperparameters(0))
    _assert_numerics((main_param.data, main_param.grad, dense.m, dense.v),
                     reference, "cpu")
    assert dense.step == 7


@pytest.mark.parametrize("method", ("sparse_inactive_step", "sparse_selected_step"))
@pytest.mark.parametrize("phase,compact_values", (("full", {1: None}),
                                                  ("sparse", None), ("sparse", {})))
def test_optimizer_rejects_noncompact_context(monkeypatch, method, phase, compact_values):
    optimizer = _optimizer(monkeypatch, "table", False)
    ctx = OptContext(records=[], phase=phase, compact_values=compact_values)
    with pytest.raises(ValueError, match="requires a compact sparse context"):
        getattr(optimizer, method)(ctx)


def test_invalid_phase_fails_before_writes():
    initial, _, idx, values = _inputs("partial")
    result = _clone(initial)
    with pytest.raises(ValueError, match="phase must be"):
        adamw.adamw_grad_correct_compact(*result, idx, values, 0,
                                        **_hyperparameters(0), phase="invalid")
    for actual, previous in zip(result, initial):
        assert torch.equal(actual, previous)
