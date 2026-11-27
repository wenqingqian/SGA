"""Directed fp32 rounding and pre-commit moment checks for AdamS CUDA paths."""

from fractions import Fraction
import math
import struct

import pytest
import torch

from sga.kernels import pack_selected, scatter_selected
from sga.plugins.optimizer.adams import (
    _HAS_TRITON,
    _TRITON_SCORE_MAP,
    adams_grad_correct,
    adams_grad_correct_compact,
    build_dir_table,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and _HAS_TRITON),
    reason="requires CUDA and Triton",
)


def _fp32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def _from_bits(bits):
    return struct.unpack("f", struct.pack("I", bits))[0]


def _fma(a, b, c):
    # Exact rational intermediate, with one final fp32 rounding.
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0 and a * b == 0 and c == 0:
        product_negative = math.copysign(1.0, a * b) < 0
        addend_negative = math.copysign(1.0, c) < 0
        return -0.0 if product_negative and addend_negative else 0.0
    return _fp32(float(exact))


def _moments(m, g, beta1=0.9, beta2=0.95):
    b1, b2 = _fp32(beta1), _fp32(beta2)
    m_new = _fma(_fp32(1.0 - b1), g, _fp32(b1 * m))
    v_new = _fma(_fp32(_fp32(1.0 - b2) * g), g,
                 _fp32(b2 * _fp32(m * m)))
    return m_new, v_new


def _fixture():
    # Small parameter versus its applied update exercises cancellation.
    p, m, v, g = map(_from_bits, (0x3A60FBE8, 0x3E10E540,
                                  0x3B818B65, 0x3EA7FACD))
    n, start = 2051, 17
    base = {key: torch.full((n,), value, device="cuda")
            for key, value in zip(("p", "m", "v", "g"), (p, m, v, g))}
    mask = torch.zeros(n, dtype=torch.uint8, device="cuda")
    mask[torch.tensor([0, 1023, 1024, 2050], device="cuda")] = 1
    idx = (mask.nonzero(as_tuple=True)[0] + start).to(torch.int32)
    return base, mask, idx, start


@pytest.mark.parametrize("fold,interval", [(False, 8.0), (True, 8.0), (True, 7.0)])
def test_adams_search_paths_fixed_moment_rounding(fold, interval):
    base, mask, idx, start = _fixture()
    kw = dict(lr=1e-3, beta1=0.9, beta2=0.95, eps=1e-8,
              weight_decay=0.1, coeff=0.7, fold=fold, interval=interval)
    local = (idx - start).long()
    runs = []
    for path in ("masked", "bisect", "table"):
        out = {key: value.clone() for key, value in base.items()}
        values = torch.empty(idx.numel(), device="cuda")
        if path == "masked":
            torch.index_select(out["g"], 0, local, out=values)
            values.mul_(0.125)
            scatter_selected(out["g"], local.to(torch.int32), values)
            adams_grad_correct(out["p"], out["g"], out["m"], out["v"],
                               mask=mask, clear=True, **kw)
        else:
            pack_selected(out["g"], local.to(torch.int32), values, 0.125)
            table = (build_dir_table(idx, start + mask.numel())
                     if path == "table" else None)
            adams_grad_correct_compact(
                out["p"], out["g"], out["m"], out["v"], idx, values,
                start, dir_table=table, **kw,
            )
        runs.append(out)

    g = _fp32(_fp32(base["g"][0].item() * 0.125) * _fp32(0.7))
    assert struct.unpack("I", struct.pack("f", g))[0] == 0x3CEB2BEC
    for active in (False, True):
        expected_m, expected_v = _moments(
            base["m"][0].item(), g if active else 0.0,
        )
        selected = mask.bool() if active else ~mask.bool()
        for out in runs:
            assert torch.all(out["m"][selected] == expected_m)
            assert torch.all(out["v"][selected] == expected_v)
    for out in runs[1:]:
        for key in ("p", "m", "v", "g"):
            assert torch.equal(
                out[key].view(torch.int32), runs[0][key].view(torch.int32),
            ), key
    assert runs[0]["p"][0] < 0 < base["p"][0]
    assert runs[0]["p"][0].abs() < base["p"][0].abs() / 8
    inv = _fp32(1.0 / interval) if fold else 1.0
    expected_g = torch.where(mask.bool(), 0.0, base["g"] * inv)
    assert torch.equal(runs[0]["g"], expected_g)


@pytest.mark.parametrize("score", list(_TRITON_SCORE_MAP))
def test_adams_full_score_keeps_precommit_moment_rounding(score):
    base, _, _, _ = _fixture()
    m_old = base["m"][0].item()
    expected_m, expected_v = _moments(m_old, base["g"][0].item())
    adams_grad_correct(base["p"], base["g"], base["m"], base["v"],
                       lr=1e-3, beta1=0.9, beta2=0.95, eps=1e-8,
                       weight_decay=0.1, emit_score=score)
    assert torch.all(base["m"] == expected_m)
    assert torch.all(base["v"] == expected_v)
    assert expected_v != _moments(expected_m, _from_bits(0x3EA7FACD))[1]
    if score == "abs_m":
        assert torch.all(base["g"] == abs(m_old))


def test_adams_moment_products_preserve_subnormals_and_signed_zero():
    m_values = [_from_bits(bits) for bits in (
        0x00800001, 0x80800001, 0x00000001, 0x80000001,
        0x00000000, 0x80000000, 0x20000001, 0xA0000001,
    )]
    g_values = [0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0]
    expected = [_moments(m, g, 0.5, 0.5)
                for m, g in zip(m_values, g_values)]
    expected_m = torch.tensor([m for m, _ in expected], device="cuda")
    expected_v = torch.tensor([v for _, v in expected], device="cuda")
    # Tiny normal m squared produces a nonzero subnormal v.
    assert 0 < expected_v[-1].item() < torch.finfo(torch.float32).tiny
    n = len(m_values)
    idx = torch.arange(n, dtype=torch.int32, device="cuda")
    mask = torch.ones(n, dtype=torch.uint8, device="cuda")
    for path in ("masked", "bisect", "table", "full"):
        p = torch.ones(n, device="cuda")
        g = torch.tensor(g_values, device="cuda")
        m = torch.tensor(m_values, device="cuda")
        v = torch.full((n,), 17.0, device="cuda")
        kw = dict(lr=1e-3, beta1=0.5, beta2=0.5, eps=1e-8,
                  weight_decay=0.1)
        if path in ("masked", "full"):
            adams_grad_correct(
                p, g, m, v, mask=mask if path == "masked" else None,
                emit_score="abs_m" if path == "full" else None, **kw,
            )
        else:
            table = build_dir_table(idx, n) if path == "table" else None
            adams_grad_correct_compact(
                p, g, m, v, idx, g.clone(), 0, dir_table=table, **kw,
            )
        assert torch.equal(m.view(torch.int32), expected_m.view(torch.int32))
        assert torch.equal(v.view(torch.int32), expected_v.view(torch.int32))
