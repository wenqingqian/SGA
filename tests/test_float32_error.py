"""CPU tests for operand-scale fp32 error, independent of kernel execution."""

import pytest
import torch

from float32_error import operand_scale_error


def _f32(values):
    return torch.tensor(values, dtype=torch.float32)


def _error(got, ref, scale):
    return operand_scale_error(_f32(got), _f32(ref), _f32(scale))


def test_cross_binade_absolute_error():
    # Three representable steps cross two different spacings: 0.5 + 1 + 1.
    below = 1.0 - 2.0 ** -24
    above = 1.0 + 2.0 ** -22
    got, ref = _f32([below, -below]), _f32([above, -above])
    scale = torch.ones(2)
    expected = torch.full((2,), 2.5, dtype=torch.float64)
    assert torch.equal(operand_scale_error(got, ref, scale), expected)
    assert torch.equal(operand_scale_error(ref, got, scale), expected)


def test_cross_binade_threshold_is_not_rank_distance():
    # Rank distance / 8 is 33 / 8 = 4.125; absolute error / spacing(8) is 4.
    below = 1.0 - 2.0 ** -23
    above = 1.0 + 31 * 2.0 ** -23
    error = _error([below], [above], [8.0])
    assert error.item() == 4.0
    assert bool((error <= 4).all())
    assert _error([below], [above + 2.0 ** -23], [8.0]).item() == 4.125


def test_cancelling_tail_remains_above_threshold():
    bits = torch.tensor([0xB8B249C4, 0xB8B249E5, 0x3A774522], dtype=torch.int64)
    got, ref, scale = bits.to(torch.int32).view(torch.float32).split(1)
    error = operand_scale_error(got, ref, scale)
    assert error.item() == 4.125
    assert not bool((error <= 4).all())


def test_threshold_exact_and_adjacent_values():
    boundary = _f32([4 * 2.0 ** -23])
    below = torch.nextafter(boundary, _f32([0.0]))
    above = torch.nextafter(boundary, _f32([float("inf")]))
    values = torch.cat((below, boundary, above))
    error = operand_scale_error(values, torch.zeros(3), torch.ones(3))
    assert torch.equal(error <= 4, torch.tensor([True, True, False]))
    assert error[1].item() == 4.0


def test_scale_below_power_of_two_uses_its_own_exponent():
    below = 1.0 - 2.0 ** -24
    error = _error([1.0, 1.0], [below, below], [below, -below])
    assert torch.equal(error, torch.ones(2, dtype=torch.float64))


def test_zero_and_subnormal_spacing():
    tiny = 2.0 ** -149
    scales = [0.0, -0.0, tiny, -tiny, 2.0 ** -126 - tiny, 2.0 ** -126]
    error = _error([tiny] * len(scales), [-tiny] * len(scales), scales)
    assert torch.equal(error, torch.full((len(scales),), 2.0, dtype=torch.float64))
    assert _error([0.0], [-0.0], [0.0]).item() == 0.0


def test_opposite_signs_and_wide_range_do_not_overflow():
    largest = torch.finfo(torch.float32).max
    error = _error([largest, 0.5], [-largest, -0.5], [largest, 1.0])
    assert torch.equal(error, torch.tensor([2 * (2 ** 24 - 1), 2 ** 23],
                                          dtype=torch.float64))


def test_operand_scale_not_result_scale():
    error = _error([2.0, 0.0], [2.0 + 2.0 ** -22, 2.0 ** -23], [1.0, 8.0])
    assert torch.equal(error, torch.tensor([2.0, 0.125], dtype=torch.float64))


def test_noncontiguous_and_empty_tensors():
    got = _f32([[1.0, 2.0], [4.0, 8.0]]).t()
    ref = torch.nextafter(got, torch.full_like(got, float("inf")))
    error = operand_scale_error(got, ref, got)
    assert error.dtype == torch.float64
    assert error.device.type == "cpu"
    assert torch.equal(error, torch.ones_like(got, dtype=torch.float64))
    assert operand_scale_error(_f32([]), _f32([]), _f32([])).numel() == 0


@pytest.mark.parametrize("position", range(3))
@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_inputs_are_rejected(position, value):
    inputs = [_f32([1.0]) for _ in range(3)]
    inputs[position] = _f32([value])
    with pytest.raises(ValueError, match="finite inputs"):
        operand_scale_error(*inputs)


@pytest.mark.parametrize("position", range(3))
def test_dtype_mismatch_is_rejected(position):
    inputs = [_f32([1.0]) for _ in range(3)]
    inputs[position] = inputs[position].double()
    with pytest.raises(TypeError, match="fp32"):
        operand_scale_error(*inputs)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="matching shapes"):
        operand_scale_error(_f32([1.0]), _f32([1.0]), _f32([1.0, 2.0]))
