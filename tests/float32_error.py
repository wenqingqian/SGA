"""Exact operand-scale fp32 error measurement for kernel tests."""

import torch


def operand_scale_error(got, ref, op_scale):
    """Return absolute error in fp32 spacings at ``abs(op_scale)``.

    Normal binades have spacing 2**(exponent - 127 - 23); zero and
    subnormals have spacing 2**-149. Exponent extraction uses the fp32
    bits, not a rounded logarithm. Subtraction and division use fp64,
    including for results on opposite sides of a binade or zero.
    Inputs must be finite fp32 tensors with matching shapes and devices.
    """
    if any(t.dtype != torch.float32 for t in (got, ref, op_scale)):
        raise TypeError("operand-scale error requires fp32 tensors")
    if got.shape != ref.shape or got.shape != op_scale.shape:
        raise ValueError("operand-scale error requires matching shapes")
    if got.device != ref.device or got.device != op_scale.device:
        raise ValueError("operand-scale error requires matching devices")
    if not all(bool(torch.isfinite(t).all()) for t in (got, ref, op_scale)):
        raise ValueError("operand-scale error requires finite inputs")
    exponent = (op_scale.contiguous().view(torch.int32) >> 23) & 0xFF
    spacing = torch.ldexp(
        torch.ones_like(op_scale, dtype=torch.float64),
        exponent.clamp_min(1) - 150,
    )
    return (got.double() - ref.double()).abs() / spacing
