# Copyright (c) 2026, SGA framework contributors.
"""V0 — the frozen baseline: naive slice=1 (pack -> allreduce -> scatter).

Semantics mirror the SGA production backend's ``index_slices: 1`` path:

  compact:   pack_selected(grad, idx, buf, factor) -> AR(buf, group) -> buf[:k]
  writeback: index_select(grad, idx, out=buf)      -> AR(buf, group)
             -> scatter_selected(grad, idx, buf) -> None

The gather buffer follows the production contract (persistent, grow-only,
4M-element rounded, per bucket key). Baseline and candidates share the same
``sga.kernels`` kernels so any delta is choreography, not kernel choice.
"""

import torch

from sga.kernels import pack_selected, scatter_selected

_ROUND = 4 << 20  # 4M elements (production _gather_buf rounding)


class TorchPipelineIndexV0:
    """``torch_pipeline_index_0(args)`` — the naive slice=1 baseline."""

    name = "torch_pipeline_index_0"
    version = 0
    slices = 1

    def __init__(self, args):
        # args: SimpleNamespace(emission="compact"|"writeback")
        self.emission = getattr(args, "emission", "compact")
        self._bufs = {}

    # production-compatible optional hook, not needed by the baseline
    def prepare(self, comm_group, device=None):  # noqa: ARG002
        return None

    def _buf(self, key, k, dtype, device):
        buf = self._bufs.get(key)
        cap = -(-k // _ROUND) * _ROUND
        if (buf is None or buf.dtype != dtype or buf.device != device
                or buf.numel() < cap):
            new_cap = cap if buf is None else max(cap, buf.numel())
            buf = torch.empty(new_cap, dtype=dtype, device=device)
            self._bufs[key] = buf
        return buf

    def allreduce_sparse(self, grad_data, support, comm_group,
                         gradient_scaling_factor, reduce_op, key):
        indices = support.idx
        k = indices.numel()
        if k == 0:
            if self.emission == "writeback":
                return None
            return torch.empty(0, dtype=grad_data.dtype,
                               device=grad_data.device)
        buf = self._buf(key, k, grad_data.dtype, grad_data.device)
        sel = buf[:k]
        factor = (float(gradient_scaling_factor)
                  if (reduce_op == torch.distributed.ReduceOp.SUM
                      and gradient_scaling_factor != 1.0) else 1.0)
        if self.emission == "writeback":
            torch.index_select(grad_data, 0, indices, out=sel)
            if factor != 1.0:
                sel *= factor
            torch.distributed.all_reduce(sel, op=reduce_op,
                                         group=comm_group, async_op=True).wait()
            scatter_selected(grad_data, indices, sel)
            return None
        pack_selected(grad_data, indices, sel, factor)
        torch.distributed.all_reduce(sel, op=reduce_op,
                                     group=comm_group, async_op=True).wait()
        return sel


def torch_pipeline_index_0(args):
    """Factory matching the user-facing ``torch_pipeline_index_N(args)`` form."""
    return TorchPipelineIndexV0(args)
