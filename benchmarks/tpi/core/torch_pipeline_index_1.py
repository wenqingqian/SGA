# Copyright (c) 2026, SGA framework contributors.
"""V1 — corrected slice=2 overlap choreography.

Three changes over the naive path with the same kernels and wire bytes:
a twin high-priority NCCL PG for the two slice allreduces, slice 1's pack
on a side stream launched inside slice 0's allreduce window, and an event
join before the second allreduce. The split is even in index space.
"""

import torch

from sga.kernels import pack_selected, scatter_selected

_ROUND = 4 << 20
_WARMUP_ELEMS = 8 << 20  # production _TWIN_WARMUP_ELEMS


class TorchPipelineIndexV1:
    """``torch_pipeline_index_1(args)`` — S2X corrected slice=2 overlap."""

    name = "torch_pipeline_index_1"
    version = 1
    slices = 2

    def __init__(self, args):
        # args: SimpleNamespace(emission=..., split=0.5 optional)
        self.emission = getattr(args, "emission", "compact")
        self.split = float(getattr(args, "split", 0.5))
        self._bufs = {}
        self._twin = None
        self._side = None

    def prepare(self, comm_group, device=None):
        """Eagerly create + warm the twin high-priority PG (twin mode)."""
        if comm_group is None or self._twin is not None:
            return
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_backend(comm_group) == "nccl"):
            from torch.distributed import ProcessGroupNCCL
            dev = device if device is not None else torch.device(
                "cuda", torch.cuda.current_device())
            opts = ProcessGroupNCCL.Options()
            opts.is_high_priority_stream = True
            ranks = torch.distributed.get_process_group_ranks(comm_group)
            twin = torch.distributed.new_group(
                ranks=ranks, backend="nccl", pg_options=opts, device_id=dev)
            big = torch.zeros(_WARMUP_ELEMS, dtype=torch.float32, device=dev)
            torch.distributed.all_reduce(big, group=twin)
            small = torch.zeros(1, dtype=torch.float32, device=dev)
            torch.distributed.all_reduce(small, group=twin)
            torch.cuda.synchronize(dev)
            self._twin = twin

    def _buf(self, key, k, dtype, device):
        buf = self._bufs.get(key)
        cap = -(-k // _ROUND) * _ROUND
        if (buf is None or buf.dtype != dtype or buf.device != device
                or buf.numel() < cap):
            new_cap = cap if buf is None else max(cap, buf.numel())
            buf = torch.empty(new_cap, dtype=dtype, device=device)
            self._bufs[key] = buf
        return buf

    def _group_for(self, comm_group):
        return self._twin if self._twin is not None else comm_group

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
        group = self._group_for(comm_group)
        factor = (float(gradient_scaling_factor)
                  if (reduce_op == torch.distributed.ReduceOp.SUM
                      and gradient_scaling_factor != 1.0) else 1.0)
        h = int(k * self.split)
        side = self._side
        if side is None:
            side = self._side = torch.cuda.Stream()
        main = torch.cuda.current_stream()

        if self.emission == "writeback":
            torch.index_select(grad_data, 0, indices[:h], out=buf[:h])
            if factor != 1.0:
                buf[:h] *= factor
            w0 = torch.distributed.all_reduce(
                buf[:h], op=reduce_op, group=group, async_op=True)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                torch.index_select(grad_data, 0, indices[h:], out=buf[h:k])
                if factor != 1.0:
                    buf[h:k] *= factor
            ev = torch.cuda.Event()
            ev.record(side)
            main.wait_event(ev)
            w1 = torch.distributed.all_reduce(
                buf[h:k], op=reduce_op, group=group, async_op=True)
            w0.wait()
            scatter_selected(grad_data, indices[:h], buf[:h])  # under AR1
            w1.wait()
            scatter_selected(grad_data, indices[h:], buf[h:k])
            return None

        pack_selected(grad_data, indices[:h], buf[:h], factor)
        w0 = torch.distributed.all_reduce(
            buf[:h], op=reduce_op, group=group, async_op=True)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            pack_selected(grad_data, indices[h:], buf[h:k], factor)
        ev = torch.cuda.Event()
        ev.record(side)
        main.wait_event(ev)
        w1 = torch.distributed.all_reduce(
            buf[h:k], op=reduce_op, group=group, async_op=True)
        w0.wait()
        w1.wait()
        return buf[:k]


def torch_pipeline_index_1(args):
    """Factory matching the user-facing ``torch_pipeline_index_N(args)`` form."""
    return TorchPipelineIndexV1(args)
