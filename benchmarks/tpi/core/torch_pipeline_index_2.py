# Copyright (c) 2026, SGA framework contributors.
"""V2 — concurrent dual-PG slice choreography.

V1 pipelines the slice allreduces on one twin PG and still pays the
per-collective split cost twice. V2 issues two half allreduces concurrently
on two independent high-priority twin PGs from dedicated streams. pack1
hides under the first allreduce. Writeback scatters run only after all
allreduces are launched and joined. Generalized to s slices as
pairwise-concurrent waves: chunk i goes to twin[i % 2] on stream[i % 2].
Later packs are paced by the previous same-parity allreduce completion.
"""

import torch

from sga.kernels import pack_selected, scatter_selected

_ROUND = 4 << 20
_WARMUP_ELEMS = 8 << 20  # production _TWIN_WARMUP_ELEMS


class TorchPipelineIndexV2:
    """``torch_pipeline_index_2(args)`` — concurrent dual-PG slices."""

    name = "torch_pipeline_index_2"
    version = 2

    def __init__(self, args):
        self.emission = getattr(args, "emission", "compact")
        self.slices = int(getattr(args, "slices", 2))
        self._bufs = {}
        self._twins = None
        self._ar_streams = None
        self._side = None

    # ------------------------------------------------------------------ setup
    def prepare(self, comm_group, device=None):
        """Eagerly create + warm BOTH high-priority twin PGs, fixed order."""
        if comm_group is None or self._twins is not None:
            return
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_backend(comm_group) == "nccl"):
            from torch.distributed import ProcessGroupNCCL
            dev = device if device is not None else torch.device(
                "cuda", torch.cuda.current_device())
            ranks = torch.distributed.get_process_group_ranks(comm_group)
            twins = []
            for _ in range(2):  # ALL ranks: same creation order (deadlock
                # rule) — twin0 first, twin1 second, always
                opts = ProcessGroupNCCL.Options()
                opts.is_high_priority_stream = True
                twin = torch.distributed.new_group(
                    ranks=ranks, backend="nccl", pg_options=opts,
                    device_id=dev)
                big = torch.zeros(_WARMUP_ELEMS, dtype=torch.float32,
                                  device=dev)
                torch.distributed.all_reduce(big, group=twin)
                small = torch.zeros(1, dtype=torch.float32, device=dev)
                torch.distributed.all_reduce(small, group=twin)
                torch.cuda.synchronize(dev)
                twins.append(twin)
            self._twins = twins
            self._ar_streams = [torch.cuda.Stream(), torch.cuda.Stream()]

    def _buf(self, key, k, dtype, device):
        buf = self._bufs.get(key)
        cap = -(-k // _ROUND) * _ROUND
        if (buf is None or buf.dtype != dtype or buf.device != device
                or buf.numel() < cap):
            new_cap = cap if buf is None else max(cap, buf.numel())
            buf = torch.empty(new_cap, dtype=dtype, device=device)
            self._bufs[key] = buf
        return buf

    # ------------------------------------------------------------- main entry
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
        factor = (float(gradient_scaling_factor)
                  if (reduce_op == torch.distributed.ReduceOp.SUM
                      and gradient_scaling_factor != 1.0) else 1.0)
        s = max(1, self.slices)
        twins = self._twins
        if twins is None or s == 1:  # unprepared / s=1: plain single AR
            group = twins[0] if twins is not None else comm_group
            if self.emission == "writeback":
                torch.index_select(grad_data, 0, indices, out=buf[:k])
                if factor != 1.0:
                    buf[:k] *= factor
                torch.distributed.all_reduce(
                    buf[:k], op=reduce_op, group=group, async_op=True).wait()
                scatter_selected(grad_data, indices, buf[:k])
                return None
            pack_selected(grad_data, indices, buf[:k], factor)
            torch.distributed.all_reduce(
                buf[:k], op=reduce_op, group=group, async_op=True).wait()
            return buf[:k]

        bnds = [(i * k // s, (i + 1) * k // s) for i in range(s)]
        main = torch.cuda.current_stream()
        side = self._side
        if side is None:
            side = self._side = torch.cuda.Stream()
        ar_s = self._ar_streams

        def pack(lo, hi):
            if self.emission == "compact":
                pack_selected(grad_data, indices[lo:hi], buf[lo:hi], factor)
            else:
                torch.index_select(grad_data, 0, indices[lo:hi],
                                   out=buf[lo:hi])
                if factor != 1.0:
                    buf[lo:hi] *= factor

        # launch every AR before any join (order rule: no wb scatter may
        # sit between AR launches. Work.wait() below is stream-order)
        ar_done = [None] * s
        pack_ready = [None] * s
        for i in range(s):
            lo, hi = bnds[i]
            if i == 0:
                pack(lo, hi)                      # pack0 on main
                e = torch.cuda.Event()
                e.record(main)
                pack_ready[0] = e
            elif i == 1:
                side.wait_stream(main)            # after pack0
                with torch.cuda.stream(side):
                    pack(lo, hi)
                    e = torch.cuda.Event()
                    e.record(side)
                pack_ready[1] = e
            else:
                # paced: wait the previous SAME-PARITY AR to finish so this
                # pack does not eat the current AR window's HBM bandwidth
                side.wait_event(ar_done[i - 2])
                with torch.cuda.stream(side):
                    pack(lo, hi)
                    e = torch.cuda.Event()
                    e.record(side)
                pack_ready[i] = e
            p = i % 2
            ar_s[p].wait_event(pack_ready[i])
            with torch.cuda.stream(ar_s[p]):
                w = torch.distributed.all_reduce(
                    buf[lo:hi], op=reduce_op, group=twins[p],
                    async_op=True)
                w.wait()
                e = torch.cuda.Event()
                e.record(ar_s[p])
            ar_done[i] = e
        # join: main waits every AR stream before any scatter / return
        for e in ar_done:
            main.wait_event(e)
        if self.emission == "writeback":
            for lo, hi in bnds:
                scatter_selected(grad_data, indices[lo:hi], buf[lo:hi])
            return None
        return buf[:k]


def torch_pipeline_index_2(args):
    """Factory matching the user-facing ``torch_pipeline_index_N(args)`` form."""
    return TorchPipelineIndexV2(args)
