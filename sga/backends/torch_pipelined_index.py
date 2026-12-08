# Copyright (c) 2026, SGA framework contributors.
"""Index-form pipelined sparse allreduce backend (the unified torch path).

One backend, two transport modes chosen by ``high_priority_group``:

- ``false``: collectives run on the training world's existing
  DP-CP group — the legacy ``indexed_sparse`` transport. With the default
  ``index_slices: 2`` the split is the bucket-midpoint partition
  (``support.split``).
- ``true`` (default): collectives run on a twin NCCL process group over the same
  ranks created with ``ProcessGroupNCCL.Options(is_high_priority_stream=
  True)`` — the legacy ``pipelined_idx_sorted`` transport (compact payloads
  do not queue behind the training stream's communicator). The
  ``concurrent`` schedule below adds a second twin.

EMISSION (``sga_backend_emission``, default ``auto`` -> compact here):
how the sparse allreduce hands its result to the optimizer.

- ``compact`` (the inherent default): the pack is a fused gather+zero+scale
  Triton kernel into a persistent grow-only compact buffer, the allreduce
  runs on that buffer, and the communicated values STAY there —
  ``allreduce_sparse`` returns the values view and never writes the full
  grad buffer back (the zero store inside pack establishes the
  buffer-state invariant at grad_sync time; clip/grad_correct consume
  (idx, values) via the engine's compact branches).
- ``writeback``: the historical choreography (the pre-compact form; the
  end state is bitwise-equal to the nccl backend's within the dist
  suite's 2-rank scope — the mechanism itself differs) — pure-read
  ``index_select`` gather,
  payload-only scale, pipelined allreduce, ``scatter_selected`` writes the
  communicated values back into the dense grad buffer; the optimizer's
  masked kernel reads them there and does the selective clear post-commit.
  The engine's deterministic compact grad-norm reverts to the masked
  atomic path with it.

LAYOUT (``sga_backend_layout``, the er|eb|bb taxonomy; 'auto' derives
er for element-granular selection and bb for block-granular — the
historical routing): which index form this backend transports.

- ``er``/``eb``: the element idx path. eb's selection is block-
  structured but its mask compacted to element indices IS the same wire
  form as er's (only the idx distribution differs), so both ride the
  paths below unchanged — including compact emission for eb (the
  consumers are element-granular either way).
- ``bb``: the block path (``_allreduce_sparse_block``) — one payload
  lane per block-head element, gathered/scattered by the mask-guarded
  block Triton kernels; writeback emission only. Dispatch is driven by
  the LAYOUT (never by block_size directly): a block-structured
  selection may legitimately transport as elements (eb).

SCHEDULE (``schedule_request`` -> ``resolved_schedule``, serial|
concurrent): how the element path orders the per-slice packs and
allreduces. ``concurrent`` is taken only when it is requested, the twin
pair and its streams are prepared, the layout is er/eb and
``index_slices == 2``; every other state resolves to ``serial``.
``prepare()`` builds the pair and the streams only under that
configuration. The compact path keeps the values in the buffer; the
writeback path under the same schedule gathers, transfers and scatters
back per slice.

- ``serial``: one allreduce in flight. Slice i+1's pack on the calling
  stream overlaps slice i's transfer, and every slice rides the same
  twin — a transfer starts only once the previous one finished.
- ``concurrent``: the selected set splits evenly, ``[(0, k//2), (k//2,
  k)]``. Slice 0 is packed on the calling stream and slice 1 on the side
  stream; slice p's allreduce runs on twin p from allreduce stream p.
  Both transfers are in flight together and the calling stream joins
  them once both are enqueued. Its costs are a second twin resident per
  GPU for the life of the process and the pair's fixed creation order
  on every rank.

JOIN (``join_request`` -> ``step_join``, eager|deferred|optimizer): where a
grad_sync waits for the compact allreduces. ``deferred`` needs the
``concurrent`` schedule AND compact emission: every bucket of the sync is
launched before the first join (``allreduce_sparse_deferred``), so a later
bucket's packs overlap an earlier bucket's transfers, and
``join_pending()`` orders them all onto the consumer stream before the sync
returns. ``optimizer``
(default) withholds the join across the optimizer entry only when the engine
proves its per-block optimizer capability; otherwise concurrent communication
is joined at sync end with an explicit fallback diagnostic. The writeback path
has no deferred form — it scatters its values back and joins at the call's
return.

Twin-mode runtime gates (probed via the optional ``validate_runtime`` /
``prepare`` hooks, only active when ``high_priority_group`` is true):

- Topology: pipeline/tensor/context/expert parallel sizes all 1.
  ``new_group`` is a world collective every rank must enter in one
  deterministic global order; provable only under a single DP-CP group
  spanning the whole world (see ``validate_runtime``).

The twin group is created EAGERLY by ``prepare()`` at attach time —
symmetrically on every rank, the concurrent pair always as index 0 then
index 1, BEFORE the training loop's allocator expansion — and each twin
is finished with a dummy warmup allreduce pair (one op sized at/above the
largest production slice, one 1-element op) so every lazily created NCCL
structure (transport connects, channel buffers, the priority stream) is
built at the process's cleanest memory moment.
``SGA_COMM_WARMUP=0`` disables the warmup (diagnostics / emergency
bypass); it must be set identically on every rank.
"""

import os

import torch

from sga.backends import COMM_WARMUP_ENV
from sga.backends.aligned_ranges import build_aligned_ranges
from sga.config import get_args
from sga.kernels import (gather_selected_blocks, pack_selected,
                         scatter_selected, scatter_selected_blocks)
from sga.plugins import resolve_emission
from sga import backend_timer

# Emergency/diagnostic bypass for the twin-PG warmup. Parsed as exactly "1"
# (the unset default); any OTHER value disables the warmup. Must be set
# identically on every rank: ranks that skip the warmup's blocking
# allreduce while the rest enter it deadlock the job inside NCCL at attach.
_WARMUP_ENV = COMM_WARMUP_ENV
# 8M fp32 elements = 32MB: at/above the largest single-slice allreduce in
# production (buckets ~40M elements × 40% support / 2 slices ≈ 8M), so the
# warmup connects every NCCL channel the real path will ever use. Assumed
# geometry — NOT scaled with self._slices (sized for the default
# index_slices=2): with index_slices=1 the largest production slice is
# ~16M elems and the first real allreduce exceeds this warmup op.
_TWIN_WARMUP_ELEMS = 8 << 20
# Schedule names: the vocabulary of ``schedule_request`` and
# ``resolved_schedule``.
_SCHEDULES = ("serial", "concurrent")
# Slices the concurrent schedule runs, twins per pair, and allreduce
# streams built with them.
_CONCURRENT_SLICES = 2
# Resolved element layouts; 'auto' cannot tell the element path from the
# block path at prepare() time.
_ELEMENT_LAYOUTS = ("er", "eb")
# Join requests: the vocabulary of ``join_request``.
_JOINS = ("eager", "deferred", "optimizer")


def _record(stream):
    """Event recorded on ``stream``; None when ``stream`` is None."""
    if stream is None:
        return None
    event = torch.cuda.Event()
    event.record(stream)
    return event


class CompactLaunch:
    """One launched compact sparse allreduce, not yet joined.

    ``values`` is the ``buf[:k]`` view and ``bounds[p]`` slice p's
    ``[lo, hi)`` segment of it. ``ar_done[p]`` completes once slice p's
    pack and allreduce are done (None for an empty slice);
    ``pack_ready[p]`` completes only the gather/zero stores;
    ``side_done`` aliases the side pack event and contains no AR dependency. Events are recorded on the stream that produced the data, and
    a slice's pack zeroes its selected coordinates of the dense grad
    buffer on the stream that packed it: a consumer on another stream
    waits on the events it depends on before reading ``values`` or the
    dense buffer.
    """

    __slots__ = ("values", "bounds", "pack_ready", "ar_done", "side_done",
                 "_support", "_ranges", "_block_ranges", "refs", "_release")

    def __init__(self, values, bounds, ar_done, side_done, support,
                 pack_ready=(), refs=(), release=None):
        self.values = values
        self.bounds = bounds
        self.pack_ready = pack_ready
        self.refs = refs
        self._release = release
        self.ar_done = ar_done
        self.side_done = side_done
        self._support = support
        self._ranges = None
        self._block_ranges = None

    @property
    def ranges(self) -> tuple:
        """Aligned dense ranges covering the bucket (an empty launch: one
        dependency-free range). Reading them synchronizes the device for
        the cut coordinates; raises ValueError when a slice or a range is
        empty."""
        if self._ranges is None:
            self._ranges = build_aligned_ranges(self._support, self.bounds)
        return self._ranges

    @property
    def block_ranges(self) -> tuple:
        """Ranges with geometric compact intervals for block-clip norms.

        This is a separate lazy path so global clipping never pays for the
        geometric lookup. Communication bounds and event dependencies are
        identical to ``ranges``.
        """
        if self._block_ranges is None:
            self._block_ranges = self._support.clip_ranges(self.bounds)
        return self._block_ranges

    @staticmethod
    def _wait(events, stream):
        events = tuple(e for e in events if e is not None)
        if events:
            stream = stream if stream is not None else torch.cuda.current_stream()
            for event in events:
                stream.wait_event(event)

    def wait_packed(self, stream=None):
        """Wait only for gather/zero stores, never for an allreduce."""
        self._wait(self.pack_ready, stream)

    def wait_values(self, stream=None):
        """Order a values consumer after all slices' allreduces."""
        self._wait(self.ar_done, stream)
        return self.values

    def join(self, stream=None):
        """Drain onto the consumer stream; subsequent reuse is stream ordered."""
        self.wait_packed(stream)
        self.wait_values(stream)
        if self._release is not None:
            self._release()
            self._release = None
        return self.values


class TorchPipelinedIndexBackend:
    """Consumes the canonical sorted-idx form of a bucket's support."""

    consumes = "idx"
    inherent_emission = "compact"
    # bb-layout transport form: torch routes block heads through the
    # mask-guarded block Triton kernels (read by the engine's
    # activation-time materialization and the attach alignment gate).
    block_form = "block_idx"

    def __init__(self):
        args = get_args()
        # Emission switch: how the sparse allreduce hands its result to
        # the optimizer. 'auto' (the flag default) resolves to this
        # backend's inherent compact form; explicit 'writeback' restores
        # the historical choreography (see allreduce_sparse). The resolved
        # instance attribute is what the engine routes on.
        emission = args.sga_backend_emission
        if emission not in (None, "auto", "compact", "writeback"):
            # Direct-construction backstop (argparse choices own the flag
            # routes): a bogus spelling would run the compact pack/zeros
            # data path while the engine routed writeback — silently
            # dropping the communicated gradients.
            raise ValueError(
                "sga_backend_emission must be auto|compact|writeback "
                f"(got {emission!r})")
        self.emission = resolve_emission(emission, self.inherent_emission)
        # Layout: dispatch key for the transport form. Raw
        # value — config validation resolved 'auto' onto the args
        # singleton before construction on the build_engine route, so
        # production always sees er|eb|bb here; the dispatch-time
        # support-based belt below covers unvalidated direct-construction
        # namespaces. The engine routes on this public attribute (the
        # emission precedent) instead of re-reading the config key.
        self.layout = args.sga_backend_layout
        self._hiprio = bool(args.sga_backend_high_priority_group)
        s = args.sga_backend_index_slices
        if not isinstance(s, int) or isinstance(s, bool) or s < 1:
            raise ValueError(f"index_slices must be an int >= 1, got {s!r}")
        self._slices = s
        request = args.sga_backend_schedule or "concurrent"
        if request not in _SCHEDULES:
            raise ValueError(
                f"sga_backend_schedule must be serial|concurrent "
                f"(got {request!r})")
        self.schedule_request = request
        self.resolved_schedule = _SCHEDULES[0]
        join = args.sga_backend_join or "optimizer"
        if join not in _JOINS:
            raise ValueError(
                f"sga_backend_join must be eager|deferred|optimizer (got {join!r})")
        self.join_request = join
        self.step_join = False
        self._gather_bufs: dict = {}  # bucket key -> persistent compact buffer
        # comm_group -> twin high-priority group. Keyed by the group OBJECT
        # with a strong reference held on both sides (an id() key could
        # collide after a source group is released and Python reuses its
        # id). Populated only by prepare() — eagerly, never inside the sync
        # path, and only in twin mode.
        self._twins: dict = {}
        # comm_group -> the pair's second twin, set by prepare() next to
        # the primary in _twins.
        self._twin_alt: dict = {}
        # Allreduce streams (one per slice) and the side stream, built by
        # prepare() together with the pair; None before that.
        self._ar_streams = None
        self._side = None
        # Events of the launches join_pending() still owes.
        self._pending: list = []
        self.pending_handles: dict = {}
        self._require_supported()

    def _require_supported(self) -> None:
        """Refuse a schedule or join request its dependencies do not hold;
        the constructor and ``validate_runtime`` share this check.

        An 'auto' layout passes the schedule requirement: only config
        validation can resolve it, and it has done so before the backend
        is built on the production route.
        """
        if self.schedule_request == "concurrent" and not (
                self._hiprio and self._slices == _CONCURRENT_SLICES
                and self.emission in ("compact", "writeback")
                and self.layout != "bb"):
            raise ValueError(
                "sga_backend_schedule: concurrent needs "
                "sga_backend_high_priority_group true, "
                "sga_backend_index_slices 2 and an er/eb element layout "
                "(the validated-optimal form additionally uses compact "
                "emission); got sga_backend_high_priority_group="
                f"{self._hiprio}, sga_backend_index_slices={self._slices}, "
                f"sga_backend_emission={self.emission!r}, "
                f"sga_backend_layout={self.layout!r}. Use "
                "sga_backend_schedule: serial for other settings.")
        if ((self.join_request in ("deferred", "optimizer")
                 and self.schedule_request != "concurrent")
                or (self.join_request == "deferred" and backend_timer.active())):
            raise ValueError(
                "sga_backend_join: deferred needs sga_backend_schedule: "
                "concurrent (deferred also needs no sga_backend_timer); got "
                f"sga_backend_schedule={self.schedule_request!r}, "
                f"sga_backend_timer active={backend_timer.active()}. Use "
                "sga_backend_join: eager.")
        if (self.join_request in ("deferred", "optimizer")
                and self.emission != "compact"):
            raise ValueError(
                "sga_backend_join: deferred/optimizer needs compact emission "
                f"(got {self.emission!r}): the writeback path scatters its "
                "values back and joins at the call's return. Use "
                "sga_backend_join: eager.")

    # ------------------------------------------------------------- schedule

    def resolve_schedule(self) -> str:
        """Re-evaluate ``resolved_schedule`` and ``step_join`` from the
        backend's current state and return the schedule. ``prepare()`` does
        this itself; call it after wiring twins or streams in by hand."""
        self.resolved_schedule = self._resolve(
            any(g in self._twins for g in self._twin_alt))
        self.step_join = (self.join_request in ("deferred", "optimizer")
                          and self.resolved_schedule == "concurrent"
                          and self.emission == "compact")
        return self.resolved_schedule

    def _concurrent_configured(self) -> bool:
        """The request and the config-side prerequisites hold: the only
        state under which prepare() builds the pair."""
        return (self.schedule_request == "concurrent"
                and self.emission in ("compact", "writeback")
                and self.layout in _ELEMENT_LAYOUTS
                and self._slices == _CONCURRENT_SLICES)

    def _resolve(self, pair_ready: bool) -> str:
        """The schedule for a group whose pair is (not) in place."""
        streams = self._ar_streams is not None and self._side is not None
        concurrent = self._concurrent_configured() and pair_ready and streams
        return "concurrent" if concurrent else "serial"

    # ------------------------------------------------- transport selection

    def prepare(self, comm_group, device=None) -> None:
        """Eagerly create the twin high-priority NCCL group (twin mode
        only) and force its lazy NCCL setup now; under the concurrent
        schedule's configuration also its second twin and the streams.

        Optional engine hook, called once per distinct DP-CP group at attach
        time — symmetrically on every rank (DDP attaches identically
        everywhere), before any training-loop allocation expands the caching
        allocator. See the module docstring for why creation and the warmup
        collective cannot be left to first use. ``device`` is the bucket
        grad-buffer device (the ground truth the sparse collectives will run
        on); without it the current CUDA device is used.

        Non-NCCL groups (gloo, CPU unit tests) keep the plain group: the
        priority stream is a perf knob with no correctness content.
        """
        if not self._hiprio or comm_group is None or comm_group in self._twins:
            return
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_backend(comm_group) == "nccl"):
            dev = device if device is not None else torch.device(
                "cuda", torch.cuda.current_device())
            if dev.type != "cuda":
                raise ValueError(
                    f"twin NCCL group needs a cuda device, got {dev}")
            flag = os.environ.get(_WARMUP_ENV, "1")  # exactly "1" enables
            rank = torch.distributed.get_rank()
            ranks = torch.distributed.get_process_group_ranks(comm_group)

            def new_twin(index: int):
                opts = torch.distributed.ProcessGroupNCCL.Options()
                opts.is_high_priority_stream = True
                twin = torch.distributed.new_group(
                    ranks=ranks, backend="nccl", pg_options=opts,
                    device_id=dev)
                if flag == "1":
                    self._warm_up_twin(twin, dev, flag, index)
                return twin

            # Only after a successful warmup: a half-initialized twin that
            # later collectives could pick up is strictly worse than dying
            # at attach.
            self._twins[comm_group] = new_twin(0)
            if flag != "1" and rank == 0:
                print(f"[SGA] WARNING: {_WARMUP_ENV}={flag} disables the "
                      "twin-PG warmup; the backend stays pipelined and "
                      "NCCL lazy init at first collective is back in "
                      "effect (diagnostic bypass)",
                      flush=True)
            # Twin 1 strictly after twin 0 on every rank. The gate is
            # config-derived, so no rank can diverge in the creation order.
            if self._concurrent_configured():
                self._twin_alt[comm_group] = new_twin(1)
                self._ar_streams = tuple(torch.cuda.Stream(device=dev)
                                         for _ in range(_CONCURRENT_SLICES))
                self._side = torch.cuda.Stream(device=dev)
                if rank == 0:
                    print("[SGA] torch_pipelined_index schedule={} "
                          "(request={}, emission={}, layout={}, "
                          "index_slices={})".format(
                              self.resolve_schedule(), self.schedule_request,
                              self.emission, self.layout, self._slices),
                          flush=True)
                else:
                    self.resolve_schedule()
        else:
            self._twins[comm_group] = comm_group

    def _warm_up_twin(self, twin, device, flag, index: int) -> None:
        """Build every lazily-created NCCL structure of twin ``index`` at
        attach time.

        new_group creates only the comm object: transport connects, channel
        buffers, and the priority stream appear at the FIRST collective.
        The blocking ops + synchronize also turn a sticky CUDA error into an
        immediate, well-located failure. ``flag`` is the resolved
        ``_WARMUP_ENV`` value, echoed on rank 0 so a rank with a divergent
        export is visible in the logs.
        """
        rank = torch.distributed.get_rank()
        try:
            free0, _total = torch.cuda.mem_get_info(device)
            big = torch.zeros(_TWIN_WARMUP_ELEMS, dtype=torch.float32,
                              device=device)
            torch.distributed.all_reduce(big, group=twin)
            small = torch.zeros(1, dtype=torch.float32, device=device)
            torch.distributed.all_reduce(small, group=twin)
            torch.cuda.synchronize(device)
        except Exception as e:
            raise RuntimeError(
                "torch_pipelined_index twin-PG warmup failed at attach "
                "(the process's cleanest memory moment). Diagnostic only: "
                f"setting {_WARMUP_ENV}=0 bypasses the warmup, which "
                "returns the NCCL lazy init at first collective; the "
                "memory-safe path is high_priority_group: false") from e
        if rank == 0:
            free1, total = torch.cuda.mem_get_info(device)
            print(f"[SGA] twin-PG[{index}] warmup on {device} "
                  f"({_WARMUP_ENV}={flag}): "
                  f"{(free0 - free1) / 2**20:.0f}MB free-memory delta "
                  "during warmup "
                  f"(free {free1 / 2**30:.2f}/{total / 2**30:.2f}GB)",
                  flush=True)

    def validate_runtime(self, args) -> None:
        """Config-time requirements of this backend (invoked generically by
        sga.runtime.build_engine via the optional ``validate_runtime``
        hook probe): the schedule and join requests against their
        dependencies in every mode, then — twin mode only — the topology
        gates."""
        self._require_supported()
        if not self._hiprio:
            return

        def _require(cond, why):
            if not cond:
                raise ValueError(f"torch_pipelined_index (high_priority_"
                                 f"group: true) requires {why}")

        # new_group is a WORLD collective that every rank — member or not —
        # must enter in one deterministic global order; with a single DP-CP
        # group every rank issues the identical creation call, and anything
        # else (multiple pipeline stages' data groups, tensor/context
        # shards, expert-parallel data groups with diverging per-rank bucket
        # counts) is refused here instead of hanging in a half-ordered
        # new_group.
        _require(getattr(args, "pipeline_model_parallel_size", 1) == 1,
                 "pipeline_model_parallel_size == 1 (its twin high-priority "
                 "NCCL communicator over the DP-CP ranks is only order-safe "
                 "under the single-pipe phase calendar)")
        _require(getattr(args, "tensor_model_parallel_size", 1) == 1,
                 "tensor_model_parallel_size == 1 (single DP-CP group: every "
                 "world rank must share one sparse communicator)")
        _require(getattr(args, "context_parallel_size", 1) == 1,
                 "context_parallel_size == 1 (single DP-CP group: every "
                 "world rank must share one sparse communicator)")
        _require(getattr(args, "expert_model_parallel_size", 1) == 1,
                 "expert_model_parallel_size == 1 (expert ranks form separate "
                 "data-parallel groups and per-rank expert bucket counts "
                 "diverge)")
    # ------------------------------------------------------------- the sync

    def _gather_buf(self, key: int, k: int, dtype, device) -> torch.Tensor:
        # Grow-only, rounded up to 4M elements (16MB fp32): exact-size
        # reallocation on every selected-count change (including shrinks)
        # re-triggers the allocator map/unmap storms the persistent-buffer
        # discipline exists to avoid. Slices below are bounded by k anyway.
        buf = self._gather_bufs.get(key)
        cap = -(-(k) // (4 << 20)) * (4 << 20)
        if (buf is None or buf.dtype != dtype or buf.device != device
                or buf.numel() < cap):
            new_cap = cap if buf is None else max(cap, buf.numel())
            buf = torch.empty(new_cap, dtype=dtype, device=device)
            self._gather_bufs[key] = buf
        return buf

    def _group_for(self, comm_group):
        """The group the sparse collectives run on: the eager twin in twin
        mode (kept plain for non-NCCL groups / any group prepare was never
        called on — e.g. comm_group None in CPU unit tests); the given
        group itself in plain mode."""
        if comm_group is None:
            return None
        return self._twins.get(comm_group, comm_group)

    def _bounds(self, support, k):
        """(lo, hi) index ranges into ``support.idx`` per slice.

        Plain mode with the default 2 slices uses the bucket-midpoint split
        (``support.split``). Everything else splits the selected set evenly
        (``i*k//s``).
        """
        if not self._hiprio and self._slices == 2:
            n0 = support.split
            return [(0, n0), (n0, k)]
        s = self._slices
        return [(i * k // s, (i + 1) * k // s) for i in range(s)]

    def _allreduce_sparse_block(self, grad_data, support, comm_group,
                                gradient_scaling_factor, reduce_op, key):
        """Block-granular writeback sync (sga_backend_layout bb).

        Each block-idx entry heads a contiguous x-element run; the payload
        packs k_blocks*x slots whose lanes are mask-guarded (tail-short
        blocks contribute zeros — allreduce-neutral, and identical on
        every rank since all ranks hold the same verified mask). Slices
        pipeline over BLOCK counts (the default 2-slice plain mode splits
        at the bucket midpoint in block space, ``support.block_split``).
        The reduced values scatter back into the dense grad on the same
        lane mask (writeback contract: returns None; the optimizer's
        masked path reads them there and clears post-commit).

        Config validation refuses compact emission for block supports (the
        compact consumers — merge-join, compact norm — are
        element-granular); the raise below is the direct-construction
        belt.
        """
        if self.emission != "writeback":
            raise ValueError(
                "torch_pipelined_index: layout bb (block transport) runs "
                "writeback emission only — the compact consumers are "
                "element-granular; set sga_backend_emission=writeback or "
                "layout eb (element transport)")
        x = int(support.block_size)
        if x == 1:
            # bb + block_size 1 is a config-refused degenerate; the belt
            # keeps a directly-constructed support from silently riding
            # the element idx through the block payload path.
            raise ValueError(
                "torch_pipelined_index: the block path needs "
                "block_size > 1 (layout bb); layout er/eb route the "
                "element idx path")
        blk = support.block_idx
        kb = blk.numel()
        if kb == 0:
            return None
        gather_buf = self._gather_buf(key, kb * x, grad_data.dtype,
                                      grad_data.device)
        group = self._group_for(comm_group)
        factor = (float(gradient_scaling_factor)
                  if (reduce_op == torch.distributed.ReduceOp.SUM
                      and gradient_scaling_factor != 1.0) else 1.0)
        if not self._hiprio and self._slices == 2:
            n0 = support.block_split
            bounds = [(0, n0), (n0, kb)]
        else:
            s = self._slices
            bounds = [(i * kb // s, (i + 1) * kb // s) for i in range(s)]

        # One allreduce in flight at a time (same overlap choreography as
        # the element path): slice i+1's gather touches grad/buffer memory
        # disjoint from slice i's in-flight transfer.
        prev = None  # (work, block_idx slice, payload slice)
        for lo, hi in bounds:
            if hi <= lo:
                continue
            bidx = blk[lo:hi]
            sel = gather_buf[lo * x:hi * x]
            gather_selected_blocks(grad_data, support.mask_u8, bidx, sel,
                                   x, factor)
            if prev is not None:
                prev[0].wait()
                scatter_selected_blocks(grad_data, support.mask_u8,
                                        prev[1], prev[2], x)
            prev = (torch.distributed.all_reduce(
                sel, op=reduce_op, group=group, async_op=True), bidx, sel)
        if prev is not None:
            prev[0].wait()
            scatter_selected_blocks(grad_data, support.mask_u8,
                                    prev[1], prev[2], x)
        return None

    def allreduce_sparse(self, grad_data: torch.Tensor, support, comm_group,
                         gradient_scaling_factor: float, reduce_op,
                         key: int):
        """Timer shell over ``_allreduce_sparse_impl`` (see its docstring
        for the emission/layout contract). The whole impl body is the
        timed region — the pack/scatter that overlaps the transfer is
        part of the comm process; index generation and the optimizer's
        consumption sit outside this call."""
        token = backend_timer.begin()
        try:
            return self._allreduce_sparse_impl(
                grad_data, support, comm_group, gradient_scaling_factor,
                reduce_op, key)
        finally:
            # n_selected = the raw cached field, NOT the lazy idx/count
            # properties — deriving those inside the timer would run
            # mask compaction (and a device sync) inside the timed region
            backend_timer.end(
                token, "sparse", backend="torch_pipelined_index",
                emission=self.emission, layout=self.layout,
                block_size=getattr(support, "block_size", None),
                bucket=key,
                k=getattr(support, "n_selected", None))

    def allreduce_sparse_deferred(self, grad_data: torch.Tensor, support,
                                  comm_group, gradient_scaling_factor: float,
                                  reduce_op, key: int) -> torch.Tensor:
        """``allreduce_sparse`` with its join withheld: the values view of
        ``launch_compact`` comes back while the allreduces are still in
        flight, and ``join_pending()`` completes every withheld launch.

        Needs the deferred join on the concurrent schedule for
        ``comm_group``. A bucket's next launch must come after
        ``join_pending()``. With the backend timer active the call is the
        timed eager ``allreduce_sparse``: the timer's region must hold
        the launch together with its join.
        """
        pair_ready = comm_group in self._twins and comm_group in self._twin_alt
        schedule = self._resolve(pair_ready)
        if not (self.step_join and schedule == "concurrent"):
            raise ValueError(
                "allreduce_sparse_deferred needs the deferred join on the "
                f"concurrent schedule for this group (sga_backend_join="
                f"{self.join_request!r}, schedule={schedule!r}, pair="
                f"{pair_ready!r})")
        if backend_timer.active():
            return self.allreduce_sparse(
                grad_data, support, comm_group, gradient_scaling_factor,
                reduce_op, key)
        handle = self.launch_compact(
            grad_data, support, comm_group, gradient_scaling_factor,
            reduce_op, key)
        self._pending.append(handle)
        return handle.values

    def join_pending(self) -> None:
        """Drain all launched handles onto the current consumer stream."""
        for handle in tuple(self.pending_handles.values()):
            handle.join()
        self._pending.clear()

    def _check_int32_bucket(self, grad_data, key) -> None:
        # int32 canonical indices: refuse oversized buckets loudly instead
        # of wrapping silently.
        if grad_data.numel() >= 2 ** 31:
            raise ValueError(
                f"int32 support indices assume < 2^31 bucket elements, "
                f"got {grad_data.numel()} (bucket key {key})"
            )

    def _call_layout(self, support) -> str:
        """The dispatch layout of a call: bb rides the block path, er/eb
        the element path — never keyed off block_size directly (eb is
        block selection transported as elements). 'auto' resolves from the
        support's own block granularity (the same ground truth the
        selection wrote)."""
        layout = self.layout
        if layout == "auto":
            layout = "er" if support.block_size == 1 else "bb"
        return layout

    def _factor(self, gradient_scaling_factor, reduce_op) -> float:
        """Payload scale of a call: the SUM factor when it is not 1.0."""
        if (reduce_op == torch.distributed.ReduceOp.SUM
                and gradient_scaling_factor != 1.0):
            return float(gradient_scaling_factor)
        return 1.0

    def _allreduce_sparse_impl(self, grad_data: torch.Tensor, support,
                               comm_group, gradient_scaling_factor: float,
                               reduce_op, key: int):
        """Sparse allreduce of ``grad_data`` at ``support.idx`` positions —
        the contract is conditional on the resolved ``self.emission``.

        COMPACT EMISSION: returns the joined values view of
        ``launch_compact`` — a Tensor even at k == 0, so the engine can
        distinguish compact zero-selection from a writeback backend's
        None.

        WRITEBACK EMISSION: pure-read gather (``grad_data`` is never
        zeroed), payload-only scale, pipelined allreduce, then the reduced
        values are scattered back into ``grad_data`` — returns ``None``
        (also at k == 0); the engine treats None as the writeback
        signature and keeps clip/grad_correct on the masked paths.
        """
        if key in self.pending_handles:
            raise RuntimeError(f"compact bucket key {key} reused before drain")
        self._check_int32_bucket(grad_data, key)
        if self._call_layout(support) == "bb":
            return self._allreduce_sparse_block(
                grad_data, support, comm_group, gradient_scaling_factor,
                reduce_op, key)
        if self.emission == "writeback":
            return self._allreduce_sparse_writeback(
                grad_data, support, comm_group, gradient_scaling_factor,
                reduce_op, key)
        return self._launch_compact(
            grad_data, support, comm_group, gradient_scaling_factor,
            reduce_op, key, events=False).join()

    def _allreduce_sparse_writeback(self, grad_data, support, comm_group,
                                    gradient_scaling_factor, reduce_op,
                                    key):
        """Element-path writeback emission: returns None, also at k == 0.

        The concurrent schedule delegates to
        ``_allreduce_sparse_writeback_concurrent``; the scatters are
        stream-ordered onto the caller's stream before return (the
        writeback contract).
        """
        indices = support.idx
        k = indices.numel()
        if k == 0:
            return None
        gather_buf = self._gather_buf(key, k, grad_data.dtype, grad_data.device)
        factor = self._factor(gradient_scaling_factor, reduce_op)
        pair_ready = comm_group in self._twins and comm_group in self._twin_alt
        if grad_data.is_cuda and self._resolve(pair_ready) == "concurrent":
            return self._allreduce_sparse_writeback_concurrent(
                grad_data, indices, gather_buf, k, factor, reduce_op,
                comm_group)
        group = self._group_for(comm_group)
        prev = None  # (work, idx, sel)
        for lo, hi in self._bounds(support, k):
            if hi <= lo:
                continue
            idx = indices[lo:hi]
            sel = gather_buf[lo:hi]
            torch.index_select(grad_data, 0, idx, out=sel)
            if factor != 1.0:
                sel *= factor
            if prev is not None:
                prev[0].wait()
                scatter_selected(grad_data, prev[1], prev[2])
            prev = (torch.distributed.all_reduce(
                sel, op=reduce_op, group=group, async_op=True), idx, sel)
        if prev is not None:
            prev[0].wait()
            scatter_selected(grad_data, prev[1], prev[2])
        return None

    def _allreduce_sparse_writeback_concurrent(self, grad_data, indices,
                                               gather_buf, k, factor,
                                               reduce_op, comm_group):
        """The concurrent writeback arm.

        The two packs are ordered (the side stream waits the calling stream)
        and slice 1's pack precedes its allreduce, so the overlap is slice 1's
        pack with slice 0's allreduce plus the two transfers with each other.
        ``work.wait()`` records the completion event ON the allreduce stream
        (default NCCL wait is a stream ordering, not a host block), and
        ``cur.wait_event`` orders the scatters after it. The writeback
        contract is therefore stream-ordered: a consumer on the CALLING
        stream reads the reduced values after this call; the host does not
        wait for GPU completion, and a blocking-wait environment
        (TORCH_NCCL_BLOCKING_WAIT=1) weakens the transfer overlap.
        """
        bounds = ((0, k // 2), (k // 2, k))
        (lo0, hi0), (lo1, hi1) = bounds
        cur = torch.cuda.current_stream()
        side = self._side
        twins = (self._twins[comm_group], self._twin_alt[comm_group])
        packs = [None, None]
        ar_done = [None, None]
        if hi0 > lo0:
            torch.index_select(grad_data, 0, indices[lo0:hi0],
                               out=gather_buf[lo0:hi0])
            if factor != 1.0:
                gather_buf[lo0:hi0] *= factor
            packs[0] = _record(cur)
        if hi1 > lo1:
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                torch.index_select(grad_data, 0, indices[lo1:hi1],
                                   out=gather_buf[lo1:hi1])
                if factor != 1.0:
                    gather_buf[lo1:hi1] *= factor
                packs[1] = _record(side)
        for p in range(_CONCURRENT_SLICES):
            if packs[p] is None:
                continue
            stream = self._ar_streams[p]
            stream.wait_event(packs[p])
            with torch.cuda.stream(stream):
                work = torch.distributed.all_reduce(
                    gather_buf[bounds[p][0]:bounds[p][1]], op=reduce_op,
                    group=twins[p], async_op=True)
                work.wait()
                ar_done[p] = _record(stream)
        # Scatter each slice onto the consumer stream as its own allreduce
        # lands, so slice 0's writeback can overlap slice 1's transfer.
        for p, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            cur.wait_event(ar_done[p])
            scatter_selected(grad_data, indices[lo:hi], gather_buf[lo:hi])
        return None

    def launch_compact(self, grad_data: torch.Tensor, support, comm_group,
                       gradient_scaling_factor: float, reduce_op,
                       key: int) -> CompactLaunch:
        """Launch the compact element-path sync and return its unjoined
        ``CompactLaunch``.

        ``support`` is a ``sga.support.BucketSupport``; ``key`` identifies
        the owning bucket state for the persistent gather buffer. Each
        slice's pack kernel gathers ``grad_data[idx]`` into that buffer
        (scaled by ``gradient_scaling_factor`` when the reduce op is SUM —
        payload-only math, never the whole buffer) AND zeroes those
        positions of ``grad_data`` in the same pass; the allreduce runs on
        the buffer and the result stays there. ``values`` is ``buf[:k]`` —
        valid until this bucket's next pack; an empty launch (no events,
        no device work) when nothing was selected (k == 0).

        The schedule is resolved per call for ``comm_group`` from the
        backend's current state (``resolved_schedule`` reports it for a
        prepared group). Raises ValueError unless emission is compact and
        the call rides the element path.
        """
        self._check_int32_bucket(grad_data, key)
        if self.emission != "compact":
            raise ValueError(
                "launch_compact needs compact emission (got "
                f"{self.emission!r})")
        if self._call_layout(support) == "bb":
            raise ValueError(
                "launch_compact rides the element path (layout er/eb); "
                "layout bb runs the block path")
        if key in self.pending_handles:
            raise RuntimeError(f"compact bucket key {key} reused before drain")
        try:
            handle = self._launch_compact(
                grad_data, support, comm_group, gradient_scaling_factor,
                reduce_op, key, events=True)
        except BaseException:
            # A launch can fail after enqueuing a pack or the first slice.
            # No handle exists yet, so drain its producer streams explicitly.
            for stream in (*tuple(self._ar_streams or ()), self._side):
                if stream is not None:
                    stream.synchronize()
            raise
        self.pending_handles[key] = handle
        handle._release = lambda: self.pending_handles.pop(key, None)
        return handle

    def _launch_compact(self, grad_data, support, comm_group,
                        gradient_scaling_factor, reduce_op, key,
                        events: bool) -> CompactLaunch:
        """The compact element-path launch behind both entry points.

        ``events`` decides whether a serial launch records the handle's
        events; a concurrent launch always records them — its join waits
        on them.
        """
        indices = support.idx
        k = indices.numel()
        if k == 0:
            return CompactLaunch(
                torch.empty(0, dtype=grad_data.dtype, device=grad_data.device),
                (), (), None, support)
        gather_buf = self._gather_buf(key, k, grad_data.dtype, grad_data.device)
        factor = self._factor(gradient_scaling_factor, reduce_op)
        pair_ready = comm_group in self._twins and comm_group in self._twin_alt
        if grad_data.is_cuda and self._resolve(pair_ready) == "concurrent":
            return self._launch_concurrent(
                grad_data, indices, gather_buf, k, factor, reduce_op,
                comm_group, support)
        bounds = tuple(self._bounds(support, k))
        return self._launch_serial(
            grad_data, indices, gather_buf, bounds, k, factor, reduce_op,
            self._group_for(comm_group), support, events)

    def _launch_serial(self, grad_data, indices, gather_buf, bounds, k,
                       factor, reduce_op, group, support,
                       events: bool) -> CompactLaunch:
        """One allreduce in flight at a time: slice i+1's pack (compute
        stream) overlaps slice i's NCCL transfer. The pack of slice i+1
        (grad reads/clears at idx[i+1:], buf writes at [lo:hi]) touches
        disjoint memory from the in-flight allreduce on buf[:lo]."""
        stream = (torch.cuda.current_stream()
                  if events and grad_data.is_cuda else None)
        packs = [None] * len(bounds)
        ar_done = [None] * len(bounds)
        prev = None  # (work, slice)
        for p, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            sel = gather_buf[lo:hi]
            pack_selected(grad_data, indices[lo:hi], sel, factor)
            packs[p] = _record(stream)
            if prev is not None:
                prev[0].wait()
                ar_done[prev[1]] = _record(stream)
            prev = (torch.distributed.all_reduce(
                sel, op=reduce_op, group=group, async_op=True), p)
        if prev is not None:
            prev[0].wait()
            ar_done[prev[1]] = _record(stream)
        return CompactLaunch(gather_buf[:k], bounds, tuple(ar_done),
                             None, support, pack_ready=tuple(packs),
                             refs=(grad_data, indices, gather_buf))

    def _launch_concurrent(self, grad_data, indices, gather_buf, k,
                           factor, reduce_op, comm_group,
                           support) -> CompactLaunch:
        """The ``concurrent`` schedule (module docstring): both slices'
        allreduces are enqueued before the calling stream joins them in
        ``join()``."""
        bounds = ((0, k // 2), (k // 2, k))
        (lo0, hi0), (lo1, hi1) = bounds
        cur = torch.cuda.current_stream()
        side = self._side
        twins = (self._twins[comm_group], self._twin_alt[comm_group])
        packs = [None, None]
        ar_done = [None, None]
        if hi0 > lo0:
            pack_selected(grad_data, indices[lo0:hi0], gather_buf[lo0:hi0],
                          factor)
            packs[0] = _record(cur)
        if hi1 > lo1:
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                pack_selected(grad_data, indices[lo1:hi1],
                              gather_buf[lo1:hi1], factor)
                packs[1] = _record(side)
        for p in range(_CONCURRENT_SLICES):
            if packs[p] is None:
                continue
            stream = self._ar_streams[p]
            stream.wait_event(packs[p])
            with torch.cuda.stream(stream):
                # wait() inside the stream context orders the stream behind
                # the collective; the host never blocks on it.
                work = torch.distributed.all_reduce(
                    gather_buf[bounds[p][0]:bounds[p][1]], op=reduce_op,
                    group=twins[p], async_op=True)
                work.wait()
                ar_done[p] = _record(stream)
        return CompactLaunch(gather_buf[:k], bounds, tuple(ar_done),
                             packs[1], support, pack_ready=tuple(packs),
                             refs=(grad_data, indices, gather_buf))
