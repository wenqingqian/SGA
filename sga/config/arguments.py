# Copyright (c) 2026, SGA framework contributors.
"""The SGA arguments — a plain megatron-style declaration file.

This is the ONE file a developer reads to see every SGA knob: each
``add_argument`` line carries the flag, the type, the default and the
semantics. There are no classes and no tables — declarations only; the
validation that needs cross-argument context lives in
``sga/config/validation.py`` and derives its vocabulary from THIS file
by parser introspection (never restated).

The same flat vocabulary is the whole user-facing config surface, 1:1:

    yaml ``sga:`` section key == flag with ``-`` spelled ``_`` == the
    ``sga_*`` attribute the megatron namespace (and every checkpoint)
    carries.  There is no second form, no nested section, no JSON blob.

Pipeline (flags ARE the transport — nothing is re-serialized on the
way in):

    yaml ``sga:`` keys --launcher--> ``--sga-*`` flags
                                        |
    hand-written flags ----------------> megatron argparse (this file)
                                        |
                             args namespace (``sga_*`` attrs)
                                                              |
              fork waist only checks ``sga_enabled``; ``build_engine``
    pulls the megatron namespace itself (sga/config singleton)

Conventions (single-sourced here, consumed by introspection):
  - booleans use the ``sga_bool`` string type ("true"/"false", any
    case) so the namespace carries real bools; the launcher emits the
    same spelling.
  - ``sga_selection_adaptive_warmup_syncs`` additionally accepts the
    explicit ``null`` spelling (``sga_int_or_null``): "null" disables
    the warmup gate, which is distinct from the default 5.
  - ``sga_trace_branch_points`` and ``sga_always_sync_layers`` ride as
    one comma-joined token (megatron list style; yaml may also give a
    string list); ``sga_cycle_start_iter_percent`` is resolved
    against ``train_iters`` during validation.

Axis-identity flags (``--sga-score``/``--sga-selection``/...) take
registered plugin names; the registries are runtime data, so the value
check happens in validation against the registered names
(``sga.plugins.plugin_class``).
The one exception is ``--sga-score``, whose closed vocabulary is also
declared as argparse ``choices`` and kept synced with the registry by
``test_inv4_score_choices_synced_with_registry``. "Required" below
means required when ``--sga-enabled true`` (a dense run passes no SGA
flags at all).
"""

import argparse


def sga_bool(text):
    """Argparse type for SGA booleans: "true"/"false" (any case) -> bool."""
    if isinstance(text, bool):
        return text
    t = str(text).strip().lower()
    if t == "true":
        return True
    if t == "false":
        return False
    raise argparse.ArgumentTypeError(
        f"must be 'true' or 'false' (got {text!r})")


def sga_int_or_null(text):
    """Argparse type for a nullable int: "null" -> None, else int."""
    if text is None:
        return None
    if isinstance(text, str) and text.strip().lower() == "null":
        return None
    return int(text)


def add_sga_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register every SGA flag (called from the training entry's
    ``extra_args_provider`` chain). Groups mirror the config axes."""
    _add_sga_core_args(parser)
    _add_sga_cycle_args(parser)
    _add_sga_checks_args(parser)
    _add_sga_trace_args(parser)
    _add_sga_score_args(parser)
    _add_sga_selection_args(parser)
    _add_sga_optimizer_args(parser)
    _add_sga_backend_args(parser)
    _add_sga_eval_args(parser)
    return parser


def _add_sga_eval_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA trace evaluation", "fixed stock-Megatron validation of a trace endpoint")
    group.add_argument(
        "--sga-eval-trace-state", type=str, default=None,
        help="step_NNNNNN_state.pt whose complete fp32 payload.w is copy-cast "
             "to bf16 over the model after the --load checkpoint load; "
             "meta.step must equal NNNNNN and payload.w must hold one fp32 "
             "tensor of the model shape for every canonical parameter name. "
             "Selects the eval-only path; must be set together with "
             "--sga-eval-output (unset keeps stock training).")
    group.add_argument(
        "--sga-eval-output", type=str, default=None,
        help="new, nonexistent output directory, created exclusively by rank 0 after validation, for the atomically published "
             "result.json, val_iterations.tsv and DONE (FAILED plus "
             "error.json on failure). The eval-only path requires --load, "
             "--skip-train, --no-load-optim, --bf16, TP=PP=CP=1 with a DP "
             "size dividing 8, --ckpt-format torch_dist, --split 99,1,0, "
             "eval global/micro batch sizes 8/1 and --eval-iters one of "
             "10/25/50/100; the checkpoint must be bf16 and match the "
             "runtime model and data template. Checkpoint saving is "
             "disabled.")
    group.add_argument(
        "--sga-eval-assert-template-match", type=sga_bool, default=False,
        help="before the copy, additionally require every bf16 parameter "
             "loaded from --load to equal its trace value cast to bf16. "
             "Default false; passes only when --load holds the same "
             "endpoint.")
    group.add_argument(
        "--sga-eval-arm", type=str, default=None,
        help="arm identity recorded in the result (for example dense). "
             "Default None infers it from the trace path: the directory "
             "holding the trace/ directory, else the file stem.")
    group.add_argument(
        "--sga-eval-checkpoint-iteration", type=int, default=None,
        help="iteration the loaded checkpoint state must carry (>= 0). "
             "Default None requires trace step - 1. The checkpoint's stored "
             "iteration and the iteration reported by the checkpoint load "
             "must both match.")


def _add_sga_core_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA core", "master switch and engine modes")
    group.add_argument(
        "--sga-enabled", type=sga_bool, default=False,
        help="master switch: true turns on the SGA engine; false (or a run "
             "with no --sga-* flags at all) is dense training, "
             "byte-identical to stock megatron. When false every other "
             "sga flag is silently ignored (megatron semantics: a "
             "disabled feature's sub-args are never validated).")
    group.add_argument(
        "--sga-shadow", type=sga_bool, default=False,
        help="shadow mode: replicate the stock optimizer step literally and "
             "only READ state at cycle boundaries (dense numerics "
             "invariant); the score is still computed read-only at "
             "boundaries for offline analysis.")
    group.add_argument(
        "--sga-shadow-score", type=sga_bool, default=True,
        help="false strips even the read-only boundary scoring from a "
             "shadow run (the pure stock-replication probe); only "
             "meaningful with --sga-shadow true.")
    group.add_argument(
        "--sga-always-sync-layers", type=str, default=None,
        help="substring patterns of parameter names whose gradients are "
             "always fully communicated (the per-parameter dense axis; "
             "complements the per-step cycle): matched params never "
             "compete in the topk — their coordinates leave the ratio "
             "denominator too — and are force-included in every support, "
             "so they are communicated and cleared each sparse step, "
             "never accumulate residual, and get the standard update "
             "every step. One comma-joined token (megatron list style) or "
             "a yaml string list; unset = plain sparse selection over "
             "all coordinates. Pipeline parallelism > 1 is refused while "
             "this flag is set (v1): matching is per-rank over the "
             "attached stage's params.")


def _add_sga_cycle_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA cycle", "the reselection calendar")
    group.add_argument(
        "--sga-cycle-start-iter", type=int, default=0,
        help="engine step the cycle calendar anchors at; the first "
             "reselection happens at start_iter + period (before that "
             "the run is dense warmup). Default 0. Mutually exclusive "
             "with --sga-cycle-start-iter-percent when both are "
             "explicitly set; on this flag route a value equal to the "
             "default 0 counts as unset.")
    group.add_argument(
        "--sga-cycle-start-iter-percent", type=float, default=None,
        help="alternative spelling of --sga-cycle-start-iter as a percent "
             "of train-iters, resolved to the absolute step during "
             "validation (range [0, 100]); mutually exclusive with an "
             "explicitly set --sga-cycle-start-iter (a flag value equal "
             "to the default 0 counts as unset; on the yaml route an "
             "explicit sga_cycle_start_iter: 0 key counts as set).")
    group.add_argument(
        "--sga-cycle-period", type=int, default=1,
        help="reselection period T (>= 1): the support is regenerated at "
             "full-sync boundaries every T steps and persists unchanged "
             "in between; residual accumulates on unselected "
             "coordinates. Default 1.")
    group.add_argument(
        "--sga-cycle-decouple-full-sync-interval-and-period",
        type=sga_bool, default=False,
        help="decouple the full-sync (residual fold + score emission) "
             "interval from the reselection period; true requires "
             "--sga-cycle-full-sync-interval to be a strict divisor of "
             "the period. Default false.")
    group.add_argument(
        "--sga-cycle-full-sync-interval", type=int, default=None,
        help="full sync every N steps, N a strict divisor of the period "
             "with N < period; only legal alongside --sga-cycle-decouple-"
             "full-sync-interval-and-period true — unset means every "
             "cycle boundary is a full sync.")


def _add_sga_checks_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA checks", "consistency-machinery toggles (research escape hatches)")
    group.add_argument(
        "--sga-checks", type=sga_bool, default=True,
        help="master switch over every consistency check below: false "
             "forces ALL of them off (validation writes the resolved "
             "values back onto the args — individual true flags do not "
             "override it). What is given up: layer-1 deadlock protection "
             "(a diverged support hangs instead of aborting), layer-2 "
             "mask-divergence detection, layer-3 scoring-input agreement, "
             "and the shadow RNG invariant (the e2e bitwise proof is "
             "obtained with checks on). Benchmark escape hatch only, not "
             "a production setting. Default true.")
    group.add_argument(
        "--sga-checks-count-guard", type=sga_bool, default=True,
        help="layer-1 consistency guard: cross-rank element-count check of "
             "the selected support at each activation (runs once per "
             "cycle on cached counts); off is a research escape hatch, "
             "not a production setting. Default true.")
    group.add_argument(
        "--sga-checks-support-consistency", type=sga_bool, default=True,
        help="layer-2 consistency guard: dual checksum of the selected "
             "positions across ranks at every reselection (chunked "
             "arange/mod/int64-multiply/reduce over the full model — the "
             "dominant boundary-step check cost, ~150ms GPU + hundreds of "
             "host syncs at DP8/1.4B-class models); off removes "
             "mask-divergence DETECTION only (diverged masks then hang or "
             "silently fork instead of aborting). Default true.")
    group.add_argument(
        "--sga-checks-norm-spread", type=sga_bool, default=True,
        help="layer-3 consistency guard: pre-selection cross-rank spread "
             "check of the scoring inputs' norms (per-view pow(2)+sum + "
             "MIN/MAX allreduce, ~30ms per reselection at DP8/1.4B-class "
             "models); off removes the agreement confirmation only — an "
             "inconsistent upstream sync then silently feeds scoring "
             "instead of aborting. Default true.")
    group.add_argument(
        "--sga-checks-rng-bracket", type=sga_bool, default=True,
        help="shadow-mode RNG invariant: CPU+CUDA RNG states are captured "
             "and compared around the shadow reselection (selections must "
             "be consumption-free); off skips the bracket in shadow runs "
             "only — the live path never pays it. Default true.")


def _add_sga_trace_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA trace", "offline replay data collection (engine-side service)")
    group.add_argument(
        "--sga-trace-dir", type=str, default=None,
        help="trace output directory; setting it at all activates the "
             "collector (silently ignored when --sga-enabled false — "
             "dense replay-grade traces come from shadow runs).")
    group.add_argument(
        "--sga-trace-branch-points", type=str, default=None,
        help="engine steps to dump full optimizer state at, as one "
             "comma-joined token (or a yaml int list); sorted, deduped, "
             ">= 0. Leave the flag unset for no state dumps — an explicit "
             "null is NOT the unset spelling (it is rejected; only "
             "--sga-selection-adaptive-warmup-syncs accepts null).")
    group.add_argument(
        "--sga-trace-window", type=int, default=100,
        help="gradient-capture window length after each branch point "
             "(>= 1). Default 100.")
    group.add_argument(
        "--sga-trace-dump-dtype", type=str, default="fp32",
        choices=("fp32", "bf16"),
        help="storage dtype of the g payloads in step_*_g.pt files. "
             "bf16 dumps the per-tensor round-to-nearest bf16 value "
             "(bit-identical to converting an fp32 trace with "
             "sga.replay.convert), halving dump volume and skipping the "
             "post-hoc conversion pass; state files stay fp32 either "
             "way. Default fp32 (zero-drift).")
    group.add_argument(
        "--sga-trace-async", type=sga_bool, default=False,
        help="offload each step's g-file serialization+write to a "
             "background writer. Default false (synchronous).")
    group.add_argument(
        "--sga-trace-async-backend", type=str, default="cpu_snapshot",
        choices=("cpu_snapshot", "pinned_cuda"),
        help="sga_trace_async only: cpu_snapshot takes a blocking "
             "independent CPU copy; pinned_cuda does nonblocking D2H into "
             "bounded reusable output-dtype pinned buffers on a dedicated "
             "CUDA stream (bf16 cast on the GPU first), synchronized "
             "before optimizer mutation — only the file write overlaps "
             "training. Default cpu_snapshot.")
    group.add_argument(
        "--sga-trace-async-queue-depth", type=int, default=2,
        help="sga_trace_async only: max in-flight g items (queued + being "
             "written) before the dump slot blocks (backpressure). "
             "Default 2 — the queue hides latency spikes, not a "
             "steady-state writer bottleneck.")
    group.add_argument(
        "--sga-trace-async-worker-count", type=int, default=1,
        help="sga_trace_async only: number of independent atomic file "
             "writer threads; must be <= queue depth. Default 1.")
    group.add_argument(
        "--sga-trace-async-max-workset-gib", type=float, default=16.0,
        help="sga_trace_async only: hard cap in GiB on async host RAM: "
             "persistent queued snapshots plus a bounded per-writer "
             "serialization transient. The cpu_snapshot backend reserves "
             "2x payload per item before copying; pinned_cuda sizes its "
             "reusable output-dtype pool within the cap. Synchronous state "
             "saves are NOT part of this budget. Default 16.0.")


def _add_sga_score_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA score", "the boundary score (registry data, no params)")
    group.add_argument(
        "--sga-score", type=str, default=None,
        choices=("abs_g", "abs_m", "coi", "update"),
        help="score name (required with --sga-enabled true; the choices "
             "are the registered scores). There are no score params — "
             "any --sga-score-* flag is a typo.")


def _add_sga_selection_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA selection", "the support-selection subject (topk)")
    group.add_argument(
        "--sga-selection", type=str, default="topk",
        help="selection plugin name (registered names are the choices). "
             "Default topk — currently the only subject, so the flag is "
             "omittable.")
    group.add_argument(
        "--sga-selection-method", type=str, default=None,
        choices=("adaptive", "exact", "histogram"),
        help="selection algorithm (required with --sga-enabled true): "
             "adaptive = persistent tau controller; exact = kthvalue + "
             "OR-merge; histogram = bit-pattern histogram select.")
    group.add_argument(
        "--sga-selection-ratio-percent", type=float, default=None,
        help="topk mask ratio in percent, strictly inside (0, 100) "
             "(required with --sga-enabled true).")
    group.add_argument(
        "--sga-selection-histogram-mode", type=str, default="exact",
        choices=("balanced", "exact", "fast"),
        help="method=histogram only: geometry tier. Default exact.")
    group.add_argument(
        "--sga-selection-topk-histogram-add-global-allreduce",
        type=sga_bool, default=False,
        help="histogram-family selects only (method=histogram and the "
             "adaptive warmup): SUM-allreduce the per-rank score histograms "
             "over the comm group before the threshold select. false "
             "(default) selects from the local histogram alone (world=1 "
             "semantics) — bit-identical to the merged form under the "
             "engine's replicated full-sync scores (scale-invariant select "
             "math); the engine's mask consistency check aborts loudly if "
             "inputs ever diverge. true restores the merged-histogram form. "
             "A dead knob under method=exact — silently ignored there "
             "(megatron dead-config semantics).")
    group.add_argument(
        "--sga-selection-adaptive-warmup-syncs", type=sga_int_or_null,
        default=5,
        help="method=adaptive only: gated warmup selects before the "
             "persistent tau takes over; 'null' disables the warmup "
             "gate. Default 5.")
    group.add_argument(
        "--sga-selection-adaptive-warmup-mode", type=str, default="fast",
        choices=("balanced", "exact", "fast"),
        help="method=adaptive only: histogram tier used to bootstrap/steer "
             "the adaptive tau. Default fast.")
    group.add_argument(
        "--sga-selection-block-size", type=int, default=1,
        help="method=histogram only: select in contiguous blocks of this "
             "many gradient elements — each support index then denotes the "
             "START of a contiguous x-element run instead of one element. "
             "Must be a power of two in [1, 1024]; 1 (default) keeps "
             "element-granular selection. With block_size > 1 the backend "
             "must be torch_pipelined_mask, or torch_pipelined_index with "
             "sga_backend_emission=writeback (the compact consumers and "
             "the nccl fork kernel are element-granular).")
    group.add_argument(
        "--sga-selection-block-reduce", type=str, default="mean",
        choices=("mean", "max"),
        help="method=histogram only, block_size > 1: the per-block topk "
             "value — the mean of |score| over the block's real length "
             "(default; tail blocks are not discriminated against) or the "
             "max (keeps spiky blocks). A dead knob under block_size 1 — "
             "silently ignored there (megatron dead-config semantics).")


def _add_sga_optimizer_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA optimizer", "the optimizer template (adamw | adams)")
    group.add_argument(
        "--sga-optimizer", type=str, default="adamw",
        help="optimizer template name (registered names are the choices). "
             "adamw: the AdamW template. adams: AdamW feature-complete "
             "with the second moment rebuilt from the PRE-commit first "
             "moment (v = beta2*m_old^2 + (1-beta2)*g^2; the m recursion "
             "and the decoupled weight decay are AdamW's) and NO bias "
             "correction anywhere; every other optimizer knob "
             "(residual_mean, compact_search, the boundary dual-lr) "
             "applies identically. Refused with --sga-shadow true (shadow "
             "replicates the stock AdamW step; see validation). "
             "Default adamw.")
    group.add_argument(
        "--sga-optimizer-residual-mean", type=sga_bool, default=False,
        help="pre-fold the accumulated residual by the fold window (the "
             "accumulation span between full syncs) at full-sync "
             "boundaries (residual-mean semantics). Default false.")
    group.add_argument(
        "--sga-optimizer-full-sync-inactive-lr-scale", type=float,
        default=1.0,
        help="boundary dual-lr: on full-sync steps the optimizer apply "
             "uses lr at mask-active coords (communicated during the "
             "window) and lr * scale at mask-inactive coords (the "
             "residual-carrying tail). The m/v commit, the materialized "
             "score and the bias corrections are all unchanged — only "
             "the applied step size splits, multiplying the tail's "
             "whole displacement (weight-decay component included) by "
             "scale. The mask is the outgoing window's, so the fresh "
             "gradient at inactive coords is scaled too (not only the "
             "accumulated residual). Buckets "
             "with no support yet (bootstrap) and degenerate mask-less "
             "buckets are fully communicated: plain lr everywhere. "
             "Backend-agnostic: the resident bucket mask serves both "
             "emission modes. Refused with sga_shadow true or "
             "sga_cycle_period 1 when != 1.0. Default 1.0 (bit-identical "
             "to the single-lr behavior).")
    group.add_argument(
        "--sga-optimizer-compact-search", type=str, default="table",
        choices=("table", "bisection"),
        help="compact-path idx alignment search: 'table' builds a "
             "1024-stride directory table of lower_bound(idx, j*1024) "
             "once per selection cycle (the bucket idx is frozen within "
             "a cycle, so the table cannot go stale) and brackets both "
             "lower_bounds to <=1024 candidates; 'bisection' keeps the "
             "plain full-depth bisection (the historical form). "
             "Silently ignored on writeback-emission runs and the torch "
             "fallback path. Default table.")
    group.add_argument(
        "--sga-clip-scope", type=str, default="global",
        choices=("global", "block"),
        help="clip semantics on the optimizer-overlap path (join=optimizer, "
             "compact emission). 'global' keeps the exact global clip "
             "norm: the engine certifies c=1 from a rigorous upper bound "
             "(local payload sums + one scalar allreduce) before the "
             "value allreduces finish; certified steps update each block "
             "as its own allreduce completes, non-certified steps fall "
             "back to the joined global-clip path. 'block' uses a "
             "per-block coefficient c_r computed from that block's "
             "(aligned dense range's) reduced values, so every block "
             "updates as soon as its own allreduce completes (the full "
             "fused-optimizer/allreduce overlap) — this is a DIFFERENT "
             "training algorithm: the range/slice partition enters the "
             "numerics, and no dense-parity guarantee applies. "
             "Default global.")


def _add_sga_backend_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(
        "SGA backend", "the sparse allreduce transport")
    group.add_argument(
        "--sga-backend", type=str, default="dense",
        help="backend plugin name; the default 'dense' is the SGA-off "
             "representation — with --sga-enabled true a sparse backend "
             "must be named (registered names are the choices).")
    group.add_argument(
        "--sga-backend-pipeline", type=str, default=None,
        choices=("none", "pack", "fused", "overlap"),
        help="torch_pipelined_index only: the cumulative optimization level "
             "— ONE knob that, when set, OVERRIDES "
             "--sga-backend-emission/-schedule/-join/-index-slices/"
             "-high-priority-group (the level wins over those flags; "
             "layout stays orthogonal). Each level adds exactly one "
             "technique: 'none' = naive gather + allreduce + scatter "
             "(1 slice, serial, eager, plain group); 'pack' = the "
             "pack/comm-overlap technique (2 equal slices on the "
             "high-priority twin pair, both in flight, writeback, eager); "
             "'fused' = pack + the fused unpack/optimizer technique "
             "(compact emission, the optimizer consumes (idx, values)); "
             "'overlap' = fused + the optimizer/allreduce overlap (the "
             "per-block optimizer runs as each allreduce lands, with the "
             "clip scope selected by --sga-clip-scope and its runtime "
             "eligibility fallback). Set this instead of spelling the "
             "individual flags. Default None (unset: the individual flags "
             "apply as before).")
    group.add_argument(
        "--sga-backend-emission", type=str, default="auto",
        choices=("auto", "compact", "writeback"),
        help="overridden by --sga-backend-pipeline when that is set. "
             "How the sparse allreduce hands its result to the optimizer: "
             "'compact' keeps the communicated values in the compact "
             "buffer (the optimizer's merge-join kernel consumes "
             "(idx, values) directly; deterministic compact grad-norm); "
             "'writeback' scatters them back into the dense grad buffer "
             "for the masked optimizer kernel (the historical "
             "choreography). 'auto' takes each backend's inherent form — "
             "compact for torch_pipelined_index, writeback for "
             "torch_pipelined_mask / nccl_pipelined_index. Only "
             "torch_pipelined_index switches behavior; an explicit "
             "'compact' is refused on the writeback-inherent backends. "
             "Default auto.")
    group.add_argument(
        "--sga-backend-layout", type=str, default="auto",
        choices=("auto", "er", "eb", "bb"),
        help="which index form the idx backends transport (the "
             "er|eb|bb taxonomy): er = element selection + element index; eb = block "
             "selection + element index (the mask is block-structured, the "
             "transport stays the element idx path — same wire form as er, "
             "only the idx distribution differs); bb = block selection + "
             "block index (torch: block heads through the block gather/"
             "scatter path; nccl: heads packed as v16 descriptors, head | "
             "tail_len in the low log2(block_size) bits, and every span "
             "start must be block_size-aligned — checked at attach). "
             "'auto' (default) derives from sga_selection_block_size: 1 -> "
             "er, > 1 -> bb, so the historical configs are unchanged. "
             "er requires block_size 1; eb/bb require block_size > 1; bb "
             "with nccl additionally bounds block_size to a power of two "
             "in [4, 64] (4 = the descriptor kernel ABI floor, 64 = the "
             "span 64-alignment that keeps descriptor packing "
             "unconditional). A dead knob on the mask backend "
             "(torch_pipelined_mask) — refused when set explicitly.")
    group.add_argument(
        "--sga-backend-high-priority-group", type=sga_bool, default=True,
        help="overridden by --sga-backend-pipeline when that is set. "
             "torch_pipelined_index only: true runs sparse collectives on "
             "a high-priority twin NCCL process group (the transport the "
             "concurrent schedule needs); false runs them on the training "
             "world's own group (the plain transport: serial schedule "
             "only, no extra communicator residency). Default true.")
    group.add_argument(
        "--sga-backend-index-slices", type=int, default=2,
        help="overridden by --sga-backend-pipeline when that is set. "
             "torch_pipelined_index only: number of idx slices pipelined "
             "against the allreduces (enforced >= 1). Default 2.")
    group.add_argument(
        "--sga-backend-schedule", type=str, default="concurrent",
        choices=("concurrent", "serial"),
        help="overridden by --sga-backend-pipeline when that is set. "
             "torch_pipelined_index only: how the element path "
             "orders the per-slice allreduces. concurrent = two equal "
             "slices reduced at once on the high-priority twin pair "
             "(index_slices 2 on an er/eb layout; the writeback pack arm "
             "rides the same schedule); serial = one allreduce in flight, "
             "the choreography to use for any other setting. Default "
             "concurrent.")
    group.add_argument(
        "--sga-backend-join", type=str, default="optimizer",
        choices=("eager", "deferred", "optimizer"),
        help="overridden by --sga-backend-pipeline when that is set. "
             "torch_pipelined_index only: where a grad_sync waits for "
             "compact allreduces. eager = each bucket is joined before "
             "the next starts; deferred = all buckets are launched first "
             "and joined once at the end of the sync; needs the "
             "concurrent schedule. optimizer (default) overlaps the "
             "per-block optimizer with the in-flight allreduces — certified "
             "c=1 under --sga-clip-scope global, per-block coefficients "
             "under block; requires canonical BF16/no-scaler Megatron, "
             "timing_log_level=0 with actual DummyTimers and no gradient "
             "tail consumers. Otherwise uses concurrent joined communication "
             "with an explicit fallback log. Timers force joined execution; "
             "optimizer overlap is then disabled.")
    group.add_argument(
        "--sga-backend-mask-slices", type=int, default=2,
        help="torch_pipelined_mask only: mask slices pipelined against "
             "NCCL ops (must be >= 1). Default 2.")
    group.add_argument(
        "--sga-backend-timer", type=str, default=None,
        help="sync-isolated comm-process timing (breakdown instrument, "
             "default off): set to an output DIRECTORY to enable — "
             "records the sparse backends' comm regions plus every model "
             "chunk's finish_grad_sync, as per-rank JSONL. The sync "
             "brackets destroy pipelining exposure by design: read these "
             "numbers as isolated comm durations, never as e2e "
             "throughput. Full caliber contract (torch/nccl phase "
             "semantics, iter=null for dense arm and shadow mode, "
             "post-resume caveat): sga/backend_timer.py module "
             "docstring. Legal with sga_enabled false; refused with "
             "overlap_grad_reduce true. Run under torchrun only (a bare "
             "launch would have every rank write "
             "backend_timer_rank0.jsonl). Default None (off = no CUDA "
             "calls, no I/O; behavior identical).")
