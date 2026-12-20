# TPI communication microbenchmark experiment

This experiment reproduces the communication microbenchmark studies of the
paper with the production `torch_pipelined_index` backend, production sparse
kernels and production AdamW kernels. All measurement code lives in
`benchmarks/tpi/`; this directory documents the experiment and how to run it.

The experiment has two parts:

1. **Direct-total speedup across data-parallel scales** — three models
   (`llama`, `qwen`, `gpt`) x three scales (`dp8`, `dp16`, `dp32`) x eight
   retention ratios (`1, 10, 20, 30, 40, 50, 60, 70`%), comparing dense
   allreduce, the naive top-k writeback baseline and the aligned-range
   optimizer candidate.
2. **Four-arm Top-k optimization breakdown (contribution grid)** — the same
   three models, scales and ratios, decomposed cumulatively into four arms:
   `a` naive, `b` fused optimizer, `c` pack/AR overlap, `d` optimizer/AR
   overlap.

## Scope and boundaries

- Each run uses **one native flat FP32 bucket** of the model's real parameter
  size, the model's real `abs(m)` score support materialized with the
  production balanced-histogram selector (`HistogramSelect(mode="balanced",
  block_size=1, block_reduce="mean", global_allreduce=False)`), synthetic
  per-rank FP32 payloads and synthetic AdamW state.
- Only production SGA components are used: `torch_pipelined_index` backend,
  `sga.kernels` pack/scatter kernels and `sga.plugins.optimizer.adamw`
  kernels.
- Results are **communication + optimizer microbenchmarks**. They are not a
  full training step, convergence, accuracy or production-adoption
  measurement. The aligned-range arm fixes the gradient clip coefficient at
  exactly `1.0`.
- Timing is meaningful only on quiet nodes. Do not run bandwidth-sensitive
  jobs concurrently on the same fabric.

## Measurement protocol

| Item | Value |
|---|---|
| Models | `llama` (N=1,236,600,832), `qwen` (N=596,049,920), `gpt` (N=1,314,246,080) |
| Scales / GPUs | `dp8` = 8 ranks (1 node), `dp16` = 16 ranks (2 nodes), `dp32` = 32 ranks (4 nodes), 8 GPUs per node |
| Ratios | original `0.1,0.2,0.3,0.4,0.5`; extension `0.01,0.6,0.7` |
| Warmup / iterations | 25 / 120 CUDA-event samples per phase |
| Direct-total trimming | per-rank `sorted[15:105]` mean, then rank-MAX, then arithmetic mean over 3 independent runs |
| Grid trimming | drop lowest and highest 1/6 (20 samples each side), mean middle 80 samples, then rank-MAX |
| Independent runs | 3 fresh process-group jobs per model/scale/ratio cell |
| A/A repeats | `baseline_aa`, `fused_aa`, `reference_aa`, `candidate_aa` arms in the same job |
| Arm order | reversed as a whole block on even `run_id` |
| Hardware | A100-class nodes, 8 GPUs per node; see the project test-environment notes |

Every probe runs **numeric gates before timing** (bitwise/close comparisons of
communicated values, parameters, moments and gradient-buffer clearing, edge
legs, NaN canaries, completion-event checks). A job only produces timing rows
after `numeric_gates.status == "PASS"`.

### Arms

Direct-total probe (`benchmarks/tpi/scripts/probe_aligned_target.py`):

| Arm | Communication + optimizer path |
|---|---|
| `dense_pre`, `dense_post` | dense allreduce anchors on the world group |
| `baseline` | V0 writeback, `index_slices=1`: gather → allreduce → scatter + masked AdamW with fused clear (naive top-k) |
| `fused_compact` | V0 compact, `index_slices=1`: fused pack/clear → allreduce → compact AdamW |
| `reference_ours` | V2 concurrent two-slice compact allreduce + compact AdamW after the joined sync |
| `candidate_sliced_serial` | V2 concurrent launch + aligned dense-range AdamW after the joined sync |
| `candidate` | V2 concurrent launch + aligned dense-range AdamW with per-range contributing-AR waits (the optimized "ours" arm) |
| `*_aa` | same-run repeat of the corresponding arm for A/A noise measurement |

Contribution grid probe (`benchmarks/tpi/scripts/probe_contribution_grid.py`):

| Arm | Cumulative configuration |
|---|---|
| `a` | naive writeback, `index_slices=1`, masked AdamW with fused clear |
| `b` | `a` + fused optimizer: compact emission + compact AdamW |
| `c` | `b` + pack/AR overlap: V2 concurrent two-slice compact schedule + compact AdamW |
| `d` | `c` + optimizer/AR overlap: aligned dense-range AdamW consuming ranges after their contributing allreduce events |

Derived grid quantities per ratio:

```text
saved_b = T_a - T_b
saved_c = T_b - T_c
saved_d = T_c - T_d
T_a - T_d == saved_b + saved_c + saved_d   (checked within 1e-6 ms)
```

Arm `d` intentionally keeps only the mixed `total_ms`; it is never split into
communication and non-communication components.

## Prerequisites

### Environment

- Run inside the project training container with the project conda
  environment active; source `SGA/env.sh --check` from the SGA checkout.
- `MEGATRON_SGA_DIR` is needed only for the multi-bucket runtime echo; the
  two benchmark figures do not require Megatron.
- The probes import `sga` from the checkout selected by `SGA_ROOT` (default:
  derived from `benchmarks/tpi` location).

### Base data: real gradient layout and model state (inside SGA)

The benchmark probes need exactly two per-model files under
`TPI_ASSET_ROOT/<model>/`:

| Model | Required files | Expected state step | Numel | Spans |
|---|---|---:|---:|---:|
| `llama` | `catalog.pt`, `step_004000_state.pt` | 4000 | 1,236,600,832 | 99 |
| `qwen` | `catalog.pt`, `step_004001_state.pt` | 4001 | 596,049,920 | 226 |
| `gpt` | `catalog.pt`, `step_004001_state.pt` | 4001 | 1,314,246,080 | 292 |

These are the real gradient layout and optimizer state, and **SGA itself
produces them** through its engine trace collector (`sga/replay/trace.py`,
enabled by `sga_trace_dir`):

- `catalog.pt` contains the canonical parameter names and shapes in model
  order; the benchmark concatenates these shapes into one flat bucket and
  uses the resulting spans as the real gradient layout.
- `step_<step>_state.pt` contains the `w/m/v` optimizer state; the benchmark
  takes `payload["m"]`, computes native `abs(m)` scores and materializes the
  production balanced-histogram support. No external score file is needed.
- The trace collector writes both files automatically on the first dump
  (`catalog.pt`) and at each `sga_trace_branch_points` step
  (`step_<step>_state.pt`).

To generate the assets with an SGA shadow/dense run, use a model config
matching the target model (`examples/llama3/train_1b_shadow.yaml` for llama;
the matching config under `examples/qwen3/` for qwen; supply a matching GPT
config if reproducing gpt) and override:

```bash
python run.py --config-path examples/llama3 --config-name train_1b_shadow \
  action=test experiment.exp_name=tpi_asset_llama experiment.exp_dir=./tpi_asset_llama \
  ++sga.sga_trace_dir="$TPI_ASSET_ROOT/llama" \
  ++sga.sga_trace_branch_points=4000 \
  ++sga.sga_trace_window=1 \
  ++train.model.train_iters=4001 \
  ++train.model.exit_interval=4001
```

`--sga-trace-branch-points` is the absolute engine step at which the state is
dumped; use `4000` for llama and `4001` for qwen/gpt to match the names in
`MODEL_ASSETS`. The run must reach that step (`train_iters > branch point`)
and the resulting catalog must match the target model's parameter layout
(`N` and `spans` are checked by `Maskery`). A trace captured at another step
can be used by symlinking/renaming the state file to the expected
`step_<step>_state.pt` name, or by updating `MODEL_ASSETS` in
`benchmarks/tpi/scripts/s7_harness.py`.

If a trace was already produced by another SGA training run, simply place
(or symlink) its `catalog.pt` and `step_<step>_state.pt` in
`TPI_ASSET_ROOT/<model>/`. The trace `.pt` files are training artifacts and
are not committed to git; `benchmarks/tpi` does not need any non-SGA data
generator. Missing files raise a clear error naming the expected path. The
optional `ddp.log` in the same directory is used only by
`echo_multibucket_runtime.py`.

### Fixtures and paths

- Preregistration and geometry fixtures are tracked in
  `benchmarks/tpi/fixtures/`; they are read from `TPI_FIXTURE_ROOT`.
- Writable results go to `TPI_DATA_ROOT` (default `benchmarks/tpi/data/`,
  gitignored).
- All measurement, aggregation and contribution-grid figure code is inside
  `benchmarks/tpi`; no external code is needed to run the tests. The paper's
  exact direct-total scale figure script/data are optional and read from
  `TPI_MAIN_PIC_DIR` (see `benchmarks/tpi/README.md`); the test outputs
  (`aligned_<scale>_summary.json` / CSV) are complete without it.
- Multi-node shell templates use the common environment contract documented
  in `benchmarks/tpi/README.md`: `TPI_LOCAL_ROOT`, `TPI_REMOTE_ROOT`,
  `TPI_DATA_ROOT`, `TPI_REMOTE_DATA_ROOT`, `TPI_FIXTURE_ROOT`,
  `TPI_REMOTE_FIXTURE_ROOT`, `TPI_SSH_USER`, `TPI_SSH_PORT`, `TPI_SSH_KEY`,
  `TPI_ENV_PREFIX`, `TPI_CONTAINER`, `TPI_NCCL_SOCKET_IFNAME`, and node lists
  (`NODES_CSV`, `TPI_NODES`, `TPI_SMOKE_NODES`, `TPI_DP8_NODES`,
  `TPI_DP16_NODES`, `TPI_DP32_NODES`). `TPI_REMOTE_ROOT` is the path of the
  same SGA checkout as seen by compute nodes; `TPI_REMOTE_DATA_ROOT` is the
  writable data path as seen by compute nodes.

## Job matrix

### Direct-total experiment (Figure 1)

- One job = one model, one scale, one `run_id`, one ratio set, all 9 arms.
- Original ratio set (`0.1..0.5`): 3 models x 3 scales x 3 runs = **27 jobs**.
- Extension ratio set (`0.01,0.6,0.7`): 3 models x 3 scales x 3 runs = **27
  jobs**.
- Total **54 jobs / 216 cell-runs / 72 model-scale-ratio cells**.
- Output paths expected by `summarize_aligned_scale.py`:
  - `TPI_DATA_ROOT/aligned_confirmation_<scale>_<model>_run<id>/harness_result.json`
  - extension: `.../aligned_confirmation_<scale>_<model>_run<id>_r1_60_70/harness_result.json`
  - each run directory also needs `as_run_launcher.env` with `SCRIPT_SHA256`
    (written automatically by `run_aligned_target.sh`).

### Contribution-grid experiment (Figure 2)

- One job = one model, one scale, one ratio set, arms `a/b/c/d`.
- Original ratio set: 3 models x 3 scales = **9 jobs**.
- Extension ratio set: 3 models x 3 scales = **9 jobs**.
- Total **18 jobs / 72 cells / 288 bars**.
- Output paths expected by `build_contribution_grid_figure.py`:
  - `TPI_DATA_ROOT/contribution_grid/<scale>/<model>/harness_result.json`
  - extension: `TPI_DATA_ROOT/contribution_grid_ratio_extension/<scale>/<model>/harness_result.json`

## Running the experiment

### 0. Common environment

```bash
cd /path/to/SGA
source env.sh --check

export TPI_DATA_ROOT=/shared/tpi-data          # writable by all compute nodes
export TPI_ASSET_ROOT=/shared/tpi-assets       # <model>/catalog.pt + step_*_state.pt
export TPI_FIXTURE_ROOT="$PWD/benchmarks/tpi/fixtures"
```

### 1. CPU contract selftests (no GPU, no assets)

```bash
export CUDA_VISIBLE_DEVICES=
for t in selftest_direct_target selftest_aligned_target \
         selftest_judge_direct_target selftest_judge_aligned_target \
         selftest_judge_aligned_confirmation selftest_multibucket_ar; do
  python3 benchmarks/tpi/scripts/$t.py || exit 1
done
```

### 2. One direct-total job (torchrun example)

For a single-node DP8 job:

```bash
SGA_ROOT="$PWD" TPI_ASSET_ROOT="$TPI_ASSET_ROOT" TPI_DATA_ROOT="$TPI_DATA_ROOT" \
EXPECTED_WORLD=8 torchrun --standalone --nproc_per_node=8 \
  benchmarks/tpi/scripts/probe_aligned_target.py \
  --model llama --ratios 0.1,0.2,0.3,0.4,0.5 --run-id 1 \
  --warmup 25 --iters 120 \
  --out "$TPI_DATA_ROOT/aligned_confirmation_dp8_llama_run1"
```

For `dp16`/`dp32`, launch the same script with `torchrun --nnodes=2/4
--nproc_per_node=8` and `EXPECTED_WORLD=16/32`. Formal runs should use the
shell launcher below, which also writes the `as_run_launcher.env` file needed
by the summarizer and runs the preflight/quiet gates.

### 3. One contribution-grid job (torchrun example)

```bash
SGA_ROOT="$PWD" TPI_ASSET_ROOT="$TPI_ASSET_ROOT" TPI_DATA_ROOT="$TPI_DATA_ROOT" \
torchrun --standalone --nproc_per_node=8 \
  benchmarks/tpi/scripts/probe_contribution_grid.py \
  --model llama --scale dp8 --ratios 0.1,0.2,0.3,0.4,0.5 --run-id 1 \
  --warmup 25 --iters 120 \
  --out "$TPI_DATA_ROOT/contribution_grid/dp8/llama"
```

For the extension ratio set use `--ratios 0.01,0.6,0.7` and output under
`$TPI_DATA_ROOT/contribution_grid_ratio_extension/dp8/llama`.

### 4. Full campaigns (multi-node shell templates)

Set the SSH/remote-root environment from `benchmarks/tpi/README.md`, then:

**Direct-total original ratios (`10-50%`)**

```bash
# DP32 (4 nodes, 9 jobs)
bash benchmarks/tpi/scripts/run_aligned_confirmation.sh "$DP32_NODES_CSV"

# DP16 (2 nodes, 9 jobs) / DP8 (1 node, 9 jobs)
bash benchmarks/tpi/scripts/run_aligned_scale_confirmation.sh dp16 "$DP16_NODES_CSV"
bash benchmarks/tpi/scripts/run_aligned_scale_confirmation.sh dp8  "$DP8_NODE"
```

**Direct-total extension ratios (`1/60/70%`)**

```bash
# one job
bash benchmarks/tpi/scripts/run_ratio_extension_job.sh \
  aligned dp8 "$DP8_NODE" llama:1

# all scales/workers (smoke + formal)
TPI_SMOKE_NODES="$SMOKE_NODES_CSV" \
TPI_DP8_NODES="$DP8_NODES_CSV" \
TPI_DP16_NODES="$DP16_NODES_CSV" \
TPI_DP32_NODES="$DP32_NODES_CSV" \
bash benchmarks/tpi/scripts/run_ratio_extension_campaign.sh
```

**Contribution grid original ratios**

```bash
TPI_NODES="$FOUR_NODES_CSV" TPI_SMOKE_NODES="$SMOKE_NODES_CSV" \
bash benchmarks/tpi/scripts/run_contribution_grid_campaign.sh "$FOUR_NODES_CSV"
```

The extension campaign above also runs the contribution-grid extension jobs
(9 jobs) through `run_ratio_extension_job.sh grid ...`; single jobs can be
launched the same way.

### 5. Aggregate and render

```bash
export TPI_DATA_ROOT=/shared/tpi-data

for scale in dp8 dp16 dp32; do
  python3 benchmarks/tpi/scripts/summarize_aligned_scale.py "$scale"
  python3 benchmarks/tpi/scripts/summarize_aligned_scale.py "$scale" --ratio-extension
done

python3 benchmarks/tpi/scripts/build_contribution_grid_figure.py
```

Outputs:

- Direct-total summaries:
  - `$TPI_DATA_ROOT/aligned_<scale>_summary.json`
  - `$TPI_DATA_ROOT/aligned_<scale>_cell_summary.csv`
  - `$TPI_DATA_ROOT/aligned_<scale>_ratio_extension_summary.json`
  - `$TPI_DATA_ROOT/aligned_<scale>_ratio_extension_cell_summary.csv`
- Contribution-grid data and figure:
  - `$TPI_DATA_ROOT/contribution_grid/contribution_grid.data`
  - `$TPI_DATA_ROOT/contribution_grid/contribution_grid_speedup.png`
  - nine per-model/scale panels under `$TPI_DATA_ROOT/contribution_grid/figures/`
- Direct-total 9-panel figure: rendered from the aligned summaries by the
  external plot script/data placed in `TPI_MAIN_PIC_DIR` (see
  `benchmarks/tpi/README.md`; the script and data are not tracked in this
  repository).

`verify_ratio_extension.py` and `write_ratio_extension_docs.py` additionally
require the external `TPI_MAIN_PIC_DIR` direct-total data/plot script.

## Mapping from paper figures to code

| Figure / study | Measurement entry point | Aggregator / renderer |
|---|---|---|
| Direct-total speedup across DP scales | `probe_aligned_target.py` (9 arms, 3 runs per cell) | `summarize_aligned_scale.py`; external `TPI_MAIN_PIC_DIR` scales plot |
| Four-arm Top-k optimization breakdown | `probe_contribution_grid.py` (arms a/b/c/d) | `build_contribution_grid_figure.py` (validates 72 cells / 18 jobs / 288 bars) |

## Validation checklist

- `harness_result.json` has `status == "PASS"`, `numeric_gates.status ==
  "PASS"`, `measurement_status == "MEASURED_CUDA_EVENTS"`, `warmup == 25`,
  `iters == 120`, `numeric_only == false`, `smoke == false`.
- Direct-total: `summarize_aligned_scale.py` reports 9 cells (original) or 3
  cells (extension) per model, 3 independent runs per cell.
- Contribution grid: `build_contribution_grid_figure.py` prints `validated 72
  cells / 18 jobs / 288 bars`; each grid job has 4 arms per ratio and the
  contribution identity `T_a - T_d == saved_b + saved_c + saved_d`.
- All probes record `max_memory_allocated_gib_rank_max` and per-rank raw
  samples for independent recomputation.
