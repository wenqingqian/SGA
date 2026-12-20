# TPI benchmark suite

Self-contained replica of the `torch_pipelined_index` communication and
optimizer microbenchmarks, kept under `benchmarks/tpi/` for direct-total,
four-arm contribution, multi-bucket AR and twin-readiness testing.

The suite measures one native flat fp32 bucket with real model `abs(m)`
supports, production kernels/backends and synthetic payloads. It is not a
training throughput, convergence or production-adoption measurement. The
aligned-range arm holds the clip coefficient at exactly 1.0.

## Layout

```text
benchmarks/tpi/
├── .gitignore
├── README.md
├── core/                  # versioned sparse-allreduce choreographies
│   ├── __init__.py
│   ├── bench_core.py
│   ├── torch_pipeline_index_0.py
│   ├── torch_pipeline_index_1.py
│   └── torch_pipeline_index_2.py
├── fixtures/              # tracked sanitized JSON fixtures (10 files)
├── data/                  # writable outputs (gitignored)
└── scripts/
    ├── tpi_paths.py       # shared path/env configuration
    ├── s7_harness.py      # real-data model harness
    ├── probe23_optwindow.py
    ├── probe8_regime.py
    ├── <32 migrated Python scripts>
    └── <16 migrated shell launch templates>
```

`scripts/` carries 48 migrated files (32 `.py` + 16 `.sh`) plus three
vendored helper modules and `tpi_paths.py`. `core/` contains the five
versioned backend modules used by the probes. Historical result data and
figures are not copied.

## Environment variables

Python probes and helpers resolve paths through `scripts/tpi_paths.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SGA_ROOT` | derived from `benchmarks/tpi` location | SGA source tree imported by probes |
| `TPI_FIXTURE_ROOT` | `benchmarks/tpi/fixtures` | tracked preregistration/geometry fixtures |
| `TPI_DATA_ROOT` | `benchmarks/tpi/data` | writable results and selftest outputs |
| `TPI_ASSET_ROOT` | `benchmarks/tpi/assets` | model trace assets (not tracked) |
| `TPI_EVIDENCE_ROOT` | `TPI_DATA_ROOT` | historical evidence inputs for audit scripts |
| `TPI_MAIN_PIC_DIR` | `TPI_DATA_ROOT/main_pic` | external direct-total figure data/scripts |
| `MEGATRON_SGA_DIR` | sibling `Megatron-LM` | Megatron source for multi-bucket echo |

`TPI_ASSET_ROOT` layout per model (`llama`, `qwen`, `gpt`):

```text
<TPI_ASSET_ROOT>/<model>/catalog.pt
<TPI_ASSET_ROOT>/<model>/step_<step>_state.pt
<TPI_ASSET_ROOT>/<model>/ddp.log          # multi-bucket runtime echo only
```

A missing asset raises a clear error naming the expected directory or file.
`finalize_ratio_extension.sh`, `verify_ratio_extension.py` and
`write_ratio_extension_docs.py` additionally require an external
`direct_total_speedup_scales_plot.py` and `.data` under `TPI_MAIN_PIC_DIR`;
they are not fully self-contained.

Shell launch templates share a common environment contract:

- `SGA_ROOT`, `TPI_LOCAL_ROOT`, `TPI_REMOTE_ROOT` (host and remote views of
  the SGA tree; default to the checkout containing the script);
- `TPI_DATA_ROOT`/`TPI_REMOTE_DATA_ROOT`,
  `TPI_FIXTURE_ROOT`/`TPI_REMOTE_FIXTURE_ROOT`;
- `TPI_SSH_USER`, `TPI_SSH_PORT`, `TPI_SSH_KEY`;
- `TPI_ENV_PREFIX` (command sequence run before `torchrun`, e.g. conda setup);
- `TPI_CONTAINER` (optional container name for local runs);
- `TPI_NCCL_SOCKET_IFNAME`, `TPI_RDZV_HOST`;
- node lists: `NODES_CSV` positional argument, `TPI_NODES`,
  `TPI_SMOKE_NODES`, `TPI_DP8_NODES`, `TPI_DP16_NODES`, `TPI_DP32_NODES`,
  `TPI_RECOVERY_NODES`, `TPI_RECOVERY_OUT`.

These shell files are launch templates; they are checked with `bash -n` but
are not covered by the CPU selftest suite.

## Fixtures

`fixtures/` contains ten sanitized fixtures derived from the original
preregistration and geometry/echo artifacts: only schema/field renames and
path/privacy removal were applied, with numeric values, thresholds and
matrices unchanged.

- `direct_target_preregistration.json`, `aligned_target_preregistration.json`
- `aligned_scale_preregistration.json`,
  `contribution_grid_preregistration.json`,
  `multibucket_ar_preregistration.json`,
  `ratio_extension_preregistration.json`,
  `topk_contribution_case_preregistration.json`
- `multibucket_geometry.json`, `multibucket_runtime_echo.json`,
  `multibucket_geometry_reconstructed_catalog_order.json`

The geometry hash in the runtime echo is recomputed for the sanitized
geometry file. The reconstructed catalog-order fixture keeps
`status == "INVALID_FOR_PER_BUCKET_LAYOUT"` and its rejection semantics.

## Reference hash policy

`probe_direct_target.py` pins the four vendored files
(`core/torch_pipeline_index_0.py`, `core/torch_pipeline_index_2.py`,
`scripts/probe23_optwindow.py`, `scripts/s7_harness.py`) strictly: a mismatch
raises `RuntimeError`. SGA production files (`sga/plugins/optimizer/adamw.py`,
`sga/kernels.py`, `sga/support.py`) are hashed at runtime and recorded in the
result JSON. Set `TPI_STRICT_SGA_SHA256=1` to enforce the recorded baseline
instead of recording only; update both the baseline constants and this README
when intentionally re-pinning.

## Running CPU selftests

From the repository root in the configured Python environment:

```bash
export CUDA_VISIBLE_DEVICES=
for t in selftest_direct_target selftest_aligned_target \
         selftest_judge_direct_target selftest_judge_aligned_target \
         selftest_judge_aligned_confirmation selftest_multibucket_ar; do
  python3 benchmarks/tpi/scripts/$t.py || exit 1
done
```

Selftest outputs are written under `TPI_DATA_ROOT` (`benchmarks/tpi/data/`,
gitignored). All six suites must pass.

## Running GPU probes

Populate `TPI_ASSET_ROOT` and run under `torchrun`, for example:

```bash
torchrun --standalone --nproc_per_node=8 benchmarks/tpi/scripts/probe_contribution_grid.py \
  --model llama --scale dp8 --ratios 0.1,0.2 --run-id 1 \
  --warmup 25 --iters 120 --out benchmarks/tpi/data/grid_dp8_llama
```

The direct and aligned probes are `probe_direct_target.py` and
`probe_aligned_target.py`; multi-bucket and twin readiness use
`probe_multibucket_ar.py` and `probe_twin_readiness.py`.

## Equivalence and boundaries

Relative to the original suite, only paths/imports/env vars, schema and field
renames, and privacy/internal-name removal differ. Timing protocol, numeric
gates, thresholds and statistical aggregation are unchanged. All results are
microbenchmark evidence only: no training-step, convergence, accuracy or
production-adoption claim follows, and the aligned-range arm fixes the clip
coefficient at 1.0.
