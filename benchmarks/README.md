# Communication and optimizer microbenchmark

Run from the SGA root with torch and the SGA environment available. Timings
are meaningful only on a quiet node. Any world size of at least one is
supported.

```bash
# Fast correctness and launch check
torchrun --standalone --nproc_per_node=2 benchmarks/comm_optimizer_microbench.py \
  --smoke --numel 2000000 --ratios 0.2 --iters 20 --warmup 5 --out smoke.json

# Measurement protocol: 120 event samples, sorted samples [15:105]
torchrun --standalone --nproc_per_node=8 benchmarks/comm_optimizer_microbench.py \
  --numel 40000000 --ratios 0.1,0.2 --iters 120 --warmup 25 --out result.json
```

`--arms a,b` selects rows; numeric gates still run. `--seed` controls the
synthetic selection and payloads. `--smoke` supplies small defaults without
overriding explicit sizes or iteration counts. CPU/gloo runs check correctness
with host-clock timings and are explicitly not performance measurements.

## Arms

- `dense`: whole-bucket allreduce and dense AdamW.
- `serial_s1_writeback`: one-slice serial allreduce on the world group,
  scatter-back emission, masked AdamW with fused clearing.
- `serial_s2_compact`: serial two-slice compact allreduce on a high-priority
  twin group, followed by joined compact AdamW.
- `concurrent_s2_compact`: concurrent two-slice communication on two
  high-priority groups, followed by joined compact AdamW; the reference.
- `concurrent_s2_ranges`: the same dual-group communication with AdamW
  consuming aligned dense ranges after their contributing allreduce events.
- The reference and candidate have `_aa` repeats for same-run noise.

Dual-group communication and allreduce-ready optimizer overlap are separate
comparisons: serial compact versus concurrent compact isolates the schedule;
concurrent compact versus concurrent ranges isolates consumer ordering.

## Scope and output

Only production SGA backends, aligned ranges and AdamW kernels are used.
Geometry is a single flat fp32 bucket with seeded random support and synthetic
per-rank payloads and optimizer state. No model or trace assets are required.

The aligned-range arm is **microbenchmark-only**. Its clip coefficient is
exactly 1.0; production clipping requires the global clip coefficient before
committing. Results make no training throughput or convergence claim.

Numeric gates compare candidate and reference values, parameters, moments and
gradient-buffer clearing bitwise. Edge legs cover empty, singleton, small and
odd selections; unavailable aligned ranges take the joined fallback. CUDA
runs include a not-ready sentinel control and contributing-slice NaN canaries.

Each arm independently times staged optimizer-only, communication-only and
direct-total loops. JSON includes raw samples, per-rank trimmed means, their
rank maximum, additivity, utilization relative to dense communication,
per-rank peak allocated memory, dense anchors and A/A deltas. Memory is
allocator-visible residency, not total communicator or device memory.

## TPI benchmark suite

`benchmarks/tpi/` holds the self-contained `torch_pipelined_index`
communication and optimizer microbenchmark suite (probes, judges, CPU
selftests, multi-bucket AR tooling and launch templates). See
[`tpi/README.md`](tpi/README.md) for layout, environment variables, fixtures
and the unified CPU selftest command.
