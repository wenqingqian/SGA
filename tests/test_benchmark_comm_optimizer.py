"""CPU coverage of the communication/optimizer benchmark."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sga.backends.torch_pipelined_index import CompactLaunch
from benchmarks import comm_optimizer_microbench as bench


def test_trimmed_rank_max():
    assert bench.trimmed_mean(range(120)) == 59.5
    result = bench.summarize_phase([list(range(120)), list(range(1, 121))])
    assert result["trimmed_ms_by_rank"] == [59.5, 60.5]
    assert result["rank_max_ms"] == 60.5
    with pytest.raises(ValueError):
        bench.trimmed_mean([1, 2])


@pytest.mark.parametrize("flags", [
    ["--numel", "0"], ["--iters", "2"], ["--warmup", "-1"],
    ["--ratios", "nan"], ["--ratios", "0.2,0.2"],
    ["--arms", "unknown"], ["--arms", "dense,dense"],
    ["--numel", str(2 ** 31 - 1024)], ["--seed", "-1"],
    ["--ratios", ""], ["--ratios", "0"], ["--ratios", "1.1"],
])
def test_invalid_arguments(flags):
    with pytest.raises(ValueError):
        bench.parse_args(["--out", "result.json", *flags])


def test_fallbacks():
    for leg in bench.edge_legs():
        support = bench.exact_support(bench.EDGE_NUMEL, leg.coords, "cpu")
        k = support.idx.numel()
        bounds = () if not k else ((0, k // 2), (k // 2, k))
        handle = CompactLaunch(torch.empty(k), bounds, (), None, support)
        plan = bench.plan_from_handle(handle)
        assert (plan.consumer, plan.reason) == (leg.consumer, leg.reason)
    assert bench.joined_reason("unrecognized refusal") is None

    class InvalidHandle:
        bounds = ((0, 1),)

        @property
        def ranges(self):
            raise ValueError("unrecognized refusal")

    with pytest.raises(ValueError, match="unrecognized"):
        bench.plan_from_handle(InvalidHandle())


def test_bitwise_signed_zero():
    assert not bench.bitwise_equal(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert bench.bitwise_equal(torch.tensor([1.0]), torch.tensor([1.0]))


def test_fill_state_across_chunks(monkeypatch):
    monkeypatch.setattr(bench, "STATE_CHUNK", 1024)
    whole = bench.fresh_bucket(4099, "cpu")
    part = bench.fresh_bucket(2500, "cpu", base=777)
    for name in ("param", "m", "v"):
        assert bench.bitwise_equal(getattr(part, name),
                                   getattr(whole, name)[777:3277])


def test_consumer_waits_only_for_contributing_slices(monkeypatch):
    calls = []

    class Stream:
        def wait_event(self, event):
            calls.append(("wait", event))

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self, stream):
            calls.append(("done", self))

    class Handle:
        ar_done = ("first", "second")
        side_done = "side"
        values = torch.empty(0)

        def join(self):
            calls.append(("join", None))

    monkeypatch.setattr(torch.cuda, "current_stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(bench, "step_range", lambda *args: calls.append(
        ("opt", args[-1].wait_slices)))
    ranges = (SimpleNamespace(wait_slices=(0,)),
              SimpleNamespace(wait_slices=(0, 1)))
    plan = bench.ConsumerPlan(((0, 1), (1, 2)), ranges, None)
    bench.consume(Handle(), plan, None, None, None, stream=Stream())
    assert calls[:5] == [("wait", "first"), ("opt", (0,)),
                          ("wait", "first"), ("wait", "second"),
                          ("opt", (0, 1))]
    assert calls[-1] == ("join", None)


def test_row_and_schema():
    phase = bench.summarize_phase([[1, 2, 3], [2, 3, 4]])
    geometry = dict(ratio=0.2, numel=100, k=20, realized_ratio=0.2)
    phases = dict(comm=phase, opt=phase, total=phase)
    row = bench.build_row(bench.ARMS[3], geometry, phases, 15, [1, 2], {})
    assert row["comm_ms"] == 3
    assert row["U"] == 1
    assert row["additivity_ms"] == -3
    config = bench.parse_args(["--smoke", "--out", "result.json"])
    report = bench.build_report(config, 2, "SMOKE_NOT_A_RESULT", [],
                                {"status": "PASS"}, {}, [row], [1, 2])
    assert report["schema"] == bench.SCHEMA
    assert json.loads(json.dumps(report))["world_size"] == 2


def test_cpu_smoke(tmp_path, monkeypatch):
    assert not dist.is_initialized()
    out = tmp_path / "result.json"
    rendezvous = tmp_path / "rendezvous"
    config = bench.parse_args(["--smoke", "--numel", "8192", "--iters", "3",
                               "--ratios", "0.000001,0.2", "--warmup", "0",
                               "--out", str(out)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous.as_uri(),
                            rank=0, world_size=1)
    try:
        bench.run(config, dist.group.WORLD, torch.device("cpu"))
    finally:
        dist.destroy_process_group()
        torch.set_num_threads(threads)
    report = json.loads(out.read_text())
    assert report["status"] == report["numeric_gates"]["status"] == "PASS"
    assert {row["arm"] for row in report["rows"]} == set(bench.ARM_NAMES)
    assert len(report["aa_deltas"]) == 4
    assert len(report["numeric_gates"]["ratios"]) == 2
    assert report["numeric_gates"]["not_ready_control"]["status"] == (
        "SKIPPED_NO_DEVICE_STREAMS")
    candidate_rows = [row for row in report["rows"]
                      if row["arm"] == bench.CANDIDATE]
    assert [row["consumer"] for row in candidate_rows] == ["joined", "ranges"]
    for row in report["rows"]:
        for phase in ("comm", "opt", "total"):
            summary = row["per_rank"][phase]
            assert summary["rank_max_ms"] == max(summary["trimmed_ms_by_rank"])
            assert len(summary["ms_iter_by_rank"][0]) == 3
    assert "2**31" not in out.read_text()
    assert str(tmp_path) not in out.read_text()
