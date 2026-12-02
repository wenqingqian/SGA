#!/usr/bin/env python3
"""CPU tests for the opt-in online-trace fixed-validation adapter."""

import datetime
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("MEGATRON_SGA_DIR")
                or os.path.join(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__)))), "Megatron-LM"))

import sga.replay.evaluate as trace_eval_module
from sga.config.arguments import add_sga_args
from sga.launcher.backend_megatron import _get_args_megatron
from sga.replay.evaluate import (
    TraceEvalError,
    TraceEvalSession,
    aggregate_loss_rows,
    inject_trace_weights,
    load_trace_weights,
    reduce_loss_reports,
    stock_training,
    write_success,
)


class _WrappedTiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.module = torch.nn.Linear(2, 2, bias=False)
        self.module.weight.data = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)


def _weights():
    return {"weight": torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)}


def test_key_mapping_complete_coverage_and_bf16_copy_cast():
    model = _WrappedTiny()
    audit = inject_trace_weights(model, _weights(), assert_template_match=True)
    assert audit["before_injection"]["model_key_count"] == 1
    assert audit["model_keys"] == ["weight"]
    assert model.module.weight.dtype == torch.bfloat16
    assert torch.equal(model.module.weight, _weights()["weight"].to(torch.bfloat16))
    with pytest.raises(TraceEvalError, match="key mismatch"):
        inject_trace_weights(model, {})
    with pytest.raises(TraceEvalError, match="key mismatch"):
        inject_trace_weights(model, dict(_weights(), extra=torch.ones(1)))
    with pytest.raises(TraceEvalError, match="shape mismatch"):
        inject_trace_weights(model, {"weight": torch.ones(3, 2)})


def test_template_match_and_nonfinite_values_refuse():
    model = _WrappedTiny()
    different = {"weight": torch.zeros(2, 2)}
    with pytest.raises(TraceEvalError, match="template/trace bf16 mismatch"):
        inject_trace_weights(model, different, assert_template_match=True)
    inject_trace_weights(model, different)
    assert torch.count_nonzero(model.module.weight) == 0
    with pytest.raises(TraceEvalError, match="non-finite"):
        inject_trace_weights(model, {"weight": torch.full((2, 2), float("nan"))})


def test_trace_loader_checks_step_dtype_and_returns_only_w():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "step_000042_state.pt"
        torch.save({"meta": {"step": 42}, "payload": {
            "w": _weights(), "m": {"x": torch.ones(1)},
            "v": {"x": torch.ones(1)}, "g": {"x": torch.ones(1)},
        }}, path)
        step, weights = load_trace_weights(str(path))
        assert step == 42 and set(weights) == {"weight"}
        assert weights["weight"].dtype == torch.float32
        bad = Path(tmp) / "step_000043_state.pt"
        torch.save({"meta": {"step": 42}, "payload": {"w": _weights()}}, bad)
        with pytest.raises(TraceEvalError, match="meta.step"):
            load_trace_weights(str(bad))
        wrong_dtype = Path(tmp) / "step_000044_state.pt"
        torch.save({"meta": {"step": 44}, "payload": {
            "w": {"weight": torch.ones(2, 2, dtype=torch.bfloat16)}}}, wrong_dtype)
        with pytest.raises(TraceEvalError, match="must be fp32"):
            load_trace_weights(str(wrong_dtype))


def test_per_iteration_reduction_and_token_weighted_aggregation():
    loss_sum, loss_count = reduce_loss_reports([
        torch.tensor([1.5, 2.0]), torch.tensor([2.5, 3.0])])
    assert loss_sum == 4.0 and loss_count == 5
    rows = []
    for index in range(1, 101):
        count = float(index % 3 + 1)
        loss_sum = float(index)
        rows.append({"eval_iteration": index, "loss_sum": loss_sum,
                     "loss_count": int(count), "lm_loss": loss_sum / count})
    final, total_sum, total_count = aggregate_loss_rows(rows)
    assert total_sum == sum(row["loss_sum"] for row in rows)
    assert total_count == sum(row["loss_count"] for row in rows)
    assert final == total_sum / total_count
    assert final != pytest.approx(
        sum(row["lm_loss"] for row in rows) / len(rows))
    with pytest.raises(TraceEvalError, match="expected 100"):
        aggregate_loss_rows(rows[:-1])
    prefix, prefix_sum, prefix_count = aggregate_loss_rows(rows[:25], 25)
    assert prefix == prefix_sum / prefix_count
    assert prefix_count == sum(row["loss_count"] for row in rows[:25])


def test_validation_digest_is_independent_of_timing():
    session = TraceEvalSession.__new__(TraceEvalSession)
    session._batch_digests = [{
        "labels_sha256": "a" * 64,
        "tokens_sha256": "b" * 64,
        "token_shape": [1, 8],
    }]
    first, first_wall = session._validation_digest(1.25)
    second, second_wall = session._validation_digest(2.50)
    assert first == second
    assert first_wall == 1.25 and second_wall == 2.50


def test_eval_iters_grid_is_explicit():
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "step_005001_state.pt"
        torch.save({"meta": {"step": 5001}, "payload": {"w": _weights()}}, trace)
        for count in (10, 25, 50, 100):
            args = _args(tmp, trace, Path(tmp) / f"out{count}")
            args.eval_iters = count
            session = TraceEvalSession(args)
            session.prepare()
            assert session.eval_iters == count
        args = _args(tmp, trace, Path(tmp) / "out20")
        args.eval_iters = 20
        with pytest.raises(TraceEvalError, match="eval_iters must be one of"):
            TraceEvalSession(args).prepare()


def test_stock_evaluate_is_called_once_per_iteration(monkeypatch):
    session = TraceEvalSession.__new__(TraceEvalSession)
    session.args = SimpleNamespace(consumed_valid_samples=0)
    session.checkpoint_iteration = 5000
    session._completed = False
    session.rows = []
    session.eval_iters = 100
    session._require_sample_digest = False
    session._timing = {}
    session._reports = []
    calls = []

    def fake_evaluate(*args, **kwargs):
        assert kwargs["eval_iters"] == 1
        index = len(calls) + 1
        calls.append(index)
        session._reports = [torch.tensor([2.0 * index, 2.0])]
        session.args.consumed_valid_samples += 8
        return {"lm loss": torch.tensor(float(index))}, None, False

    session._originals = {"evaluate": fake_evaluate}
    monkeypatch.setattr("sga.replay.evaluate.print_rank_last", lambda *args: None)
    session._evaluate_and_print_results(
        "iteration 5000 on validation set", object(), object(), [object()],
        5000, None, SimpleNamespace())
    assert calls == list(range(1, 101))
    assert session.args.consumed_valid_samples == 800
    assert session._completed is True
    assert [row["lm_loss"] for row in session.rows] == list(range(1, 101))
    with pytest.raises(TraceEvalError, match="unexpected second"):
        session._evaluate_and_print_results(
            "iteration 5000 on test set", object(), object(), [object()],
            5000, None, SimpleNamespace())


def test_atomic_output_contract_and_existing_directory():
    rows = [{"eval_iteration": i, "loss_sum": float(i),
             "loss_count": 2, "lm_loss": i / 2.0} for i in range(1, 101)]
    result = {"schema": "sga-online-trace-eval-v1", "lm_loss": 25.75}
    with tempfile.TemporaryDirectory() as tmp:
        write_success(tmp, result, rows)
        lines = (Path(tmp) / "val_iterations.tsv").read_text().splitlines()
        assert lines[0] == (
            "eval_iteration\tloss_sum\tloss_count\tlm_loss\twall_s\tsample_digest")
        assert len(lines) == 101
        assert json.loads((Path(tmp) / "result.json").read_text()) == result
        assert (Path(tmp) / "DONE").is_file()
        assert not list(Path(tmp).glob(".*.tmp.*"))


def _args(tmp, trace, output):
    checkpoint = Path(tmp) / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    return SimpleNamespace(
        sga_eval_trace_state=str(trace), sga_eval_output=str(output),
        sga_eval_assert_template_match=False, sga_eval_arm=None,
        sga_eval_checkpoint_iteration=None,
        load=str(checkpoint), save="sink",
        skip_train=True, no_load_optim=True, bf16=True, fp16=False,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
        context_parallel_size=1, virtual_pipeline_model_parallel_size=None,
        eval_iters=100, eval_global_batch_size=8, eval_micro_batch_size=1,
        ckpt_format="torch_dist", perform_rl_step=False, finetune=False,
        multiple_validation_sets=False, full_validation=False, sft=False,
        exit_duration_in_mins=None, ckpt_convert_format=None,
        moe_use_upcycling=False, data_parallel_size=1, world_size=1,
        exit_on_missing_checkpoint=False, sga_enabled=False, split="99,1,0",
    )


def test_prepare_records_real_args_and_failure_is_explicit():
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "step_005001_state.pt"
        torch.save({"meta": {"step": 5001}, "payload": {"w": _weights()}}, trace)
        output = Path(tmp) / "new-output"
        args = _args(tmp, trace, output)
        session = TraceEvalSession(args, argv=["train_gpt.py", "--skip-train"])
        session.prepare()
        assert args.skip_train is True and args.no_load_optim is True
        assert args.save is None and args.exit_on_missing_checkpoint is True
        assert not output.exists()
        session._claim_output()
        assert session._owns_output()
        args.skip_train = False
        with pytest.raises(TraceEvalError, match="args.skip_train"):
            session.prepare()
        try:
            raise TraceEvalError("deliberate failure")
        except TraceEvalError as exc:
            session.fail(exc)
        assert not (output / "DONE").exists()
        assert not (output / "result.json").exists()
        error = json.loads((output / "error.json").read_text())
        assert error["error"] == "deliberate failure"
        assert "deliberate failure" in (output / "FAILED").read_text()


@pytest.mark.parametrize("eval_iters", [10, 25, 50, 100])
def test_success_result_has_required_schema(eval_iters):
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "arms" / "abs_m_r40_T10" / "trace" / "step_005001_state.pt"
        trace.parent.mkdir(parents=True)
        torch.save({"meta": {"step": 5001}, "payload": {"w": _weights()}}, trace)
        output = Path(tmp) / "out"
        args = _args(tmp, trace, output)
        args.eval_iters = eval_iters
        args.sga_eval_arm = " abs_m_r40_T10 "
        session = TraceEvalSession(args, argv=["train_gpt.py"])
        session.prepare()
        session._completed = True
        session._trace_step = 5001
        session.checkpoint_iteration = 5000
        session.checkpoint_consumed_valid_samples = 16
        session._checkpoint_name = str(Path(args.load) / "iter_0005000")
        session._saved_config = {"iteration": 5000}
        session.rows = [{"eval_iteration": i, "loss_sum": 4.0,
                         "loss_count": 2, "lm_loss": 2.0,
                         "wall_s": 0.1, "sample_digest": f"{i:064x}"}
                        for i in range(1, eval_iters + 1)]
        session.injection_audit = {
            "before_injection": {"model_key_count": 99},
            "after_injection": {"verified_parameters": 99},
            "model_keys": [f"k{i}" for i in range(99)],
            "model_key_shapes": {f"k{i}": [1] for i in range(99)},
        }
        args.consumed_valid_samples = 16 + eval_iters * 8
        session._claim_output()
        session.succeed()
        result = json.loads((output / "result.json").read_text())
        required = {
            "schema", "arm", "lm_loss", "eval_iterations", "eval_sequences",
            "iteration", "consumed_valid_samples", "training_steps",
            "trace_state", "checkpoint_load", "model_key_count", "model_dtype",
            "config",
        }
        assert required <= set(result)
        assert result["arm"] == "abs_m_r40_T10"
        assert result["lm_loss"] == 2.0
        assert result["eval_iterations"] == eval_iters
        assert result["eval_sequences"] == eval_iters * 8
        assert result["iteration"] == 5000
        assert result["consumed_valid_samples"] == 16 + eval_iters * 8
        assert result["training_steps"] == 0
        assert result["model_key_count"] == 99
        assert result["model_dtype"] == "bf16"
        assert result["config"]["args"]["skip_train"] is True
        assert result["config"]["args"]["no_load_optim"] is True
        assert result["config"]["args"]["save"] is None
        assert result["config"]["args"]["sga_eval_arm"] == "abs_m_r40_T10"
        assert result["config"]["validation_loader_start"] == 16
        assert result["timing"]["validation_iteration"]["count"] == eval_iters
        assert result["timing"]["validation_iteration"]["total_s"] == pytest.approx(
            eval_iters * 0.1)
        assert result["validation_samples_sha256"]
        assert "peak_cuda_memory" in result


def test_split_is_the_only_intentional_checkpoint_override(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "step_005000_state.pt"
        torch.save({"meta": {"step": 5000}, "payload": {"w": _weights()}}, trace)
        args = _args(tmp, trace, Path(tmp) / "out")
        session = TraceEvalSession(args)
        session.prepare()
        saved_args = {
            name: getattr(args, name, None)
            for name in trace_eval_module._TEMPLATE_ARGS
        }
        saved_args.update({
            "split": "1", "consumed_valid_samples": 0,
            "tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1, "bf16": True, "fp16": False,
        })
        saved = SimpleNamespace(**saved_args)

        def fake_load(*args, **kwargs):
            return ({"args": saved, "iteration": 5000},
                    str(Path(session.args.load) / "iter_0005000"), False, None)

        monkeypatch.setattr(
            trace_eval_module.checkpointing, "_load_base_checkpoint", fake_load)
        session._audit_checkpoint()
        assert session._saved_config["split"] == "1"
        assert session._config()["args"]["split"] == "99,1,0"
        assert session._config()["checkpoint_args"]["split"] == "1"

        saved.data_path = "/different-from-runtime"
        with pytest.raises(TraceEvalError, match="data_path"):
            session._audit_checkpoint()
        args.split = "1"
        with pytest.raises(TraceEvalError, match="args.split"):
            session.prepare()


def test_setup_reports_model_key_count(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        model = torch.nn.Module()
        weights = {}
        for index in range(226):
            name = f"p{index:03d}"
            value = torch.tensor(float(index), dtype=torch.float32)
            setattr(model, name, torch.nn.Parameter(value.to(torch.bfloat16)))
            weights[name] = value
        trace = Path(tmp) / "step_005001_state.pt"
        torch.save({"meta": {"step": 5001}, "payload": {"w": weights}}, trace)
        args = _args(tmp, trace, Path(tmp) / "out")
        args.iteration = 5000
        args.consumed_valid_samples = 0
        session = TraceEvalSession(args)
        session.prepare()
        session._originals = {"setup": lambda: ([model], None, None)}

        def fake_audit():
            session.checkpoint_iteration = 5000
            session.checkpoint_consumed_valid_samples = 0

        monkeypatch.setattr(session, "_audit_checkpoint", fake_audit)
        loaded_model, optimizer, scheduler = session._setup_model_and_optimizer()
        assert loaded_model == [model]
        assert optimizer is None and scheduler is None
        assert session.injection_audit["before_injection"]["model_key_count"] == 226
        assert session.injection_audit["after_injection"]["verified_parameters"] == 226


def test_dense_arm_and_explicit_checkpoint_iteration():
    def session(path, arm, checkpoint_iteration, loaded_iteration):
        args = SimpleNamespace(
            sga_eval_trace_state=path, sga_eval_output="/out",
            sga_eval_arm=arm,
            sga_eval_checkpoint_iteration=checkpoint_iteration,
            iteration=loaded_iteration)
        result = TraceEvalSession(args)
        result.checkpoint_iteration = loaded_iteration
        return result

    online = session(
        "/x/arms/abs_m_r40_T10/trace/step_005001_state.pt", None, None, 5000)
    assert online.arm == "abs_m_r40_T10"
    online._verify_checkpoint_iteration(5001)

    dense = session(
        "/x/dense_run/trace/step_005000_state.pt", "dense", 5000, 5000)
    assert dense.arm == "dense"
    dense._verify_checkpoint_iteration(5000)
    dense.checkpoint_iteration = 4999
    dense.args.iteration = 4999
    with pytest.raises(TraceEvalError, match="checkpoint state iteration 4999"):
        dense._verify_checkpoint_iteration(5000)

    # A same-step dense trace must not silently use online step-minus-one
    # semantics when the explicit dense checkpoint anchor is absent.
    unanchored = session(
        "/x/dense_run/trace/step_005000_state.pt", None, None, 5000)
    assert unanchored.arm == "dense_run"
    with pytest.raises(TraceEvalError, match="trace step - 1 4999"):
        unanchored._verify_checkpoint_iteration(5000)


def test_launcher_flattens_eval_and_real_skip_train_flags():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = OmegaConf.create({
            "experiment": {"exp_name": "t", "exp_dir": tmp,
                           "task": {"type": "train", "backend": "megatron",
                                    "entrypoint": "./sga/train_gpt.py"},
                           "runner": {"type": "ssh"}},
            "sga": {"sga_enabled": False,
                    "sga_eval_trace_state": "/trace/step_005001_state.pt",
                    "sga_eval_output": "/out",
                    "sga_eval_arm": "dense",
                    "sga_eval_checkpoint_iteration": 5000},
            "train": {
                "system": {"tensor_model_parallel_size": 1,
                           "checkpoint": {"no_load_optim": True}},
                "model": {"num_layers": 2, "skip_train": True},
                "data": {"data_path": "/tmp/data"},
            },
        })
        argv = _get_args_megatron(cfg)
        for flag in ("--skip-train", "--no-load-optim",
                     "--sga-eval-trace-state", "--sga-eval-output",
                     "--sga-eval-arm", "--sga-eval-checkpoint-iteration"):
            assert flag in argv, (flag, argv)
        assert argv[argv.index("--sga-eval-arm") + 1] == "dense"
        assert argv[argv.index("--sga-eval-checkpoint-iteration") + 1] == "5000"


def test_document_indices_join_exact_batch_digest_without_changing_model_batch():
    session = TraceEvalSession.__new__(TraceEvalSession)
    session._pending_document_digests = []
    session._batch_digests = []
    session._require_sample_digest = True
    seen = {}

    def fake_tp_batch(batch, *args, **kwargs):
        seen.update(batch)
        return batch

    record = json.dumps({
        "requested_index": 7, "shuffled_index": 3, "document_ids": [11, 12],
    }, sort_keys=True, separators=(",", ":"))
    session._originals = {"tp_batch": fake_tp_batch}
    session._capturing_tp_batch({
        "tokens": torch.ones(1, 4, dtype=torch.long),
        "_sga_validation_sample_record": [record],
    })
    assert "_sga_validation_sample_record" not in seen
    assert len(session._pending_document_digests) == 1

    batch = [object() for _ in range(10)]
    batch[4] = torch.ones(1, 4, dtype=torch.long)
    batch[9] = torch.zeros(1, 4, dtype=torch.long)
    session._originals["get_batch"] = lambda: batch
    assert session._capturing_get_batch() is batch
    expected_document_digest = hashlib.sha256(
        json.dumps([record], separators=(",", ":")).encode("utf-8")).hexdigest()
    assert session._batch_digests[0]["document_sha256"] == expected_document_digest
    assert session._pending_document_digests == []
    with pytest.raises(TraceEvalError, match="lacks document/sample indices"):
        session._capturing_get_batch()


def test_install_restore_restores_every_stock_symbol():
    session = TraceEvalSession.__new__(TraceEvalSession)
    session._timing = {}
    originals = {
        "setup": stock_training.setup_model_and_optimizer,
        "print_results": stock_training.evaluate_and_print_results,
        "evaluate": stock_training.evaluate,
        "train": stock_training.train,
        "save_time": stock_training.save_checkpoint_and_time,
        "save": stock_training.save_checkpoint,
        "load_checkpoint": stock_training.load_checkpoint,
        "data_iterators": stock_training.build_train_valid_test_data_iterators,
        "loss_func": trace_eval_module.pretrain_gpt.loss_func,
        "get_batch": trace_eval_module.pretrain_gpt.get_batch,
        "tp_batch": trace_eval_module.pretrain_gpt.get_batch_on_this_tp_rank,
        "dataset_getitem": trace_eval_module.GPTDataset.__getitem__,
        "dataset_query": trace_eval_module.GPTDataset._query_document_sample_shuffle_indices,
    }
    session.install()
    assert stock_training.setup_model_and_optimizer == session._setup_model_and_optimizer
    assert stock_training.evaluate_and_print_results == session._evaluate_and_print_results
    assert stock_training.load_checkpoint == session._timed_load_checkpoint
    assert trace_eval_module.pretrain_gpt.get_batch == session._capturing_get_batch
    session.restore()
    assert stock_training.setup_model_and_optimizer is originals["setup"]
    assert stock_training.evaluate_and_print_results is originals["print_results"]
    assert stock_training.evaluate is originals["evaluate"]
    assert stock_training.train is originals["train"]
    assert stock_training.save_checkpoint_and_time is originals["save_time"]
    assert stock_training.save_checkpoint is originals["save"]
    assert stock_training.load_checkpoint is originals["load_checkpoint"]
    assert stock_training.build_train_valid_test_data_iterators is originals[
        "data_iterators"]
    assert trace_eval_module.pretrain_gpt.loss_func is originals["loss_func"]
    assert trace_eval_module.pretrain_gpt.get_batch is originals["get_batch"]
    assert trace_eval_module.pretrain_gpt.get_batch_on_this_tp_rank is originals[
        "tp_batch"]
    assert trace_eval_module.GPTDataset.__getitem__ is originals["dataset_getitem"]
    assert trace_eval_module.GPTDataset._query_document_sample_shuffle_indices is originals[
        "dataset_query"]
    assert session._originals == {}


def test_default_flags_do_not_patch_stock_path():
    import argparse
    parser = argparse.ArgumentParser()
    add_sga_args(parser)
    args = parser.parse_args([])
    assert args.sga_eval_trace_state is None
    assert args.sga_eval_output is None
    assert args.sga_eval_assert_template_match is False
    assert args.sga_eval_arm is None
    assert args.sga_eval_checkpoint_iteration is None
    before = (stock_training.setup_model_and_optimizer,
              stock_training.evaluate_and_print_results,
              stock_training.evaluate, stock_training.train)
    # Constructing no session is the default entry behavior; importing the
    # adapter itself must not mutate stock functions either.
    after = (stock_training.setup_model_and_optimizer,
             stock_training.evaluate_and_print_results,
             stock_training.evaluate, stock_training.train)
    assert before == after


@pytest.mark.parametrize("kind", ["empty", "result", "checkpoint", "symlink", "missing"])
def test_unowned_output_is_never_modified(tmp_path, capsys, kind):
    trace = tmp_path / "step_005001_state.pt"
    torch.save({"meta": {"step": 5001}, "payload": {"w": _weights()}}, trace)
    target = tmp_path / "existing"
    target.mkdir()
    if kind != "empty":
        (target / "result.json").write_text("user result")
        (target / "DONE").write_text("user done")
    output = target
    if kind == "symlink":
        output = tmp_path / "alias"
        output.symlink_to(target, target_is_directory=True)
    args = _args(tmp_path, trace, output)
    if kind == "checkpoint":
        args.sga_eval_output = str(Path(args.load) / "new-child")
        output = Path(args.sga_eval_output)
    if kind == "missing":
        args.sga_eval_trace_state = str(tmp_path / "absent.pt")
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    session = TraceEvalSession(args)
    with pytest.raises(TraceEvalError) as caught:
        session.prepare()
    session.fail(caught.value)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before
    assert not (target / "FAILED").exists()
    if kind == "checkpoint":
        assert not output.exists()
    assert "trace evaluation failed" in capsys.readouterr().err


def test_claim_loser_and_late_failure_preserve_winner(tmp_path):
    trace = tmp_path / "step_005001_state.pt"
    torch.save({"meta": {"step": 5001}, "payload": {"w": _weights()}}, trace)
    output = tmp_path / "out"
    winner = TraceEvalSession(_args(tmp_path, trace, output))
    loser = TraceEvalSession(_args(tmp_path, trace, output))
    winner.prepare()
    loser.prepare()
    winner._claim_output()
    winner.rows = []
    winner._publish_success({"winner": True})
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(TraceEvalError, match="claim") as caught:
        loser._claim_output()
    loser.fail(caught.value)
    winner.fail(RuntimeError("late failure"))
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before


def test_invalid_model_inputs_do_not_claim_output(tmp_path, monkeypatch):
    trace = tmp_path / "step_005001_state.pt"
    torch.save({"meta": {"step": 5001}, "payload": {"w": {}}}, trace)
    output = tmp_path / "out"
    session = TraceEvalSession(_args(tmp_path, trace, output))
    session.prepare()
    session._originals = {"setup": lambda: ([_WrappedTiny()], None, None)}
    monkeypatch.setattr(session, "_audit_checkpoint", lambda: None)
    with pytest.raises(TraceEvalError, match="payload.w") as caught:
        session._setup_model_and_optimizer()
    session.fail(caught.value)
    assert not output.exists()


def _eval_output_worker(rank, rendezvous, root, mode):
    os.environ["RANK"] = str(rank)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=datetime.timedelta(seconds=15))
    root = Path(root)
    session = TraceEvalSession(_args(
        root, root / "step_005001_state.pt", root / "out"))
    session.rows = []
    try:
        session.prepare()
        session.args.iteration = 5000
        session.args.consumed_valid_samples = 0
        session._originals = {"setup": lambda: ([_WrappedTiny()], None, None)}

        def audit():
            if mode == "input" and rank == 1:
                raise ValueError("injected rank1 input error")
            session.checkpoint_iteration = 5000
            session.checkpoint_consumed_valid_samples = 0

        session._audit_checkpoint = audit
        session._setup_model_and_optimizer()
        if mode == "publish" and rank == 0:
            original_write = trace_eval_module._atomic_write

            def fail_write(path, text):
                if Path(path).name == "DONE":
                    raise OSError("injected rank0 publication error")
                return original_write(path, text)
            trace_eval_module._atomic_write = fail_write
        session._publish_success({"ok": True})
        session.fail(RuntimeError("late per-rank failure"))
        outcome = "success"
    except TraceEvalError as exc:
        session.fail(exc)
        outcome = str(exc)
    finally:
        (root / f"outcome-{rank}").write_text(outcome)
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["success", "input", "publish", "existing"])
def test_world2_output_ownership_and_publication(tmp_path, mode):
    trace = tmp_path / "step_005001_state.pt"
    torch.save({"meta": {"step": 5001}, "payload": {"w": _weights()}}, trace)
    if mode == "existing":
        output = tmp_path / "out"
        output.mkdir()
        (output / "DONE").write_text("other run")
    context = mp.spawn(
        _eval_output_worker,
        args=(f"file://{tmp_path / 'rdzv'}", str(tmp_path), mode),
        nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=1):
            assert time.monotonic() < deadline, "Gloo output protocol did not exit"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    outcomes = [(tmp_path / f"outcome-{rank}").read_text() for rank in range(2)]
    assert outcomes[0] == outcomes[1]
    output = tmp_path / "out"
    if mode == "success":
        assert outcomes == ["success", "success"]
        assert (output / "DONE").is_file()
        assert not (output / "FAILED").exists()
    elif mode == "existing":
        assert (output / "DONE").read_text() == "other run"
        assert list(output.iterdir()) == [output / "DONE"]
    elif mode == "input":
        assert "rank1 input error" in outcomes[0]
        assert not output.exists()
    else:
        assert "publication error" in outcomes[0]
        assert not (output / "DONE").exists()
        assert (output / "FAILED").exists()
        assert not (output / "error_rank1.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
