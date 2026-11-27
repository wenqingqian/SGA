# Copyright (c) 2026, SGA framework contributors.
"""Fixed validation of a trace endpoint through stock Megatron.

The adapter is enabled only by ``--sga-eval-trace-state`` and
``--sga-eval-output``.  It leaves model construction, checkpoint loading,
validation data loading, forward/backward scheduling, and loss reporting to
Megatron, and exposes the token numerator/denominator, validation-batch
content digests, and setup/iteration timings without changing the model
update path (which remains disabled). The output path must not exist, even
as an empty directory. After input validation, rank zero exclusively creates
and owns that directory; failures before ownership are reported only to stderr.
"""

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

import pretrain_gpt
from megatron.core import mpu
from megatron.core.datasets.gpt_dataset import GPTDataset
from megatron.core.datasets.utils import Split
from megatron.training import checkpointing
from megatron.training import print_rank_last
from megatron.training import training as stock_training


_SCHEMA = "sga-online-trace-eval-v1"
_TRACE_NAME = re.compile(r"step_(\d+)_state\.pt$")
_REQUIRED_EVAL_ITERS = 100
_ALLOWED_EVAL_ITERS = {10, 25, 50, 100}
_REQUIRED_EVAL_GLOBAL_BATCH = 8
_REQUIRED_EVAL_MICRO_BATCH = 1
_SUCCESS_FILES = ("result.json", "val_iterations.tsv", "DONE")
# split is audited separately: a checkpoint may have been saved with another
# split while this fixed-validation protocol requires runtime split='99,1,0'.
_TEMPLATE_ARGS = (
    "num_layers", "hidden_size", "ffn_hidden_size", "seq_length",
    "num_attention_heads", "num_query_groups", "kv_channels",
    "max_position_embeddings", "position_embedding_type",
    "add_position_embedding", "use_rotary_position_embeddings", "rotary_base",
    "rotary_percent", "rotary_interleaved", "add_bias_linear", "swiglu",
    "squared_relu", "normalization", "untie_embeddings_and_output_weights",
    "padded_vocab_size", "make_vocab_size_divisible_by", "transformer_impl",
    "attention_dropout", "hidden_dropout", "seed", "data_path",
    "tokenizer_type", "tokenizer_model", "dataloader_type",
)


class TraceEvalError(RuntimeError):
    """A fail-closed trace evaluation contract violation."""


def _canonical_name(name):
    while name.startswith("module."):
        name = name[len("module."):]
    return name


def _canonical_parameters(model):
    params = {}
    for name, param in model.named_parameters():
        name = _canonical_name(name)
        if name in params:
            raise TraceEvalError(
                f"duplicate canonical model parameter name: {name}")
        params[name] = param
    return params


def load_trace_weights(path):
    """Load only the fp32 w plane, leaving the other mmap planes untouched."""
    match = _TRACE_NAME.fullmatch(os.path.basename(path))
    if match is None:
        raise TraceEvalError(
            "trace state must be named step_NNNNNN_state.pt: " + str(path))
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(state, dict) or not isinstance(state.get("payload"), dict):
        raise TraceEvalError("trace state lacks a payload mapping")
    payload = state["payload"]
    weights = payload.get("w")
    if not isinstance(weights, dict) or not weights:
        raise TraceEvalError("trace state lacks a non-empty payload.w mapping")
    step = state.get("meta", {}).get("step")
    if step != int(match.group(1)):
        raise TraceEvalError(
            f"trace meta.step {step!r} does not match filename step "
            f"{match.group(1)}")
    for plane in list(payload):
        if plane != "w":
            del payload[plane]
    for name, tensor in weights.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TraceEvalError(f"invalid payload.w entry: {name!r}")
        if tensor.dtype != torch.float32:
            raise TraceEvalError(
                f"payload.w[{name!r}] must be fp32, got {tensor.dtype}")
    return int(step), weights


def inject_trace_weights(model, weights, assert_template_match=False):
    """Copy-cast every model parameter from a complete canonical w mapping."""
    params = _canonical_parameters(model)
    missing = sorted(set(params) - set(weights))
    extra = sorted(set(weights) - set(params))
    if missing or extra:
        raise TraceEvalError(
            f"trace/model key mismatch: missing={missing}, extra={extra}")
    for name, param in params.items():
        source = weights[name]
        if tuple(source.shape) != tuple(param.shape):
            raise TraceEvalError(
                f"shape mismatch for {name}: trace={tuple(source.shape)}, "
                f"model={tuple(param.shape)}")
        if param.dtype != torch.bfloat16:
            raise TraceEvalError(
                f"model parameter {name} must be bf16, got {param.dtype}")

    before = {
        "model_key_count": len(params),
        "model_keys_sha256": _keys_digest(params),
        "model_dtype": "bf16",
        "source_dtype": "fp32",
    }
    with torch.no_grad():
        for name in sorted(params):
            param = params[name]
            expected = weights[name].to(
                device=param.device, dtype=torch.bfloat16)
            if not bool(torch.isfinite(expected).all().item()):
                raise TraceEvalError(f"non-finite bf16 value for {name}")
            if assert_template_match and not torch.equal(param, expected):
                raise TraceEvalError(
                    f"template/trace bf16 mismatch before injection for {name}")
            param.copy_(expected)
            if not torch.equal(param, expected):
                raise TraceEvalError(f"post-copy audit failed for {name}")
            del expected
    after = _canonical_parameters(model)
    if set(after) != set(params) or any(
            p.dtype != torch.bfloat16 for p in after.values()):
        raise TraceEvalError("model key/dtype audit changed during injection")
    return {
        "before_injection": before,
        "after_injection": {
            "model_key_count": len(after),
            "model_keys_sha256": _keys_digest(after),
            "model_dtype": "bf16",
            "copied_parameters": len(params),
            "verified_parameters": len(params),
            "template_match_asserted": bool(assert_template_match),
        },
        "model_keys": sorted(params),
        "model_key_shapes": {
            name: list(params[name].shape) for name in sorted(params)
        },
    }


def _keys_digest(params):
    return hashlib.sha256(
        "\n".join(sorted(params)).encode("utf-8")).hexdigest()


def reduce_loss_reports(reports):
    """Reproduce stock evaluate's local stack/sum and DP SUM for one iter."""
    if not reports:
        raise TraceEvalError("stock loss_func produced no lm loss reports")
    values = [report.view(-1) for report in reports]
    if any(value.numel() != 2 for value in values):
        raise TraceEvalError("lm loss report must contain [loss_sum, token_count]")
    total = torch.vstack(values).sum(dim=0)
    if dist.is_initialized():
        group = mpu.get_data_parallel_group(with_context_parallel=True)
        if dist.get_world_size(group=group) > 1:
            dist.all_reduce(total, group=group)
    if total.numel() != 2 or not bool(torch.isfinite(total).all().item()):
        raise TraceEvalError("non-finite reduced lm loss report")
    loss_sum = float(total[0].item())
    loss_count = float(total[1].item())
    if loss_count <= 0 or not loss_count.is_integer():
        raise TraceEvalError(f"invalid token loss count: {loss_count}")
    return loss_sum, int(loss_count)


def aggregate_loss_rows(rows, expected_iterations=_REQUIRED_EVAL_ITERS):
    if len(rows) != expected_iterations:
        raise TraceEvalError(
            f"expected {expected_iterations} eval rows, got {len(rows)}")
    for index, row in enumerate(rows, 1):
        if row["eval_iteration"] != index:
            raise TraceEvalError(f"non-contiguous eval row {index}: {row}")
        if (not math.isfinite(row["loss_sum"]) or row["loss_count"] <= 0
                or not math.isfinite(row["lm_loss"])):
            raise TraceEvalError(f"invalid eval row {index}: {row}")
        if not math.isclose(
                row["lm_loss"], row["loss_sum"] / row["loss_count"],
                rel_tol=1e-12, abs_tol=1e-12):
            raise TraceEvalError(f"inconsistent eval row {index}: {row}")
    loss_sum = math.fsum(row["loss_sum"] for row in rows)
    loss_count = sum(row["loss_count"] for row in rows)
    return loss_sum / loss_count, loss_sum, loss_count


def _atomic_write(path, text):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".tmp.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def write_success(output_dir, result, rows):
    """Atomically publish result and TSV, with DONE as the final marker."""
    output_dir = Path(output_dir)
    lines = [
        "eval_iteration\tloss_sum\tloss_count\tlm_loss\twall_s\tsample_digest"]
    for row in rows:
        lines.append(
            f"{row['eval_iteration']}\t{row['loss_sum']:.17g}\t"
            f"{row['loss_count']}\t{row['lm_loss']:.17g}\t"
            f"{row.get('wall_s', 0.0):.9f}\t{row.get('sample_digest', '')}")
    try:
        _atomic_write(output_dir / "val_iterations.tsv", "\n".join(lines) + "\n")
        _atomic_write(
            output_dir / "result.json",
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        _atomic_write(output_dir / "DONE", "DONE\n")
    except BaseException:
        for name in _SUCCESS_FILES:
            try:
                (output_dir / name).unlink()
            except FileNotFoundError:
                pass
        raise


def _json_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return repr(value)


def _tensor_digest(tensor):
    if not torch.is_tensor(tensor):
        raise TraceEvalError("validation batch entry is not a tensor")
    value = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(json.dumps(list(value.shape)).encode("utf-8"))
    try:
        digest.update(value.numpy().tobytes(order="C"))
    except TypeError as exc:
        raise TraceEvalError(
            f"unsupported validation digest dtype: {value.dtype}") from exc
    return digest.hexdigest()


def _timing_summary(values):
    if not values:
        return {"count": 0, "total_s": 0.0, "median_s": None, "p95_s": None}
    ordered = sorted(float(value) for value in values)
    middle = len(ordered) // 2
    median = (ordered[middle] if len(ordered) % 2 else
              (ordered[middle - 1] + ordered[middle]) / 2.0)
    return {
        "count": len(ordered),
        "total_s": math.fsum(ordered),
        "median_s": median,
        "p95_s": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


class TraceEvalSession:
    """Process-local wrappers around the stock pretrain evaluation path."""

    def __init__(self, args, argv=None):
        self._session_started = time.perf_counter()
        self.args = args
        self.argv = list(sys.argv if argv is None else argv)
        self.trace_state = args.sga_eval_trace_state
        self.output_dir = args.sga_eval_output
        explicit_arm = args.sga_eval_arm
        self.arm = (self._infer_arm(self.trace_state)
                    if explicit_arm is None else explicit_arm.strip())
        self.rows = []
        self.eval_iters = _REQUIRED_EVAL_ITERS
        self.training_steps = 0
        self.checkpoint_iteration = None
        self.checkpoint_consumed_valid_samples = None
        self.checkpoint_split = None
        self.injection_audit = None
        self._checkpoint_name = None
        self._trace_step = None
        self._originals = {}
        self._reports = []
        self._batch_digests = []
        self._pending_document_digests = []
        self._require_sample_digest = False
        self._timing = {}
        self._completed = False
        self._output_owned = False
        self._output_identity = None
        self._published = False

    @staticmethod
    def _infer_arm(path):
        if not path:
            return "UNKNOWN"
        parent = Path(path).parent
        if parent.name == "trace" and parent.parent.name:
            return parent.parent.name
        return Path(path).stem

    def prepare(self):
        prepare_started = time.perf_counter()
        args = self.args
        if self.trace_state is None or self.output_dir is None:
            raise TraceEvalError(
                "--sga-eval-trace-state and --sga-eval-output must be set together")
        if not self.arm:
            raise TraceEvalError("--sga-eval-arm must be a non-empty identity")
        args.sga_eval_arm = self.arm
        if (args.sga_eval_checkpoint_iteration is not None
                and args.sga_eval_checkpoint_iteration < 0):
            raise TraceEvalError(
                "--sga-eval-checkpoint-iteration must be non-negative")
        self.trace_state = os.path.abspath(self.trace_state)
        self.output_dir = os.path.abspath(self.output_dir)
        args.sga_eval_trace_state = self.trace_state
        args.sga_eval_output = self.output_dir
        if not os.path.isfile(self.trace_state):
            raise TraceEvalError(f"trace state does not exist: {self.trace_state}")
        if not args.load:
            raise TraceEvalError("trace evaluation requires --load")
        args.load = os.path.abspath(args.load)
        if args.eval_iters not in _ALLOWED_EVAL_ITERS:
            raise TraceEvalError(
                f"trace evaluation eval_iters must be one of "
                f"{sorted(_ALLOWED_EVAL_ITERS)}, got {args.eval_iters}")
        self.eval_iters = args.eval_iters
        required = {
            "skip_train": True,
            "no_load_optim": True,
            "bf16": True,
            "fp16": False,
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "eval_global_batch_size": _REQUIRED_EVAL_GLOBAL_BATCH,
            "eval_micro_batch_size": _REQUIRED_EVAL_MICRO_BATCH,
            "ckpt_format": "torch_dist",
            "split": "99,1,0",
        }
        for name, expected in required.items():
            actual = getattr(args, name, None)
            if actual != expected:
                raise TraceEvalError(
                    f"trace evaluation requires args.{name}={expected!r}, "
                    f"got {actual!r}")
        forbidden = (
            "virtual_pipeline_model_parallel_size", "perform_rl_step", "finetune",
            "multiple_validation_sets", "full_validation", "sft",
            "exit_duration_in_mins", "ckpt_convert_format", "moe_use_upcycling",
        )
        for name in forbidden:
            if getattr(args, name, None):
                raise TraceEvalError(
                    f"trace evaluation does not support args.{name}="
                    f"{getattr(args, name)!r}")
        if args.data_parallel_size != args.world_size:
            raise TraceEvalError(
                "TP=PP=CP=1 trace evaluation requires every rank to be DP")
        if _REQUIRED_EVAL_GLOBAL_BATCH % (
                args.data_parallel_size * _REQUIRED_EVAL_MICRO_BATCH) != 0:
            raise TraceEvalError(
                "eval GBS8 must be divisible by DP size and eval MBS1")
        if not os.path.isdir(args.load):
            raise TraceEvalError(f"checkpoint directory does not exist: {args.load}")
        self._validate_output_location()
        # The launcher creates a default save directory even for action=test.
        # Disable it explicitly; skip_train and the save wrappers are backstops.
        args.save = None
        args.exit_on_missing_checkpoint = True
        self._require_sample_digest = True
        self._timing["prepare_s"] = time.perf_counter() - prepare_started

    def _validate_output_location(self):
        if os.path.lexists(self.output_dir):
            raise TraceEvalError(
                f"eval output must be a new directory (even empty directories "
                f"are refused): {self.output_dir}")
        output = os.path.realpath(self.output_dir)
        checkpoint = os.path.realpath(self.args.load)
        if os.path.commonpath([checkpoint, output]) == checkpoint:
            raise TraceEvalError(
                f"eval output must be outside the checkpoint directory: {output}")

    @staticmethod
    def _rank():
        return dist.get_rank() if dist.is_initialized() else int(
            os.environ.get("RANK", "0"))

    def _collective_call(self, phase, callback):
        """Finish rank-local work on every rank before the next collective."""
        error = None
        result = None
        try:
            result = callback()
        except BaseException as exc:
            error = f"rank {self._rank()}: {type(exc).__name__}: {exc}"
        errors = [error]
        if dist.is_initialized():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error)
        failures = [item for item in errors if item is not None]
        if failures:
            raise TraceEvalError(f"{phase} failed: " + "; ".join(failures))
        return result

    def _claim_output(self):
        """Rank zero owns a newly created root; existing roots are never reused."""
        def claim():
            if self._rank() != 0:
                return
            self._validate_output_location()
            # Parents may be shared; only the new leaf belongs to this run.
            Path(self.output_dir).parent.mkdir(parents=True, exist_ok=True)
            os.mkdir(self.output_dir)
            self._output_owned = True
            stat = os.stat(self.output_dir, follow_symlinks=False)
            self._output_identity = (stat.st_dev, stat.st_ino)

        self._collective_call("eval output claim", claim)

    def _owns_output(self):
        if not self._output_owned or self._rank() != 0:
            return False
        try:
            stat = os.stat(self.output_dir, follow_symlinks=False)
        except OSError:
            return False
        return (stat.st_dev, stat.st_ino) == self._output_identity

    def _publish_success(self, result):
        def publish():
            if self._rank() != 0:
                return
            if not self._owns_output():
                raise TraceEvalError("eval output ownership was lost")
            write_success(self.output_dir, result, self.rows)

        self._collective_call("eval output publication", publish)
        self._published = True

    def install(self):
        install_started = time.perf_counter()
        self._originals = {
            "setup": stock_training.setup_model_and_optimizer,
            "print_results": stock_training.evaluate_and_print_results,
            "evaluate": stock_training.evaluate,
            "train": stock_training.train,
            "save_time": stock_training.save_checkpoint_and_time,
            "save": stock_training.save_checkpoint,
            "loss_func": pretrain_gpt.loss_func,
            "get_batch": pretrain_gpt.get_batch,
            "tp_batch": pretrain_gpt.get_batch_on_this_tp_rank,
            "dataset_getitem": GPTDataset.__getitem__,
            "dataset_query": GPTDataset._query_document_sample_shuffle_indices,
            "load_checkpoint": stock_training.load_checkpoint,
            "data_iterators": stock_training.build_train_valid_test_data_iterators,
        }
        stock_training.setup_model_and_optimizer = self._setup_model_and_optimizer
        stock_training.evaluate_and_print_results = self._evaluate_and_print_results
        stock_training.train = self._forbidden_train
        stock_training.save_checkpoint_and_time = self._forbidden_save
        stock_training.save_checkpoint = self._forbidden_save
        stock_training.load_checkpoint = self._timed_load_checkpoint
        stock_training.build_train_valid_test_data_iterators = (
            self._timed_data_iterators)
        pretrain_gpt.loss_func = self._capturing_loss_func
        pretrain_gpt.get_batch = self._capturing_get_batch
        pretrain_gpt.get_batch_on_this_tp_rank = self._capturing_tp_batch

        original_query = self._originals["dataset_query"]
        original_getitem = self._originals["dataset_getitem"]

        def capturing_query(dataset, idx):
            text, document_ids = original_query(dataset, idx)
            if dataset.index_split == Split.valid and idx is not None:
                record = {
                    "requested_index": int(idx),
                    "shuffled_index": int(dataset.shuffle_index[idx]),
                    "document_ids": [int(value) for value in document_ids],
                }
                dataset._sga_validation_sample_record = json.dumps(
                    record, sort_keys=True, separators=(",", ":"))
            return text, document_ids

        def capturing_getitem(dataset, idx):
            sample = original_getitem(dataset, idx)
            record = getattr(dataset, "_sga_validation_sample_record", None)
            if idx is not None and record is not None:
                sample["_sga_validation_sample_record"] = record
            return sample

        GPTDataset._query_document_sample_shuffle_indices = capturing_query
        GPTDataset.__getitem__ = capturing_getitem
        self._timing["install_s"] = time.perf_counter() - install_started

    def restore(self):
        if not self._originals:
            return
        stock_training.setup_model_and_optimizer = self._originals["setup"]
        stock_training.evaluate_and_print_results = self._originals["print_results"]
        stock_training.evaluate = self._originals["evaluate"]
        stock_training.train = self._originals["train"]
        stock_training.save_checkpoint_and_time = self._originals["save_time"]
        stock_training.save_checkpoint = self._originals["save"]
        stock_training.load_checkpoint = self._originals["load_checkpoint"]
        stock_training.build_train_valid_test_data_iterators = (
            self._originals["data_iterators"])
        pretrain_gpt.loss_func = self._originals["loss_func"]
        pretrain_gpt.get_batch = self._originals["get_batch"]
        pretrain_gpt.get_batch_on_this_tp_rank = self._originals["tp_batch"]
        GPTDataset.__getitem__ = self._originals["dataset_getitem"]
        GPTDataset._query_document_sample_shuffle_indices = self._originals[
            "dataset_query"]
        self._originals = {}

    def _timed_load_checkpoint(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self._originals["load_checkpoint"](*args, **kwargs)
        finally:
            self._timing["checkpoint_load_s"] = (
                self._timing.get("checkpoint_load_s", 0.0)
                + time.perf_counter() - started)

    def _timed_data_iterators(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self._originals["data_iterators"](*args, **kwargs)
        finally:
            self._timing["data_iterator_setup_s"] = (
                self._timing.get("data_iterator_setup_s", 0.0)
                + time.perf_counter() - started)

    def _capturing_tp_batch(self, batch, *args, **kwargs):
        if isinstance(batch, dict):
            records = batch.pop("_sga_validation_sample_record", None)
            if records is not None:
                if not isinstance(records, (list, tuple)) or not all(
                        isinstance(record, str) for record in records):
                    raise TraceEvalError("invalid validation document digest payload")
                self._pending_document_digests.append(hashlib.sha256(
                    json.dumps(records, separators=(",", ":")).encode(
                        "utf-8")).hexdigest())
        return self._originals["tp_batch"](batch, *args, **kwargs)

    def _capturing_get_batch(self, *args, **kwargs):
        batch = self._originals["get_batch"](*args, **kwargs)
        if not isinstance(batch, (list, tuple)) or len(batch) != 10:
            raise TraceEvalError("unexpected stock validation batch structure")
        document_digest = None
        if self._pending_document_digests:
            document_digest = self._pending_document_digests.pop(0)
        if self._require_sample_digest and document_digest is None:
            raise TraceEvalError("validation batch lacks document/sample indices")
        labels, tokens = batch[4], batch[9]
        self._batch_digests.append({
            "labels_sha256": _tensor_digest(labels),
            "tokens_sha256": _tensor_digest(tokens),
            "token_shape": list(tokens.shape),
            "document_sha256": document_digest,
        })
        return batch

    def _validation_digest(self, wall_s):
        local = {
            "rank": int(os.environ.get("RANK", "0")),
            "wall_s": wall_s,
            "batches": list(self._batch_digests),
        }
        if dist.is_initialized():
            group = mpu.get_data_parallel_group(with_context_parallel=True)
            gathered = [None] * dist.get_world_size(group=group)
            dist.all_gather_object(gathered, local, group=group)
        else:
            gathered = [local]
        sample_payload = [
            {"rank": item["rank"], "batches": item["batches"]}
            for item in gathered
        ]
        digest = hashlib.sha256(
            json.dumps(sample_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8")).hexdigest()
        return digest, max(item["wall_s"] for item in gathered)

    def _forbidden_train(self, *args, **kwargs):
        self.training_steps += 1
        raise TraceEvalError("training step attempted during trace evaluation")

    def _forbidden_save(self, *args, **kwargs):
        raise TraceEvalError("checkpoint save attempted during trace evaluation")

    def _setup_model_and_optimizer(self, *setup_args, **kwargs):
        started = time.perf_counter()
        model, optimizer, scheduler = self._originals["setup"](
            *setup_args, **kwargs)
        self._timing["model_optimizer_setup_s"] = time.perf_counter() - started
        def validate_inputs():
            args = self.args
            if optimizer is not None or scheduler is not None:
                raise TraceEvalError(
                    "skip_train setup returned an optimizer or parameter scheduler")
            if len(model) != 1:
                raise TraceEvalError(
                    f"trace evaluation requires one model chunk, got {len(model)}")
            started = time.perf_counter()
            self._audit_checkpoint()
            self._timing["checkpoint_metadata_audit_s"] = time.perf_counter() - started
            started = time.perf_counter()
            trace_step, weights = load_trace_weights(self.trace_state)
            self._timing["trace_weight_load_s"] = time.perf_counter() - started
            self._trace_step = trace_step
            self._verify_checkpoint_iteration(trace_step)
            if args.consumed_valid_samples != self.checkpoint_consumed_valid_samples:
                raise TraceEvalError(
                    "stock load did not restore consumed_valid_samples: "
                    f"{args.consumed_valid_samples} != "
                    f"{self.checkpoint_consumed_valid_samples}")
            started = time.perf_counter()
            self.injection_audit = inject_trace_weights(
                model[0], weights,
                assert_template_match=args.sga_eval_assert_template_match)
            self._timing["weight_injection_s"] = time.perf_counter() - started
            weights.clear()

        self._collective_call("eval input validation", validate_inputs)
        self._claim_output()
        return model, optimizer, scheduler

    def _verify_checkpoint_iteration(self, trace_step):
        """Bind the loaded checkpoint iteration to the trace step or the override."""
        expected = self.args.sga_eval_checkpoint_iteration
        if expected is None:
            expected = trace_step - 1
        if self.checkpoint_iteration != expected:
            relation = ("explicit --sga-eval-checkpoint-iteration"
                        if self.args.sga_eval_checkpoint_iteration is not None
                        else "trace step - 1")
            raise TraceEvalError(
                f"checkpoint state iteration {self.checkpoint_iteration} does not "
                f"match {relation} {expected} (trace step {trace_step})")
        if self.args.iteration != self.checkpoint_iteration:
            raise TraceEvalError(
                f"stock load returned iteration {self.args.iteration}, expected "
                f"checkpoint state iteration {self.checkpoint_iteration}")

    def _audit_checkpoint(self):
        args = self.args
        state, checkpoint_name, release, _ = checkpointing._load_base_checkpoint(
            args.load, args, rank0=True, checkpointing_context=None)
        if not isinstance(state, dict) or release or "args" not in state:
            raise TraceEvalError("template checkpoint metadata is missing or released")
        saved = state["args"]
        self.checkpoint_iteration = state.get("iteration")
        if not isinstance(self.checkpoint_iteration, int):
            raise TraceEvalError("template checkpoint has no integer iteration")
        self._checkpoint_name = os.path.abspath(checkpoint_name)
        self.checkpoint_consumed_valid_samples = getattr(
            saved, "consumed_valid_samples", 0)
        if (not isinstance(self.checkpoint_consumed_valid_samples, int)
                or self.checkpoint_consumed_valid_samples < 0):
            raise TraceEvalError("invalid checkpoint consumed_valid_samples")
        self.checkpoint_split = getattr(saved, "split", None)
        if not isinstance(self.checkpoint_split, str) or not self.checkpoint_split:
            raise TraceEvalError("checkpoint split must be a non-empty string")
        for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size",
                     "context_parallel_size"):
            if getattr(saved, name, None) != 1:
                raise TraceEvalError(f"checkpoint {name} must be 1")
        if not getattr(saved, "bf16", False) or getattr(saved, "fp16", False):
            raise TraceEvalError("checkpoint template must be bf16, not fp16")
        mismatches = []
        for name in _TEMPLATE_ARGS:
            expected = getattr(saved, name, None)
            actual = getattr(args, name, None)
            if actual != expected:
                mismatches.append(
                    f"{name}: checkpoint={expected!r}, runtime={actual!r}")
        if mismatches:
            raise TraceEvalError(
                "checkpoint/runtime template mismatch: " + "; ".join(mismatches))
        self._saved_config = {
            name: _json_value(getattr(saved, name, None))
            for name in _TEMPLATE_ARGS
        }
        self._saved_config.update({
            "iteration": self.checkpoint_iteration,
            "consumed_valid_samples": self.checkpoint_consumed_valid_samples,
            "split": self.checkpoint_split,
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "bf16": True,
            "fp16": False,
        })

    def _capturing_loss_func(self, *args, **kwargs):
        loss, num_tokens, report = self._originals["loss_func"](*args, **kwargs)
        if "lm loss" not in report:
            raise TraceEvalError("stock loss_func report lacks 'lm loss'")
        self._reports.append(report["lm loss"].detach())
        return loss, num_tokens, report

    def _evaluate_and_print_results(
            self, prefix, forward_step_func, data_iterator, model, iteration,
            process_non_loss_data_func, config, verbose=False,
            write_to_tensorboard=True, non_loss_data_func=None):
        if self._completed:
            raise TraceEvalError("unexpected second stock evaluation phase")
        if "on validation set" not in prefix:
            raise TraceEvalError(f"unexpected evaluation phase: {prefix}")
        if process_non_loss_data_func is not None or non_loss_data_func is not None:
            raise TraceEvalError("non-loss evaluation callbacks are unsupported")
        if iteration != self.checkpoint_iteration:
            raise TraceEvalError(
                f"stock validation iteration {iteration} != checkpoint "
                f"iteration {self.checkpoint_iteration}")
        before = self.args.consumed_valid_samples
        evaluation_started = time.perf_counter()
        for eval_iteration in range(1, self.eval_iters + 1):
            iteration_started = time.perf_counter()
            self._reports = []
            self._batch_digests = []
            self._pending_document_digests = []
            total_loss, _, timelimit = self._originals["evaluate"](
                forward_step_func, data_iterator, model, None, config,
                verbose=verbose, non_loss_data_func=None, eval_iters=1)
            if timelimit or total_loss is None:
                raise TraceEvalError("stock evaluate stopped before completion")
            if self._require_sample_digest and not self._batch_digests:
                raise TraceEvalError("stock validation produced no sample digest")
            if self._require_sample_digest:
                expected_batches = _REQUIRED_EVAL_GLOBAL_BATCH // (
                    self.args.data_parallel_size * _REQUIRED_EVAL_MICRO_BATCH)
                if len(self._batch_digests) != expected_batches:
                    raise TraceEvalError(
                        f"validation digest count {len(self._batch_digests)} != "
                        f"expected {expected_batches}")
                if self._pending_document_digests:
                    raise TraceEvalError("unpaired validation document digest")
            loss_sum, loss_count = reduce_loss_reports(self._reports)
            lm_loss = loss_sum / loss_count
            local_wall_s = time.perf_counter() - iteration_started
            if self._batch_digests:
                sample_digest, wall_s = self._validation_digest(local_wall_s)
            else:
                sample_digest, wall_s = None, local_wall_s
            stock_loss = float(total_loss["lm loss"].item())
            if not math.isclose(lm_loss, stock_loss, rel_tol=1e-6, abs_tol=1e-7):
                raise TraceEvalError(
                    f"captured/stock loss mismatch at iter {eval_iteration}: "
                    f"{lm_loss} != {stock_loss}")
            expected_consumed = before + eval_iteration * _REQUIRED_EVAL_GLOBAL_BATCH
            if self.args.consumed_valid_samples != expected_consumed:
                raise TraceEvalError(
                    f"consumed_valid_samples mismatch at iter {eval_iteration}: "
                    f"{self.args.consumed_valid_samples} != {expected_consumed}")
            self.rows.append({
                "eval_iteration": eval_iteration,
                "loss_sum": loss_sum,
                "loss_count": loss_count,
                "lm_loss": lm_loss,
                "wall_s": wall_s,
                "sample_digest": sample_digest,
            })
            self._reports = []
            self._batch_digests = []
        self._timing["evaluation_loop_s"] = time.perf_counter() - evaluation_started
        self._completed = True
        final_loss, _, _ = aggregate_loss_rows(self.rows, self.eval_iters)
        print_rank_last(
            f" validation loss at {prefix} | lm loss value: {final_loss:.6E} | ")

    def _config(self):
        names = (
            "load", "save", "skip_train", "no_load_optim", "bf16", "fp16",
            "tensor_model_parallel_size", "pipeline_model_parallel_size",
            "virtual_pipeline_model_parallel_size", "context_parallel_size",
            "data_parallel_size", "world_size", "eval_iters",
            "eval_global_batch_size", "eval_micro_batch_size", "micro_batch_size",
            "global_batch_size", "seq_length", "seed", "split", "data_path",
            "dataloader_type", "tokenizer_type", "tokenizer_model",
            "ckpt_format", "use_distributed_optimizer", "sga_enabled",
            "sga_eval_trace_state", "sga_eval_output",
            "sga_eval_assert_template_match", "sga_eval_arm",
            "sga_eval_checkpoint_iteration",
        )
        return {
            "argv": self.argv,
            "args": {name: _json_value(getattr(self.args, name, None))
                     for name in names},
            "checkpoint_args": self._saved_config,
            "loss_count_unit": "tokens",
            "sample_digest_contract": (
                "per-rank GPTDataset requested/shuffled/document indices plus "
                "exact token/label dtype/shape/bytes"),
            "stock_evaluate_calls": len(self.rows),
            "validation_loader_start": self.checkpoint_consumed_valid_samples,
        }

    def _peak_memory(self):
        def local_memory():
            if torch.cuda.is_available():
                allocated = int(torch.cuda.max_memory_allocated())
                reserved = int(torch.cuda.max_memory_reserved())
            else:
                allocated = reserved = 0
            return {"allocated": allocated, "reserved": reserved}

        local = self._collective_call("peak memory sampling", local_memory)
        if dist.is_initialized():
            group = mpu.get_data_parallel_group(with_context_parallel=True)
            gathered = [None] * dist.get_world_size(group=group)
            dist.all_gather_object(gathered, local, group=group)
        else:
            gathered = [local]
        return {
            "allocated_bytes": max(item["allocated"] for item in gathered),
            "reserved_bytes": max(item["reserved"] for item in gathered),
        }

    def _success_result(self):
        if not self._completed or self.training_steps != 0:
            raise TraceEvalError(
                f"no-training assertion failed: steps={self.training_steps}, "
                f"completed={self._completed}")
        final_loss, loss_sum, loss_count = aggregate_loss_rows(
            self.rows, self.eval_iters)
        if self._require_sample_digest:
            bad_digests = [row["eval_iteration"] for row in self.rows
                           if not re.fullmatch(r"[0-9a-f]{64}",
                                               row.get("sample_digest") or "")]
            if bad_digests:
                raise TraceEvalError(
                    f"missing validation sample digests: {bad_digests}")
        expected_consumed = (
            self.checkpoint_consumed_valid_samples + self.eval_iters
            * _REQUIRED_EVAL_GLOBAL_BATCH)
        if self.args.consumed_valid_samples != expected_consumed:
            raise TraceEvalError("final consumed_valid_samples assertion failed")
        iteration_timing = _timing_summary(row["wall_s"] for row in self.rows)
        timing = dict(self._timing)
        timing["validation_iteration"] = iteration_timing
        timing["session_to_success_s"] = time.perf_counter() - self._session_started
        timing["token_throughput_per_s"] = (
            loss_count / iteration_timing["total_s"]
            if iteration_timing["total_s"] > 0 else None)
        sample_chain = hashlib.sha256(
            "\n".join(row["sample_digest"] for row in self.rows
                      if row.get("sample_digest")).encode("utf-8")).hexdigest()
        result = {
            "schema": _SCHEMA,
            "arm": self.arm,
            "candidate": self.arm,
            "lm_loss": final_loss,
            "eval_iterations": self.eval_iters,
            "eval_sequences": self.eval_iters * _REQUIRED_EVAL_GLOBAL_BATCH,
            "iteration": self.checkpoint_iteration,
            "consumed_valid_samples": self.args.consumed_valid_samples,
            "checkpoint_consumed_valid_samples": self.checkpoint_consumed_valid_samples,
            "consumed_valid_samples_before_eval": self.checkpoint_consumed_valid_samples,
            "consumed_valid_samples_after_eval": self.args.consumed_valid_samples,
            "training_steps": self.training_steps,
            "trace_state": self.trace_state,
            "trace_step": self._trace_step,
            "checkpoint_load": self.args.load,
            "checkpoint_path": self._checkpoint_name,
            "model_key_count": self.injection_audit["before_injection"]["model_key_count"],
            "model_keys": self.injection_audit["model_keys"],
            "model_key_shapes": self.injection_audit["model_key_shapes"],
            "model_dtype": "bf16",
            "source_dtype": "fp32",
            "loss_sum": loss_sum,
            "loss_count": loss_count,
            "loss_count_unit": "tokens",
            "validation_samples_sha256": sample_chain,
            "timing": timing,
            "argv": self.argv,
            "config": self._config(),
            "audit": dict(
                self.injection_audit,
                no_training_step=True,
                optimizer_loaded=False,
                optimizer_constructed=False,
                checkpoint_save_disabled=True,
                stock_evaluate_calls=len(self.rows),
            ),
        }
        return result

    def succeed(self):
        result = self._collective_call("eval result validation", self._success_result)
        result["peak_cuda_memory"] = self._peak_memory()
        self._publish_success(result)

    def fail(self, exc):
        # Failure reporting is deliberately noncollective: another rank may
        # already have exited. Only the creator may mutate the output root.
        print(f"trace evaluation failed on rank {self._rank()}: {exc}",
              file=sys.stderr, flush=True)
        if self._published or not self._owns_output():
            return
        try:
            for name in _SUCCESS_FILES:
                try:
                    (Path(self.output_dir) / name).unlink()
                except FileNotFoundError:
                    pass
            rank = self._rank()
            document = {
                "schema": _SCHEMA + "-error",
                "arm": self.arm,
                "trace_state": self.trace_state,
                "checkpoint_load": getattr(self.args, "load", None),
                "rank": rank,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "argv": self.argv,
            }
            name = "error.json" if rank == 0 else f"error_rank{rank}.json"
            _atomic_write(
                Path(self.output_dir) / name,
                json.dumps(document, indent=2, sort_keys=True) + "\n")
            _atomic_write(
                Path(self.output_dir) / "FAILED",
                f"rank={rank} {type(exc).__name__}: {exc}\n")
        except Exception as write_error:
            print(f"trace eval failure reporting failed: {write_error}",
                  file=sys.stderr, flush=True)
