#!/usr/bin/env python3
"""CPU subprocess tests for canonical replay imports and entry points.

Set SGA_TEST_REPLAY_EVALUATE=1 to check the optional Megatron adapter too;
MEGATRON_SGA_DIR and the existing PYTHONPATH locate its dependencies.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    ("sga.replay.fused", "run_fused_branch", "_window_and_horizons"),
    ("sga.replay.kernels", "arm", "_f32"),
    ("sga.replay.launch", "main", "_run_child"),
    ("sga.replay.export", "layout_fingerprint", "_file_sha256"),
    ("sga.replay.trace", "TraceCollector", "_canonical_name"),
    ("sga.replay.convert", "convert", "main"),
]


def _python(tmp_path, argv, *, evaluate=False):
    env = dict(os.environ)
    paths = [str(ROOT)]
    if evaluate:
        paths.append(env.get("MEGATRON_SGA_DIR")
                     or str(ROOT.parent / "Megatron-LM"))
        paths.extend(path for path in env.get("PYTHONPATH", "").split(os.pathsep)
                     if path)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [sys.executable, *argv], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=90)
    if evaluate and result.returncode == 77:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 0, (
        f"Python subprocess exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    return result


def _code(tmp_path, source, *args, evaluate=False):
    return _python(
        tmp_path, ["-c", textwrap.dedent(source), *map(str, args)],
        evaluate=evaluate)


_IDENTITY_CODE = """
    import importlib
    import importlib.util
    import pickle
    import sys
    from pathlib import Path

    canonical, public, private, root = sys.argv[1:]
    if canonical == "sga.replay.evaluate":
        missing = [name for name in ("pretrain_gpt", "megatron", "omegaconf")
                   if importlib.util.find_spec(name) is None]
        if missing:
            print("Optional evaluation dependencies unavailable: "
                  + ", ".join(missing))
            raise SystemExit(77)

    assert canonical not in sys.modules
    module = importlib.import_module(canonical)
    assert importlib.import_module(canonical) is module
    assert sys.modules[canonical] is module
    assert module.__name__ == canonical
    assert module.__spec__.name == canonical
    assert Path(module.__file__).resolve() == (
        Path(root) / "sga" / "replay" / (canonical.rsplit(".", 1)[1] + ".py"))
    assert getattr(importlib.import_module("sga.replay"),
                   canonical.rsplit(".", 1)[1]) is module

    workers = {
        "sga.replay.fused": ("_worker",),
        "sga.replay.launch": ("_preflight_child", "_run_child"),
    }.get(canonical, ())
    for name in dict.fromkeys((public, private, *workers)):
        value = getattr(module, name)
        assert value.__module__ == canonical
        assert pickle.loads(pickle.dumps(value)) is value
        if hasattr(value, "__globals__"):
            assert value.__globals__ is vars(module)
        elif isinstance(value, type):
            assert value.__init__.__globals__ is vars(module)
"""


@pytest.mark.parametrize(
    "canonical,public,private", MODULES,
    ids=[module[0].rsplit(".", 1)[1] for module in MODULES])
def test_canonical_module_identity_and_pickle(tmp_path, canonical, public, private):
    _code(tmp_path, _IDENTITY_CODE, canonical, public, private, ROOT)


@pytest.mark.skipif(
    os.environ.get("SGA_TEST_REPLAY_EVALUATE") != "1",
    reason="set SGA_TEST_REPLAY_EVALUATE=1 with the Megatron evaluation dependencies")
def test_evaluate_module_identity_and_pickle(tmp_path):
    _code(tmp_path, _IDENTITY_CODE, "sga.replay.evaluate",
          "TraceEvalSession", "_canonical_name", ROOT, evaluate=True)


def test_removed_flat_files_and_modules_are_unavailable(tmp_path):
    _code(tmp_path, """
        import importlib
        import importlib.util
        import sys
        from pathlib import Path

        root = Path(sys.argv[1]) / "sga"
        removed = ("replay_fused", "replay_kernels", "replay_launch",
                   "replay_export", "trace", "trace_convert", "trace_eval")
        for stem in ("replay", *removed):
            assert not (root / (stem + ".py")).exists(), stem

        for stem in removed:
            name = "sga." + stem
            assert name not in sys.modules
            assert importlib.util.find_spec(name) is None, name
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as exc:
                assert exc.name == name, (name, exc.name)
            else:
                raise AssertionError("removed module imported: " + name)

        from sga.replay import convert, export, fused, kernels, launch, trace

        for stem in removed:
            assert "sga." + stem not in sys.modules
            assert importlib.util.find_spec("sga." + stem) is None
    """, ROOT)


def test_canonical_patches_and_launcher_module_commands(tmp_path):
    _code(tmp_path, """
        import shlex
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import sga.replay as R
        from sga.replay import export, fused, launch

        assert R.main.__module__ == "sga.replay"
        assert R._load.__globals__ is vars(R)
        assert Path(R.__file__).resolve() == (
            Path(sys.argv[1]) / "sga" / "replay" / "__init__.py")
        g_files = {41: "g41", 42: "g42", 43: "g43"}
        with patch.object(R, "window_steps_for", return_value=[41, 42, 43]) as window:
            assert fused._window_and_horizons(g_files, 41, 5, [0, 2, 99]) == (
                [41, 42, 43], 3, [1, 2, 3])
            window.assert_called_once_with(g_files, 41, 5)

        sha256 = Mock(return_value=SimpleNamespace(
            hexdigest=lambda: "patched-layout"))
        with patch.object(export, "hashlib", SimpleNamespace(sha256=sha256)):
            assert export.layout_fingerprint(
                ["weight"], {"weight": {"shape": [2, 3]}}) == "patched-layout"
        sha256.assert_called_once_with(b'[["weight",[2,3]]]')

        root = Path(sys.argv[1])
        assert Path(launch._sga_root()).resolve() == root
        kwargs = dict(
            sga_root=str(root), master="coordinator", port=1, pf_port=2,
            local_shards=2, world=4, device="cpu", cfg_b64="configuration",
            frag_path=str(Path.cwd() / "fragment.pt"), pf_timeout=30.0,
            ssh_key=None)
        local = launch._render_node_cmd(
            "worker", 1, "run", executor="local", **kwargs)
        assert local["argv"][:4] == [
            sys.executable, "-m", "sga.replay.launch", "--node-worker"]
        assert local["env"]["PYTHONPATH"].split(":")[0] == str(root)
        with patch.object(launch, "_ssh_base_argv",
                          return_value=["ssh", "worker"]) as ssh:
            remote = launch._render_node_cmd(
                "worker", 1, "run", executor="ssh", **kwargs)
        ssh.assert_called_once_with("worker", None)
        assert remote["argv"][:2] == ["ssh", "worker"]
        tokens = shlex.split(remote["argv"][-1])
        module_index = tokens.index("-m")
        assert tokens[module_index + 1] == "sga.replay.launch"
        assert "replay_launch.py" not in remote["argv"][-1]
    """, ROOT)


def test_replay_load_patch_changes_fused_prefetch_values(tmp_path):
    _code(tmp_path, """
        from pathlib import Path
        from unittest.mock import patch

        import torch
        import sga.replay as R
        from sga.replay import fused

        path = Path.cwd() / "step_000017_g.pt"
        values = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        torch.save({"meta": {"step": 17}, "payload": {"weight": values}}, path)
        meta = {"adam_beta1": 0.9, "adam_beta2": 0.95,
                "adam_eps": 1e-8, "weight_decay": 0.1}
        sp = fused.ShardParams(
            ["weight"], {"weight": {"shape": [2, 3], "numel": 6}}, meta, 1, 5)

        def read():
            prefetch = fused.GPrefetcher(
                {17: str(path)}, [17], sp, upcast_bf16=False,
                depth=1, pin=False, read_mode="mmap")
            rows = list(prefetch)
            assert len(rows) == 1 and rows[0][:2] == (17, {"step": 17})
            return rows[0][2]["weight"]

        original = R._load
        seen = []

        def transformed_load(filename, mmap=True):
            loaded = original(filename, mmap=mmap)
            loaded["payload"]["weight"] = loaded["payload"]["weight"] + 10.0
            seen.append(filename)
            return loaded

        before = read()
        with patch.object(R, "_load", side_effect=transformed_load):
            after = read()
        assert seen == [str(path)]
        assert torch.equal(before, torch.arange(1, 5, dtype=torch.float32))
        assert torch.equal(after, before + 10.0)
        assert torch.equal(original(path)["payload"]["weight"], values)
    """)


def test_plain_import_keeps_optional_runtime_dependencies_lazy(tmp_path):
    _code(tmp_path, """
        import sys
        from pathlib import Path
        from unittest.mock import patch

        import torch

        assert not torch.cuda.is_initialized()
        before = set(sys.modules)
        optional = ("sga.replay.evaluate", "pretrain_gpt", "megatron",
                    "triton", "sga.replay.kernels")

        class NoOptionalImports:
            def find_spec(self, fullname, path=None, target=None):
                if any(fullname == name or fullname.startswith(name + ".")
                       for name in optional):
                    raise AssertionError("eager optional import: " + fullname)
                return None

        sys.meta_path.insert(0, NoOptionalImports())
        with patch.object(torch.cuda, "_lazy_init",
                          side_effect=AssertionError("CUDA initialized on import")):
            import sga.replay as R
        assert R.__spec__.submodule_search_locations is not None
        assert Path(R.__file__).name == "__init__.py"
        assert callable(R.main) and callable(R._load)
        assert not torch.cuda.is_initialized()
        added = set(sys.modules) - before
        assert not [module for module in added
                    if any(module == name or module.startswith(name + ".")
                           for name in optional)]
    """)


@pytest.mark.parametrize("entrypoint,flags", [
    ("sga.replay", ("--trace-dir", "--dense-cache", "--export-endpoints")),
    ("sga.replay.convert", ("--src", "--dst", "--from-step")),
    ("sga.replay.launch", ("--node-worker", "--local-shards", "--cfg-b64")),
], ids=["replay", "convert", "launch"])
def test_canonical_cli_help_from_foreign_directory(tmp_path, entrypoint, flags):
    result = _python(tmp_path, ["-m", entrypoint, "--help"])
    assert "usage:" in result.stdout.lower()
    for flag in flags:
        assert flag in result.stdout
    assert "found in sys.modules" not in result.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
