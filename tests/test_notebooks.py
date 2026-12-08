"""Checks that run on every notebook without executing it.

They catch what a dependency update usually breaks: a renamed import, a renamed or removed
keyword argument in a config class, or a pinned version that no longer matches uv.lock.
"""

import ast
import importlib
import inspect
import json
import os
import tomllib

import pytest

from conftest import NOTEBOOKS, ROOT, code_cells, notebook_ast, pinned_packages

# Classes whose keyword arguments the notebooks pass directly. A renamed argument in a new
# release makes the matching test fail.
CHECKED_CALLS = {
    "SFTConfig": "trl.SFTConfig",
    "DPOConfig": "trl.DPOConfig",
    "GRPOConfig": "trl.GRPOConfig",
    "RewardConfig": "trl.RewardConfig",
    "TrainingArguments": "transformers.TrainingArguments",
    "LoraConfig": "peft.LoraConfig",
    "BitsAndBytesConfig": "transformers.BitsAndBytesConfig",
    "SFTTrainer": "trl.SFTTrainer",
    "DPOTrainer": "trl.DPOTrainer",
    "GRPOTrainer": "trl.GRPOTrainer",
}

ids = [p.stem for p in NOTEBOOKS]


def test_there_are_notebooks():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_notebook_is_valid(path):
    import nbformat

    nbformat.validate(nbformat.read(path, as_version=4))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_first_cell_is_colab_setup(path):
    first = code_cells(path)[0]
    assert "google.colab" in first and "git clone" in first


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_code_cells_parse(path):
    notebook_ast(path)  # raises SyntaxError with the cell's line number


def _locked_versions():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    versions = {}
    for pkg in lock["package"]:
        versions.setdefault(pkg["name"], set()).add(pkg.get("version"))
    return versions


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
@pytest.mark.skipif(bool(os.environ.get("PTL_SKIP_PIN_CHECK")), reason="testing newest releases")
def test_colab_pins_match_lock(path):
    locked = _locked_versions()
    for name, version in pinned_packages(path).items():
        assert name in locked, f"{name} is pinned in {path.name} but not in uv.lock"
        assert version in locked[name], (
            f"{path.name} pins {name}=={version}, uv.lock has {sorted(locked[name])}"
        )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_imports_resolve(path):
    """Every `from x import y` names something that exists in the installed package."""
    for tree in notebook_ast(path):
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                try:
                    module = importlib.import_module(node.module)
                except ImportError as e:
                    if top in {"unsloth", "unsloth_zoo", "vllm", "google", "bitsandbytes"}:
                        continue  # CUDA-only or Colab-only; not installed on every machine
                    raise AssertionError(f"{path.name}: {e}") from e
                for alias in node.names:
                    if alias.name != "*":
                        assert hasattr(module, alias.name) or importlib.util.find_spec(
                            f"{node.module}.{alias.name}"
                        ), f"{path.name}: {node.module} has no {alias.name}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_config_keyword_arguments_exist(path):
    """Keyword arguments passed to TRL/PEFT/transformers configs are still accepted."""
    for tree in notebook_ast(path):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name not in CHECKED_CALLS:
                continue
            module_name, cls_name = CHECKED_CALLS[name].rsplit(".", 1)
            cls = getattr(importlib.import_module(module_name), cls_name)
            params = inspect.signature(cls).parameters
            if any(p.kind is p.VAR_KEYWORD for p in params.values()):
                continue
            for kw in node.keywords:
                if kw.arg is not None:
                    assert kw.arg in params, (
                        f"{path.name} line {node.lineno}: {name}() no longer accepts {kw.arg!r}"
                    )
