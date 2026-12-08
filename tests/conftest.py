import ast
import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("ch*.ipynb"))
# A small model for smoke tests. Override with PTL_TEST_MODEL (e.g. a model already in your cache).
TEST_MODEL = os.environ.get("PTL_TEST_MODEL", "trl-internal-testing/tiny-Qwen3ForCausalLM")


def code_cells(path):
    nb = json.loads(Path(path).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def strip_magics(source):
    """Replace IPython-only lines (!shell, %magic) with `pass` so the cell parses as Python."""
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            line = line[: len(line) - len(stripped)] + "pass"
        lines.append(line)
    return "\n".join(lines)


def notebook_ast(path):
    return [ast.parse(strip_magics(src)) for src in code_cells(path)]


def pinned_packages(path):
    """{package: version} for every `name==version` in the notebook's pip install lines."""
    pins = {}
    for src in code_cells(path):
        for line in src.splitlines():
            if "pip install" in line:
                for name, version in re.findall(r"([A-Za-z0-9_.\-\[\]]+)==([^\s\"']+)", line):
                    pins[re.sub(r"\[.*\]", "", name).lower().replace("_", "-")] = version
    return pins


@pytest.fixture(scope="session")
def test_model():
    return TEST_MODEL
