"""Find and load the datasets in the repository's data/ folder."""

import json
import os
from pathlib import Path


def _find_data_dir() -> Path | None:
    if env := os.environ.get("PTL_DATA_DIR"):
        return Path(env)
    # Source checkout: src/ptl/data.py -> repo/data
    repo = Path(__file__).resolve().parents[2]
    cwd = Path.cwd()
    for folder in (repo, cwd, *cwd.parents):
        if (folder / "data" / "README.md").is_file():
            return folder / "data"
    return None


DATA_DIR = _find_data_dir()


def data_path(*parts: str) -> Path:
    """Path to a file in data/, for example data_path("aci-bench", "sft_train.jsonl")."""
    if DATA_DIR is None:
        raise FileNotFoundError("No data/ folder found. Clone the repository or set PTL_DATA_DIR.")
    path = DATA_DIR.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def list_datasets() -> list[str]:
    """Dataset folders that hold at least one .jsonl file."""
    root = data_path()
    return sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_dir() and any(p.glob("*.jsonl")) and not p.name.startswith(".")
        and "disqualified" not in p.parts and ".orig" not in p.parts
    )


def load_jsonl(path) -> list[dict]:
    """Read a .jsonl file (a path, or a path relative to data/) into a list of dicts."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = data_path(*path.parts)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(dataset: str, file: str):
    """Load data/<dataset>/<file> as a Hugging Face Dataset.

    load_split("aci-bench", "sft_train.jsonl") is the same as
    load_dataset("json", data_files="data/aci-bench/sft_train.jsonl", split="train").
    """
    from datasets import load_dataset

    return load_dataset("json", data_files=str(data_path(dataset, file)), split="train")
