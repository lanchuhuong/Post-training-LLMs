"""The ptl helper package and the data folder that every notebook loads from."""

import json

import pytest

import ptl
from ptl.data import DATA_DIR, data_path, list_datasets, load_jsonl, load_split


def test_data_dir_found():
    assert (DATA_DIR / "README.md").is_file()


def test_every_dataset_folder_has_parseable_jsonl():
    folders = list_datasets()
    assert folders, "no datasets found"
    for folder in folders:
        for path in (DATA_DIR / folder).glob("*.jsonl"):
            with open(path) as f:
                for i, line in enumerate(f):
                    if line.strip():
                        json.loads(line)  # raises on a broken row


def test_load_jsonl_relative_path():
    rows = load_jsonl("aci-bench/sft_valid.jsonl")
    assert len(rows) == 31


def test_load_split_returns_hf_dataset():
    ds = load_split("aci-bench", "sft_valid.jsonl")
    assert ds.num_rows == 31


def test_data_path_missing_file():
    with pytest.raises(FileNotFoundError):
        data_path("no-such-dataset", "x.jsonl")


def test_plotting_style():
    from ptl.plotting import figure

    fig, ax = figure()
    assert not ax.spines["top"].get_visible()


def test_require_gpu_without_gpu(capsys):
    from ptl.gpu import gpu_memory_gb, require_gpu

    if gpu_memory_gb() == 0:
        assert require_gpu(16) is False
        assert "WARNING" in capsys.readouterr().out
