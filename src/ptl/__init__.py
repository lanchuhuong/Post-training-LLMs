"""Helpers for the "Post-Training LLMs in Action" code companion notebooks.

The notebooks hold the code from the book. This package only hides plumbing that is not
the point of a chapter: finding the data folder, plotting style, and GPU checks.
"""

from ptl.data import DATA_DIR, data_path, list_datasets, load_jsonl, load_split

__all__ = ["DATA_DIR", "data_path", "list_datasets", "load_jsonl", "load_split"]
