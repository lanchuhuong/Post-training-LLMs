"""Small checks so a cell fails early with a clear message instead of a CUDA out-of-memory error."""

import sys


def on_colab() -> bool:
    return "google.colab" in sys.modules


def gpu_memory_gb() -> float:
    """Total memory of GPU 0 in GB, or 0 without a CUDA GPU."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def require_gpu(min_gb: float, what: str = "This cell") -> bool:
    """Print a warning and return False if the GPU has less than min_gb of memory."""
    have = gpu_memory_gb()
    if have >= min_gb:
        return True
    where = f"a {have:.0f} GB GPU" if have else "no CUDA GPU"
    print(f"WARNING: {what} needs about {min_gb:.0f} GB of GPU memory; you have {where}.")
    return False
