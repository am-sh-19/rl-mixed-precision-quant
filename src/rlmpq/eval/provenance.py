"""Helpers shared by the scripts that write result rows (torch is imported lazily: CI has none)."""

import platform

from ..results import load_results


def out_path(method: str) -> str:
    return f"results/final_{method}.jsonl"


def fp16_reference(split: str) -> dict | None:
    """Latest committed fp16 row for `split` (the file is append-only), or None."""
    rows = [r for r in load_results(out_path("fp16")) if r["method"] == "fp16" and r["split"] == split]
    return max(rows, key=lambda r: r["timestamp"]) if rows else None


def environment() -> dict:
    import datasets
    import torch
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
