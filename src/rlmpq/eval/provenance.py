"""Helpers shared by the scripts that write result rows (torch is imported lazily: CI has none)."""

import platform

from ..results import load_results
from .perplexity import SEQ_LEN


def out_path(method: str) -> str:
    return f"results/final_{method}.jsonl"


def fp16_reference(split: str) -> dict | None:
    """Latest committed fp16 row for `split` (the file is append-only), or None."""
    rows = [r for r in load_results(out_path("fp16")) if r["method"] == "fp16" and r["split"] == split]
    return max(rows, key=lambda r: r["timestamp"]) if rows else None


def assert_same_tokens(ref: dict, res, split: str) -> None:
    """Exit unless `res` (a PplResult) scored exactly the tokens of the fp16 row `ref`."""
    meta = ref["config"]["meta"]
    if (meta.get("token_sha256"), meta.get("n_windows")) != (res.token_sha256, res.n_windows):
        raise SystemExit(f"{split}: scored different tokens than the fp16 row {ref['run_id']}")


def eval_meta(res, batch_size: int, env: dict) -> dict:
    """Provenance every evaluation row carries: protocol, token counts and hash, environment."""
    return {
        "dtype": "float16",
        "seq_len": SEQ_LEN,
        "batch_size": batch_size,
        "bos_policy": "stream start only",
        "n_windows": res.n_windows,
        "n_tokens": res.n_tokens,
        "token_sha256": res.token_sha256,
        **env,
    }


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
