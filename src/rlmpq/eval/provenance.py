"""Helpers shared by the scripts that write result rows (torch is imported lazily: CI has none)."""

import platform
from pathlib import Path

from ..config import TINYLLAMA
from ..results import latest_row, load_results
from .perplexity import SEQ_LEN


def out_path(method: str) -> str:
    return f"results/final_{method}.jsonl"


def fp16_reference(split: str, model_id: str | None = TINYLLAMA.hf_id) -> dict | None:
    """Latest committed fp16 row for `split` and `model_id` (default TinyLlama), or None.

    Legacy rows with no `config.model` field match TinyLlama so existing tests and rows stay valid."""
    rows = load_results(out_path("fp16"))
    if model_id is not None:
        rows = [
            r
            for r in rows
            if r.get("config", {}).get("model") == model_id
            or (model_id == TINYLLAMA.hf_id and r.get("config", {}).get("model") is None)
        ]
    return latest_row(rows, method="fp16", split=split)


def assert_same_tokens(ref: dict, res, split: str) -> None:
    """Exit unless `res` (a PplResult) scored exactly the tokens of the fp16 row `ref`."""
    meta = ref["config"]["meta"]
    if (meta.get("token_sha256"), meta.get("n_windows")) != (res.token_sha256, res.n_windows):
        raise SystemExit(f"{split}: scored different tokens than the fp16 row {ref['run_id']}")


def bos_policy_for(tokenizer) -> str:
    """Describe BOS handling for `tokenizer` (Qwen2.5 has bos_token=None; Llama adds stream-start BOS)."""
    return (
        "none (bos_token is None)" if getattr(tokenizer, "bos_token", None) is None else "stream start only"
    )


def eval_meta(
    res,
    batch_size: int,
    env: dict,
    dtype: str = "float16",
    bos_policy: str = "stream start only",
) -> dict:
    """Provenance every evaluation row carries: protocol, token counts and hash, environment."""
    return {
        "dtype": dtype,
        "seq_len": SEQ_LEN,
        "batch_size": batch_size,
        "bos_policy": bos_policy,
        "n_windows": res.n_windows,
        "n_tokens": res.n_tokens,
        "token_sha256": res.token_sha256,
        **env,
    }


def model_revision(hf_id: str) -> str | None:
    """Commit hash of the cached snapshot `from_pretrained(hf_id)` loads, or None if it cannot be told.

    `model.config._commit_hash` is None with the transformers we run, so the rows that relied on it record
    no revision; the snapshot folder name is the commit."""
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(hf_id, local_files_only=True)).name
    except Exception:
        return None


def row_env(r: dict) -> tuple:
    """(GPU, batch size, torch version) a row was scored with: rows are comparable only within one."""
    m = r.get("config", {}).get("meta", {})
    return (m.get("gpu"), m.get("batch_size"), m.get("torch"))


COMPARABLE_ANYWHERE = ("fp16", "fp16_sanity")  # unquantized: no 4-bit rounding to amplify numeric differences


def assert_one_environment(rows: list[dict]) -> None:
    """Raise ValueError unless all quantized rows were scored in one (GPU type, batch size, torch version).

    A quantized model's perplexity is deterministic within one such environment but differs between them,
    so rows from two must not share a table or a figure. A real-evaluator row that does not record its GPU
    is refused too: it cannot be shown to be comparable. Exempt: stub rows and the unquantized
    COMPARABLE_ANYWHERE methods."""
    envs: dict[tuple, list[str]] = {}
    for r in rows:
        if r.get("evaluator") == "stub" or r.get("method") in COMPARABLE_ANYWHERE:
            continue
        env = row_env(r)
        if not env[0]:
            raise ValueError(
                f"row {r.get('run_id', '?')} ({r.get('method')}) does not record the GPU it was scored on"
            )
        envs.setdefault(env, []).append(r.get("run_id", "?"))
    if len(envs) > 1:
        seen = "; ".join(
            f"{gpu}, batch {bs}, torch {tv}: {len(ids)} rows (e.g. {ids[0]})"
            for (gpu, bs, tv), ids in envs.items()
        )
        raise ValueError(f"rows from {len(envs)} evaluation environments cannot be compared: {seen}")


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


ENV_KEYS = ("gpu", "batch_size", "torch", "transformers", "datasets", "python")


def evaluator_env(ev) -> dict:
    """The ENV_KEYS an evaluator will record, read before it evaluates anything (all None for the stub)."""
    env = getattr(ev, "env", None) or {}
    return {k: getattr(ev, "batch_size", None) if k == "batch_size" else env.get(k) for k in ENV_KEYS}


def assert_env_matches(ev, rows: list[dict], what: str) -> None:
    """Exit before evaluating unless `ev` matches the environment and model recorded in `rows`."""
    now = evaluator_env(ev)
    ev_model = getattr(getattr(ev, "spec", None), "hf_id", None)
    for r in rows:
        row_model = r.get("config", {}).get("model")
        if ev_model and row_model and row_model != ev_model:
            raise SystemExit(
                f"{what} ({r.get('run_id')}) was scored on model {row_model}; this evaluator is {ev_model}"
            )
        prev = {k: r.get("config", {}).get("meta", {}).get(k) for k in ENV_KEYS}
        if prev != now:
            raise SystemExit(f"{what} ({r.get('run_id')}) was scored in {prev}; this evaluator is {now}")
