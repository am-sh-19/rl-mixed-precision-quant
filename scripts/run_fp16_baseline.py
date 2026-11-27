"""FP16 TinyLlama WikiText-2 perplexity baseline (task A1). Logs method=fp16 rows.

Colab:  python scripts/run_fp16_baseline.py                      # val_subset + val
        python scripts/run_fp16_baseline.py --include-test       # adds the held-out test row
Rows are appended to results/final_fp16.jsonl. The test split is scored once: --include-test
refuses to run if a test row already exists unless --force (a deliberate provenance rerun).
Prints seconds per split: use the val_subset time to settle DECISION A-4.
Independent cross-check of this harness: scripts/check_ppl_reference.py.
"""

import argparse
import json
import platform
import time
from pathlib import Path

from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.eval.perplexity import SEQ_LEN, VAL_SUBSET_WINDOWS, wikitext2_eval
from rlmpq.evaluator import SPLITS
from rlmpq.results import RunRecord, log_result

NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]  # test is only reachable via --include-test
DEFAULT_OUT = "results/final_fp16.jsonl"


def has_test_row(path: str, method: str = "fp16") -> bool:
    p = Path(path)
    if not p.exists():
        return False
    rows = (json.loads(line) for line in p.read_text().splitlines() if line.strip())
    return any(r["method"] == method and r["split"] == "test" for r in rows)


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument(
        "--include-test",
        action="store_true",
        help="also score the held-out test split. Final numbers only, once.",
    )
    p.add_argument("--force", action="store_true", help="allow a second test row (provenance rerun)")
    a = p.parse_args()
    if a.include_test and has_test_row(a.out) and not a.force:
        p.error(f"{a.out} already has an fp16 test row; test is scored once. Use --force to rerun.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINYLLAMA.hf_id)
    model = AutoModelForCausalLM.from_pretrained(TINYLLAMA.hf_id, torch_dtype=torch.float16)
    model.to(a.device)
    env = environment()
    env["model_commit"] = getattr(model.config, "_commit_hash", None)

    for split in a.splits + (["test"] if a.include_test else []):
        if a.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = wikitext2_eval(model, tok, split, SEQ_LEN, a.batch_size)
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() if a.device.startswith("cuda") else None
        print(
            f"fp16 {split}: ppl={res.ppl:.6f} windows={res.n_windows} tokens={res.n_tokens} "
            f"({dt:.1f}s on {env['gpu']})"
        )
        cfg = QuantConfig.uniform(0.0)
        cfg.meta = {
            "method": "fp16",
            "dtype": "float16",
            "seq_len": SEQ_LEN,
            "batch_size": a.batch_size,
            "bos_policy": "stream start only",
            "join": "\\n\\n",
            "n_windows": res.n_windows,
            "n_tokens": res.n_tokens,
            "token_sha256": res.token_sha256,
            "val_subset_windows": VAL_SUBSET_WINDOWS if split == "val_subset" else None,
            **env,
        }
        log_result(
            RunRecord(
                method="fp16",
                evaluator="torch",
                budget_frac=0.0,
                seed=0,  # no sampling: single deterministic run, fixed windows
                split=split,
                ppl=res.ppl,
                exception_bytes=0.0,
                config=cfg.to_dict(),
                peak_mem_bytes=peak,
                is_final=split == "test",
                notes=f"{dt:.1f}s on {env['gpu']}; fp16 weights; single run, no sampling",
            ),
            a.out,
        )


if __name__ == "__main__":
    main()
