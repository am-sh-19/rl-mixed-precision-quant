"""WikiText-2 perplexity baselines for TinyLlama (tasks A1 and A2): fp16 and uniform W4A4.

Colab:  python scripts/run_baselines.py --method fp16 --include-test   # A1
        python scripts/run_baselines.py --method uniform_w4a4          # A2: val_subset + val
        python scripts/run_baselines.py --method uniform_w4a16         # A2 diagnostics (also w16a4)
Rows go to results/final_<method>.jsonl (append-only). The test split is scored once per method:
--include-test refuses to run if a test row exists unless --force. uniform_w4a4 has no test row
until the quantizer is frozen (a later quantizer change would force a second test evaluation).
uniform_w4a4 refuses to run unless the fp16 rows exist and score identical tokens (token hash).
The per-split time excludes dataset loading and tokenization (cached in a search loop): use the
val_subset time to settle DECISION A-4. Cross-check of the harness: scripts/check_ppl_reference.py.
"""

import argparse
import json
import platform
import time
from pathlib import Path

from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.eval.perplexity import SEQ_LEN, VAL_SUBSET_WINDOWS, load_token_ids, wikitext2_eval
from rlmpq.evaluator import SPLITS
from rlmpq.quant.apply import apply_uniform_quant
from rlmpq.results import RunRecord, log_result

# (w_bits, a_bits) per method; 16 = that side unquantized. w4a16 / w16a4 are diagnostics: they check
# the weight quantizer (W4A16 should sit near fp16) and show which side drives the W4A4 gap.
BITS = {"fp16": None, "uniform_w4a4": (4, 4), "uniform_w4a16": (4, 16), "uniform_w16a4": (16, 4)}
METHODS = tuple(BITS)
NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]  # test is only reachable via --include-test
TEST_DEFERRED = set(METHODS) - {"fp16"}  # no test row until the quantizer is frozen
FINAL_SPLIT = {"fp16": "test", "uniform_w4a4": "val"}  # the row figures treat as the method's result
QUANTIZER = (
    "round-to-nearest; weights asymmetric per-group-128 with FP16 scale+zero; activations symmetric "
    "per-token; only the 7 linears per block; embeddings, lm_head, attention matmuls, KV cache stay FP16"
)


def out_path(method: str) -> str:
    return f"results/final_{method}.jsonl"


def read_rows(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def has_test_row(path: str, method: str) -> bool:
    return any(r["method"] == method and r["split"] == "test" for r in read_rows(path))


def fp16_reference(split: str) -> dict | None:
    """Latest committed fp16 row for `split` (the file is append-only)."""
    rows = [r for r in read_rows(out_path("fp16")) if r["method"] == "fp16" and r["split"] == split]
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=METHODS, default="fp16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="default: results/final_<method>.jsonl")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument(
        "--include-test",
        action="store_true",
        help="also score the held-out test split. Final numbers only, once.",
    )
    p.add_argument("--force", action="store_true", help="allow a second test row (provenance rerun)")
    a = p.parse_args()
    out = a.out or out_path(a.method)
    if a.include_test and a.method in TEST_DEFERRED:
        p.error(f"{a.method}: test row deferred until the quantizer is frozen (see TEST_DEFERRED).")
    if a.include_test and has_test_row(out, a.method) and not a.force:
        p.error(f"{out} already has a {a.method} test row; test is scored once. Use --force to rerun.")
    if a.method != "fp16":
        missing = [s for s in a.splits if fp16_reference(s) is None]
        if missing:
            p.error(f"no fp16 rows in {out_path('fp16')} for {missing}; run --method fp16 first.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINYLLAMA.hf_id)
    model = AutoModelForCausalLM.from_pretrained(TINYLLAMA.hf_id, torch_dtype=torch.float16)
    model.to(a.device)
    w_bits, a_bits = BITS[a.method] or (16, 16)
    if BITS[a.method]:
        n = apply_uniform_quant(model, w_bits, a_bits, QuantConfig.uniform(0.0).group_size)
        assert n == TINYLLAMA.n_layers * len(TINYLLAMA.linears), n
        print(f"replaced {n} linears with W{w_bits}A{a_bits} fake-quant")
    env = environment()
    env["model_commit"] = getattr(model.config, "_commit_hash", None)
    cuda = a.device.startswith("cuda")

    for split in a.splits + (["test"] if a.include_test else []):
        load_token_ids(tok, split)  # load + tokenize outside the timer: cached in a search loop
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = wikitext2_eval(model, tok, split, SEQ_LEN, a.batch_size)
        if cuda:
            torch.cuda.synchronize()
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() if cuda else None
        print(
            f"{a.method} {split}: ppl={res.ppl:.6f} windows={res.n_windows} tokens={res.n_tokens} "
            f"({dt:.1f}s on {env['gpu']})"
        )
        if a.method != "fp16":
            ref = fp16_reference(split)
            ref_meta = ref["config"]["meta"]
            if (ref_meta.get("token_sha256"), ref_meta.get("n_windows")) != (res.token_sha256, res.n_windows):
                raise SystemExit(f"{split}: scored different tokens than the fp16 row {ref['run_id']}")
            print(f"  matched tokens with fp16 row {ref['run_id']} (ppl {ref['ppl']:.4f})")
        cfg = QuantConfig.uniform(0.0)  # no exception budget: weight_frac = act_frac = 0
        cfg.w_bits, cfg.a_bits = w_bits, a_bits
        cfg.meta = {
            "method": a.method,
            "dtype": "float16",
            "seq_len": SEQ_LEN,
            "batch_size": a.batch_size,
            "bos_policy": "stream start only",
            "join": "\\n\\n",
            "n_windows": res.n_windows,
            "n_tokens": res.n_tokens,
            "token_sha256": res.token_sha256,
            "val_subset_windows": VAL_SUBSET_WINDOWS if split == "val_subset" else None,
            "quantizer": QUANTIZER if a.method != "fp16" else None,
            **env,
        }
        log_result(
            RunRecord(
                method=a.method,
                evaluator="torch",
                budget_frac=0.0,
                seed=0,  # no sampling: single deterministic run, fixed windows
                split=split,
                ppl=res.ppl,
                exception_bytes=0.0,
                config=cfg.to_dict(),
                peak_mem_bytes=peak,
                is_final=split == FINAL_SPLIT.get(a.method),  # diagnostics are never final
                notes=f"{dt:.1f}s eval (excl. tokenization) on {env['gpu']}; single run, no sampling",
            ),
            out,
        )


if __name__ == "__main__":
    main()
