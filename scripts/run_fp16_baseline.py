"""FP16 TinyLlama WikiText-2 perplexity baseline (task A1). Logs method=fp16 rows.

Colab:  python scripts/run_fp16_baseline.py                      # val_subset + val
        python scripts/run_fp16_baseline.py --include-test       # final row, run ONCE
        python scripts/run_fp16_baseline.py --seq-len 2048 --splits val   # sanity check, not logged
Prints seconds per split: use the val_subset time to settle DECISION A-4.
"""

import argparse
import time

from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.eval.perplexity import SEQ_LEN, VAL_SUBSET_WINDOWS, wikitext2_ppl
from rlmpq.evaluator import SPLITS
from rlmpq.results import DEFAULT_PATH, RunRecord, log_result

NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]  # test is only reachable via --include-test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(DEFAULT_PATH))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--seq-len",
        type=int,
        default=SEQ_LEN,
        help="non-default = sanity check against published long-context ppl: printed, never logged",
    )
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument(
        "--include-test",
        action="store_true",
        help="also score the held-out test split. Final numbers only, once.",
    )
    a = p.parse_args()
    log = a.seq_len == SEQ_LEN
    if a.include_test and not log:
        p.error("--include-test requires the default --seq-len")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINYLLAMA.hf_id)
    model = AutoModelForCausalLM.from_pretrained(TINYLLAMA.hf_id, torch_dtype=torch.float16)
    model.to(a.device)

    cfg = QuantConfig.uniform(0.0)
    cfg.meta = {"method": "fp16", "seq_len": a.seq_len, "val_subset_windows": VAL_SUBSET_WINDOWS}
    for split in a.splits + (["test"] if a.include_test else []):
        t0 = time.time()
        ppl = wikitext2_ppl(model, tok, split, a.seq_len, a.batch_size)
        dt = time.time() - t0
        print(f"fp16 {split} seq_len={a.seq_len}: ppl={ppl:.3f} ({dt:.1f}s on {a.device})")
        if not log:
            continue
        log_result(
            RunRecord(
                method="fp16",
                evaluator="torch",
                budget_frac=0.0,
                seed=0,  # deterministic: no sampling, fixed windows
                split=split,
                ppl=ppl,
                exception_bytes=0.0,
                config=cfg.to_dict(),
                is_final=split == "test",
                notes=f"{dt:.1f}s on {a.device}; fp16 weights",
            ),
            a.out,
        )


if __name__ == "__main__":
    main()
