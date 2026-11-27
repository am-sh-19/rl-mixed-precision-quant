"""Cross-check rlmpq's perplexity harness against an independent reference implementation.

The reference shares no code with rlmpq.eval.perplexity: it tokenizes the validation text itself,
cuts non-overlapping windows itself, and lets HF compute the shifted loss (`labels=`), batch
size 1. If both agree on FP16 TinyLlama WikiText-2 *validation* at 512 and 2048 tokens, the
harness is correct. This is the sanity check for AGENTS.md "FP16 perplexity ... before trusting
anything quantized"; no published number matched to our context length, split and checkpoint
exists, so we validate against a reference implementation instead.

Colab:  python scripts/check_ppl_reference.py
Never touches the test split. Both numbers are logged to results/final_fp16_sanity.jsonl.
"""

import argparse
import math

from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.eval.perplexity import wikitext2_eval
from rlmpq.results import RunRecord, log_result

SANITY_OUT = "results/final_fp16_sanity.jsonl"


def reference_ppl(model, tok, seq_len: int, device: str) -> tuple[float, int]:
    import torch
    from datasets import load_dataset

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    ids = tok(text, return_tensors="pt").input_ids
    nll, count = 0.0, 0
    n_windows = ids.size(1) // seq_len
    for i in range(n_windows):
        x = ids[:, i * seq_len : (i + 1) * seq_len].to(device)
        with torch.no_grad():
            loss = model(x, labels=x).loss  # HF shifts labels and averages over seq_len - 1 tokens
        nll += loss.item() * (seq_len - 1)
        count += seq_len - 1
    return math.exp(nll / count), n_windows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=SANITY_OUT)
    p.add_argument("--seq-lens", type=int, nargs="+", default=[512, 2048])
    p.add_argument("--tol", type=float, default=1e-3, help="max relative difference")
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINYLLAMA.hf_id)
    model = AutoModelForCausalLM.from_pretrained(TINYLLAMA.hf_id, torch_dtype=torch.float16)
    model.to(a.device).eval()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    worst = 0.0
    for seq_len in a.seq_lens:
        ours = wikitext2_eval(model, tok, "val", seq_len, batch_size=max(1, 4096 // seq_len))
        ref, ref_windows = reference_ppl(model, tok, seq_len, a.device)
        rel = abs(ours.ppl - ref) / ref
        worst = max(worst, rel)
        print(
            f"val seq_len={seq_len}: ours={ours.ppl:.6f} ({ours.n_windows} windows) "
            f"reference={ref:.6f} ({ref_windows} windows) rel_diff={rel:.2e}"
        )
        for impl, ppl in (("rlmpq", ours.ppl), ("hf_reference", ref)):
            cfg = QuantConfig.uniform(0.0)
            cfg.meta = {"method": "fp16_sanity", "impl": impl, "seq_len": seq_len, "gpu": gpu}
            log_result(
                RunRecord(
                    method="fp16_sanity",
                    evaluator="torch",
                    budget_frac=0.0,
                    seed=0,
                    split="val",
                    ppl=ppl,
                    exception_bytes=0.0,
                    config=cfg.to_dict(),
                    notes=f"impl={impl}; seq_len={seq_len}; sanity cross-check, not a result",
                ),
                a.out,
            )
    status = "PASS" if worst <= a.tol else "FAIL"
    print(f"{status}: worst relative difference {worst:.2e} (tolerance {a.tol:.0e})")
    raise SystemExit(0 if worst <= a.tol else 1)


if __name__ == "__main__":
    main()
