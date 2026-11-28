"""A3 sweep: the FP16 salient weight-channel path at a uniform fraction in every layer.

Colab:  python scripts/run_weight_path.py   # fractions x {wnorm, random x seeds, awq} x {W4A16, W4A4}
Each config deep-copies the loaded FP16 model (a prototype of A5's per-config apply), protects the
top `weight_frac` input channels of every block linear (decision A-3: exact FP16 columns, excluded
from group min/max, activations stay 4-bit), and scores val_subset and val on the same tokens as
the fp16 rows (token hash checked). Rows are DIAGNOSTICS (never final). Scores: wnorm (data-free
weight column norm), random (seeded control, one row per seed) and awq (A6: mean|x| * ||W[:, c]|| from
the C4 calibration, results/channel_scores_tinyllama.npz; run scripts/run_calibration.py first).
The measured sidecar bytes of the built model are asserted against memory.exception_bytes (within 1%).
Done when (A3): perplexity drops as weight_frac rises, for both activation settings.
Resumable: configs already in --out are skipped unless --force.
"""

import argparse
import copy
import gc
import time

from rlmpq.calib.salience import SCORES_PATH
from rlmpq.config import TINYLLAMA, WEIGHT_FRAC_GRID, QuantConfig
from rlmpq.eval.perplexity import SEQ_LEN, load_token_ids, wikitext2_eval
from rlmpq.eval.provenance import environment, fp16_reference
from rlmpq.evaluator import SPLITS
from rlmpq.memory import exception_bytes
from rlmpq.results import RunRecord, load_results, log_result

NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]
DEFAULT_OUT = "results/final_weight_path.jsonl"


def row_key(r: dict) -> tuple:
    meta = r["config"]["meta"]
    return (r["method"], r["config"]["a_bits"], meta["weight_frac"], meta.get("seed"), r["split"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--fracs", type=float, nargs="+", default=[f for f in WEIGHT_FRAC_GRID if f > 0])
    p.add_argument(
        "--scores", nargs="+", default=["awq", "wnorm", "random"], choices=["awq", "wnorm", "random"]
    )
    p.add_argument("--channel-scores", default=SCORES_PATH, help="A6 npz, needed for --scores awq")
    p.add_argument("--act-bits", type=int, nargs="+", default=[16, 4], help="16 = activations unquantized")
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the random control")
    p.add_argument("--force", action="store_true", help="re-run configs already present in --out")
    a = p.parse_args()
    refs = {s: fp16_reference(s) for s in a.splits}
    if any(ref is None for ref in refs.values()):
        p.error("no fp16 rows in results/final_fp16.jsonl; run scripts/run_baselines.py --method fp16 first.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rlmpq.quant.apply import apply_uniform_quant  # imports torch: kept out of module scope (CI has none)
    from rlmpq.quant.channels import random_scores, table_scores, weight_norm_scores
    from rlmpq.quant.qlinear import QuantLinear

    table = None
    if "awq" in a.scores:
        from rlmpq.calib.salience import load_channel_scores

        table = load_channel_scores(a.channel_scores)
    tok = AutoTokenizer.from_pretrained(TINYLLAMA.hf_id)
    base = AutoModelForCausalLM.from_pretrained(TINYLLAMA.hf_id, torch_dtype=torch.float16).to(a.device)
    env = environment()
    done = (
        set()
        if a.force
        else {row_key(r) for r in load_results(a.out) if "weight_frac" in r["config"]["meta"]}
    )
    for split in a.splits:
        load_token_ids(tok, split)  # tokenize once, outside every timer

    for a_bits in a.act_bits:
        configs = [("none", 0.0, None)]  # frac 0 = uniform W4
        for sc in a.scores:
            for f in a.fracs:
                configs += [(sc, f, s) for s in a.seeds] if sc == "random" else [(sc, f, None)]
        for score, frac, seed in configs:
            method = f"weight_path_{score}"
            todo = [s for s in a.splits if (method, a_bits, frac, seed, s) not in done]
            if not todo:
                continue
            model = copy.deepcopy(base)
            scores_fn = {
                "awq": table_scores(table) if table else None,
                "wnorm": weight_norm_scores,
                "random": lambda w, key, seed=seed: random_scores(w, seed),
                "none": weight_norm_scores,
            }[score]
            n = apply_uniform_quant(model, 4, a_bits, weight_frac=frac, scores_fn=scores_fn)
            assert n == TINYLLAMA.n_layers * len(TINYLLAMA.linears), n
            cfg = QuantConfig.uniform(0.0, weight_frac=frac)
            cfg.w_bits, cfg.a_bits = 4, a_bits
            measured = sum(m.exception_bytes() for m in model.modules() if isinstance(m, QuantLinear))
            expected = exception_bytes(cfg)
            assert abs(measured - expected) <= 0.01 * max(expected, 1), (measured, expected)
            for split in todo:
                t0 = time.time()
                res = wikitext2_eval(model, tok, split, SEQ_LEN, a.batch_size)
                dt = time.time() - t0
                ref_meta = refs[split]["config"]["meta"]
                if (ref_meta.get("token_sha256"), ref_meta.get("n_windows")) != (
                    res.token_sha256,
                    res.n_windows,
                ):
                    raise SystemExit(
                        f"{split}: scored different tokens than fp16 row {refs[split]['run_id']}"
                    )
                print(
                    f"W4A{a_bits} {score:6} seed={seed!s:4} frac={frac:<6} {split:10} ppl={res.ppl:9.4f} "
                    f"sidecar={measured / 2**20:6.1f} MiB ({dt:.1f}s)"
                )
                cfg.meta = {
                    "method": method,
                    "score": score,
                    "weight_frac": frac,
                    "seed": seed,
                    "measured_exception_bytes": measured,
                    "dtype": "float16",
                    "seq_len": SEQ_LEN,
                    "batch_size": a.batch_size,
                    "bos_policy": "stream start only",
                    "n_windows": res.n_windows,
                    "n_tokens": res.n_tokens,
                    "token_sha256": res.token_sha256,
                    **env,
                }
                notes = f"{dt:.1f}s eval, {env['gpu']}; A3 diagnostic, data-free scores; deterministic, 1 run"
                log_result(
                    RunRecord(
                        method=method,
                        evaluator="torch",
                        budget_frac=0.0,
                        seed=0,
                        split=split,
                        ppl=res.ppl,
                        exception_bytes=expected,
                        config=cfg.to_dict(),
                        notes=notes,
                    ),
                    a.out,
                )
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
