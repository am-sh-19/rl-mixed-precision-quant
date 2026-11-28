"""A3 sweep: the FP16 salient weight-channel path at a uniform fraction in every layer.

Colab:  python scripts/run_weight_path.py   # fractions x {awq, wnorm, random_layer x seeds} x {W4A16, W4A4}
Decision A-3 and the memory accounting are in docs/WORKSTREAMS.md. Each (score, fraction, seed) model is
built once from a copy of the loaded FP16 model that shares its block linears (a prototype of A5's
per-config apply), then scored at every activation setting on val_subset and val, on the same tokens as
the fp16 rows (token hash checked). Rows are DIAGNOSTICS (never final). Scores (default: awq, wnorm,
random_layer): awq (A6: mean|x| * ||W[:, c]|| from results/channel_scores_tinyllama.npz, made by
scripts/run_calibration.py), act_only (A6: mean|x| alone), wnorm (data-free weight column norm),
random_layer (seeded control, independent per linear, one row per seed) and random (legacy shared-pattern
control, only to reproduce the committed rows). The built model's sidecar bytes are checked against
memory.exception_bytes (within 1%). Resumable: configs already in --out are skipped unless --force.
awq and act_only configs are also keyed by the calibration draw (the ids hash in the calib_c4_index.json
next to the scores file), so scores from another draw (--channel-scores) are new configs; their
RunRecord.seed is the calibration seed.
"""

import argparse
import dataclasses
import gc
import json
import time
from pathlib import Path

from rlmpq.calib.salience import INDEX_PATH, SCORES_PATH
from rlmpq.config import TINYLLAMA, WEIGHT_FRAC_GRID, QuantConfig
from rlmpq.eval.perplexity import SEQ_LEN, load_token_ids, wikitext2_eval
from rlmpq.eval.provenance import assert_same_tokens, environment, eval_meta, fp16_reference
from rlmpq.evaluator import SPLITS
from rlmpq.memory import exception_bytes
from rlmpq.results import RunRecord, load_results, log_result

NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]
DEFAULT_OUT = "results/final_weight_path.jsonl"
TABLE_SCORES = ("awq", "act_only")  # read from the A6 calibration scores; the others use no calibration data
# Calibration draw of the rows logged before the hash was recorded: every weight_path_awq row in commit
# f85d55b, committed together with this draw's results/calib_c4_index.json (seed 0).
LEGACY_CALIB = "b39c7c7355801b952507c874b687e686929d08be80c1aef65f9834e89c974f26"


def key(method: str, a_bits: int, frac: float, seed: int | None, split: str, calib: str | None) -> tuple:
    return (method, a_bits, frac, seed, split, calib)


def row_key(r: dict) -> tuple:
    """Resume key of a logged row; `calib` (the calibration ids hash) separates calibration draws."""
    meta = r["config"]["meta"]
    calib = meta.get("calibration_ids_sha256")
    if calib is None and meta["score"] in TABLE_SCORES:
        calib = LEGACY_CALIB
    return key(r["method"], r["config"]["a_bits"], meta["weight_frac"], meta.get("seed"), r["split"], calib)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--fracs", type=float, nargs="+", default=[f for f in WEIGHT_FRAC_GRID if f > 0])
    # awq: mean|x|*||W[:, c]||; act_only: mean|x| alone; random = legacy shared-pattern control
    scores = ["awq", "act_only", "wnorm", "random", "random_layer"]
    p.add_argument("--scores", nargs="+", default=["awq", "wnorm", "random_layer"], choices=scores)
    p.add_argument("--channel-scores", default=SCORES_PATH, help="A6 npz, for --scores awq / act_only")
    p.add_argument("--act-bits", type=int, nargs="+", default=[16, 4], help="16 = activations unquantized")
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the random control")
    p.add_argument("--force", action="store_true", help="re-run configs already present in --out")
    a = p.parse_args()
    refs = {s: fp16_reference(s) for s in a.splits}
    if any(ref is None for ref in refs.values()):
        p.error("no fp16 rows in results/final_fp16.jsonl; run scripts/run_baselines.py --method fp16 first.")
    # which calibration draw made the scores: run_calibration.py writes its index next to the scores file
    calib_hash = calib_seed = None
    if set(a.scores) & set(TABLE_SCORES):
        index = Path(a.channel_scores).with_name(Path(INDEX_PATH).name)
        if not index.exists():
            p.error(f"{index} not found: rows could not record which calibration draw made the scores")
        recipe = json.loads(index.read_text())
        calib_hash, calib_seed = recipe["ids_sha256"], recipe["seed"]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rlmpq.calib.salience import load_channel_scores
    from rlmpq.quant.apply import (
        apply_uniform_quant,
        copy_sharing_block_linears,
    )  # import torch: not at module scope
    from rlmpq.quant.channels import random_layer_scores, random_scores, table_scores, weight_norm_scores
    from rlmpq.quant.qlinear import QuantLinear

    tables = {}
    if "awq" in a.scores:
        tables["awq"] = load_channel_scores(a.channel_scores, "score")
    if "act_only" in a.scores:
        tables["act_only"] = load_channel_scores(a.channel_scores, "actmean")

    def scorer(score: str, seed: int | None):
        if score in tables:
            return table_scores(tables[score])
        if score == "random":  # legacy: identical channels in every same-width linear
            return lambda w, key: random_scores(w, seed)
        if score == "random_layer":
            return lambda w, key: random_layer_scores(w, seed, key)
        return weight_norm_scores  # "wnorm"; the frac-0 baseline never calls it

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

    configs = [("none", 0.0, None)]  # frac 0 = uniform W4
    for sc in a.scores:
        for f in a.fracs:
            configs += [(sc, f, s) for s in a.seeds] if sc.startswith("random") else [(sc, f, None)]
    for score, frac, seed in configs:
        method = f"weight_path_{score}"
        calib = calib_hash if score in TABLE_SCORES else None
        todo = {}
        for ab in a.act_bits:
            todo[ab] = [s for s in a.splits if key(method, ab, frac, seed, s, calib) not in done]
        if not any(todo.values()):
            continue
        model = copy_sharing_block_linears(base)
        n = apply_uniform_quant(model, 4, 4, weight_frac=frac, scores_fn=scorer(score, seed))
        assert n == TINYLLAMA.n_layers * len(TINYLLAMA.linears), n
        quant = [m for m in model.modules() if isinstance(m, QuantLinear)]
        cfg = QuantConfig.uniform(0.0, weight_frac=frac)
        expected = exception_bytes(cfg)  # activation bits do not change the exception memory
        measured = sum(m.exception_bytes() for m in quant)
        assert abs(measured - expected) <= 0.01 * max(expected, 1), (measured, expected)
        for a_bits, splits in todo.items():
            for m in quant:
                m.a_bits = a_bits  # the weights do not depend on activation bits: reuse the built model
            row_cfg = dataclasses.replace(cfg, w_bits=4, a_bits=a_bits)
            for split in splits:
                t0 = time.time()
                res = wikitext2_eval(model, tok, split, SEQ_LEN, a.batch_size)
                dt = time.time() - t0
                assert_same_tokens(refs[split], res, split)
                print(
                    f"W4A{a_bits} {score:6} seed={seed!s:4} frac={frac:<6} {split:10} ppl={res.ppl:9.4f} "
                    f"sidecar={measured / 2**20:6.1f} MiB ({dt:.1f}s)"
                )
                row_cfg.meta = {
                    "method": method,
                    "score": score,
                    "weight_frac": frac,
                    "seed": seed,
                    "measured_exception_bytes": measured,
                    "calibration_ids_sha256": calib,
                    **eval_meta(res, a.batch_size, env),
                }
                notes = f"{dt:.1f}s eval, {env['gpu']}; A3 diagnostic; deterministic, 1 run"
                log_result(
                    RunRecord(
                        method=method,
                        evaluator="torch",
                        budget_frac=0.0,
                        # awq/act_only: the calibration draw's seed; random: the control's; else 0
                        seed=calib_seed if calib else (seed or 0),
                        split=split,
                        ppl=res.ppl,
                        exception_bytes=expected,
                        config=row_cfg.to_dict(),
                        notes=notes,
                    ),
                    a.out,
                )
        del model, quant
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
