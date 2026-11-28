"""A4 sweep: the FP16 activation-outlier path at a uniform fraction in every layer (decision A-4).

Colab:  python scripts/run_act_path.py   # settings x {topk, random_layer x 3 seeds} x act_frac
        python scripts/run_act_path.py --settings w4a4 --fracs 0.005 0.01 \\
            --selects scale_only exact_only static           # mechanism controls and the static set
Per token and linear input, the act_frac * in_features channels with the largest |x| stay exact and are
left out of that token's 4-bit scale (docs/WORKSTREAMS.md for A-4 and the memory accounting). Weight
settings: w16a4 (clean activation signal), w4a4 (uniform weights, no protection) and w4a4_awq (plus 0.5%
activation-aware weight protection, the joint regime). Each weight setting is built once from a copy of
the loaded FP16 model and only the activation path changes between evaluations. Every config is scored
on val_subset and val on the same tokens as the fp16 rows (token hash checked); rows are DIAGNOSTICS
(never final). Selections (the `act_path_<name>` method):
  topk          the method: per token, the k largest |x|, exact and out of the scale
  random_layer  control: k random channels per token, seed mixed with the linear's index (one row per seed)
  random        legacy control (same seed in every linear), only to reproduce the committed rows
  scale_only    mechanism control: top-k left out of the scale but quantized (clipped), not exact
  exact_only    mechanism control: top-k kept exact but the scale still includes them
  static        control: the same k channels for every token, chosen by A6 calibration mean|x|
The built model's exception bytes (weight sidecar + the per-token outlier tensors for a REF_TOKENS-token
probe) are checked against memory.exception_bytes (within 1%; not for static, which memory.py does not
model). A determinism check runs first: GPU topk tie-breaking is not guaranteed stable, so two
evaluations of one config must match exactly. Resumable: configs already in --out are skipped unless
--force; w4a4_awq and static configs are keyed by the calibration draw (ids hash).
"""

import argparse
import dataclasses
import gc
import json
import time
from pathlib import Path

from rlmpq.calib.salience import INDEX_PATH, SCORES_PATH
from rlmpq.config import ACT_FRAC_GRID, TINYLLAMA, QuantConfig
from rlmpq.eval.perplexity import SEQ_LEN, load_token_ids, wikitext2_eval
from rlmpq.eval.provenance import assert_same_tokens, environment, eval_meta, fp16_reference
from rlmpq.evaluator import SPLITS
from rlmpq.memory import REF_TOKENS, exception_bytes
from rlmpq.results import RunRecord, load_results, log_result

NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]
DEFAULT_OUT = "results/final_act_path.jsonl"
AWQ_FRAC = (
    0.005  # the weight protection of the joint setting: the smallest swept fraction, already near its best
)
SETTINGS = {  # name -> (w_bits, weight_frac, protect with awq scores)
    "w16a4": (16, 0.0, False),
    "w4a4": (4, 0.0, False),
    "w4a4_awq": (4, AWQ_FRAC, True),
}
# selection name -> (QuantLinear select, mode)
SELECTS = {
    "topk": ("topk", "exact"),
    "random_layer": ("random", "exact"),
    "random": ("random", "exact"),
    "scale_only": ("topk", "scale_only"),
    "exact_only": ("topk", "exact_only"),
    "static": ("static", "exact"),
}
CONTROLS = {"scale_only", "exact_only", "static"}  # not deployable configs: never budget comparisons
SEED_STRIDE = 100003  # random_layer: linear i of seed s draws from stream s * SEED_STRIDE + i


def row_key(r: dict) -> tuple:
    """Resume key of a logged row; the calibration ids hash separates calibration draws."""
    meta = r["config"]["meta"]
    return (
        r["method"],
        meta["setting"],
        meta["act_frac"],
        meta.get("seed"),
        r["split"],
        meta.get("calibration_ids_sha256"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--fracs", type=float, nargs="+", default=[f for f in ACT_FRAC_GRID if f > 0])
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    p.add_argument("--selects", nargs="+", default=["topk", "random_layer"], choices=list(SELECTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the random controls")
    p.add_argument("--channel-scores", default=SCORES_PATH, help="A6 npz: w4a4_awq setting, static control")
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument("--force", action="store_true", help="re-run configs already present in --out")
    a = p.parse_args()
    refs = {s: fp16_reference(s) for s in a.splits}
    if any(ref is None for ref in refs.values()):
        p.error("no fp16 rows in results/final_fp16.jsonl; run scripts/run_baselines.py --method fp16 first.")
    use_table = "w4a4_awq" in a.settings or "static" in a.selects
    calib_hash = None
    if use_table:  # run_calibration.py writes its index next to the scores file
        index = Path(a.channel_scores).with_name(Path(INDEX_PATH).name)
        if not index.exists():
            p.error(f"{index} not found: rows could not record which calibration draw made the scores")
        calib_hash = json.loads(index.read_text())["ids_sha256"]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rlmpq.calib.salience import load_channel_scores
    from rlmpq.quant.apply import (  # import torch: not at module scope
        apply_uniform_quant,
        copy_sharing_block_linears,
    )
    from rlmpq.quant.channels import select_channels, table_scores
    from rlmpq.quant.qlinear import QuantLinear

    awq_table = load_channel_scores(a.channel_scores) if "w4a4_awq" in a.settings else None
    act_table = load_channel_scores(a.channel_scores, "actmean") if "static" in a.selects else None

    tok = AutoTokenizer.from_pretrained(TINYLLAMA.hf_id)
    base = AutoModelForCausalLM.from_pretrained(TINYLLAMA.hf_id, torch_dtype=torch.float16).to(a.device)
    env = environment()
    done = (
        set() if a.force else {row_key(r) for r in load_results(a.out) if "act_frac" in r["config"]["meta"]}
    )
    for split in a.splits:
        load_token_ids(tok, split)  # tokenize once, outside every timer

    configs = [("none", 0.0, None)]  # act_frac 0 = the plain per-token quantizer
    for sel in a.selects:
        for f in a.fracs:
            configs += [(sel, f, s) for s in a.seeds] if sel.startswith("random") else [(sel, f, None)]

    def configure(quant, sel, frac, seed):
        """Set every linear's activation path; also the per-evaluation reseed (resume == full run)."""
        qsel, mode = SELECTS.get(sel, ("topk", "exact"))
        for i, (name, m) in enumerate(quant):
            mseed = (seed or 0) if sel == "random" else (seed or 0) * SEED_STRIDE + i
            channels = None
            if sel == "static":
                channels = select_channels(torch.as_tensor(act_table[name]), frac)
            m.set_activation_path(frac, qsel, mseed, mode, channels)

    checked = False
    for setting in a.settings:
        w_bits, weight_frac, use_awq = SETTINGS[setting]

        def calib_of(sel, use_awq=use_awq):
            return calib_hash if use_awq or sel == "static" else None

        todo = {
            (sel, f, sd): [
                s for s in a.splits if (f"act_path_{sel}", setting, f, sd, s, calib_of(sel)) not in done
            ]
            for sel, f, sd in configs
        }
        if not any(todo.values()):
            continue
        model = copy_sharing_block_linears(base)
        kwargs = {"weight_frac": weight_frac, "scores_fn": table_scores(awq_table)} if use_awq else {}
        n = apply_uniform_quant(model, w_bits, 4, **kwargs)
        assert n == TINYLLAMA.n_layers * len(TINYLLAMA.linears), n
        quant = [(name, m) for name, m in model.named_modules() if isinstance(m, QuantLinear)]
        weight_bytes = sum(m.exception_bytes() for _, m in quant)
        if not checked:  # determinism: the first topk config evaluated twice must agree exactly
            configure(quant, "topk", 0.02, None)
            first = wikitext2_eval(model, tok, "val_subset", SEQ_LEN, a.batch_size).ppl
            again = wikitext2_eval(model, tok, "val_subset", SEQ_LEN, a.batch_size).ppl
            if first != again:
                raise SystemExit(f"topk evaluation is not deterministic: {first!r} vs {again!r}")
            print(f"determinism check passed: two topk evaluations both gave ppl {first:.6f}")
            checked = True
        for (sel, frac, seed), splits in todo.items():
            if not splits:
                continue
            method = f"act_path_{sel}"
            cfg = QuantConfig.uniform(0.0, weight_frac=weight_frac, act_frac=frac)
            row_cfg = dataclasses.replace(cfg, w_bits=w_bits, a_bits=4)
            for split_i, split in enumerate(splits):
                configure(quant, sel, frac, seed)  # reseed before EVERY evaluation
                if split_i == 0:  # the byte check counts the active path, so it follows configure
                    measured = weight_bytes + sum(m.activation_exception_bytes(REF_TOKENS) for _, m in quant)
                    expected = measured if sel == "static" else exception_bytes(cfg)  # memory.py: per token
                    assert abs(measured - expected) <= 0.01 * max(expected, 1), (measured, expected)
                t0 = time.time()
                res = wikitext2_eval(model, tok, split, SEQ_LEN, a.batch_size)
                dt = time.time() - t0
                assert_same_tokens(refs[split], res, split)
                print(
                    f"{setting:8} {sel:12} seed={seed!s:4} act_frac={frac:<6} {split:10} ppl={res.ppl:10.4f} "
                    f"exceptions={measured / 2**20:6.1f} MiB ({dt:.1f}s)"
                )
                row_cfg.meta = {
                    "method": method,
                    "setting": setting,
                    "act_frac": frac,
                    "act_select": sel,
                    "act_mode": SELECTS.get(sel, (None, "exact"))[1],
                    "control": sel in CONTROLS,
                    "seed": seed,
                    "weight_frac": weight_frac,
                    "weight_score": "awq" if use_awq else None,
                    "calibration_ids_sha256": calib_of(sel),
                    "measured_exception_bytes": measured,
                    **eval_meta(res, a.batch_size, env),
                }
                notes = f"{dt:.1f}s eval, {env['gpu']}; A4 diagnostic; deterministic, 1 run"
                log_result(
                    RunRecord(
                        method=method,
                        evaluator="torch",
                        budget_frac=0.0,
                        seed=seed or 0,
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
