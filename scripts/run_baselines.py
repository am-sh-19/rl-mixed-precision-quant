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
import time

from rlmpq.config import MODELS, QuantConfig, get_model_spec
from rlmpq.eval.perplexity import SEQ_LEN, VAL_SUBSET_WINDOWS, load_token_ids, wikitext2_eval
from rlmpq.eval.provenance import (
    assert_env_matches,
    assert_same_tokens,
    bos_policy_for,
    environment,
    eval_meta,
    fp16_reference,
    model_revision,
    out_path,
)
from rlmpq.evaluator import SPLITS
from rlmpq.quant.bits import FULL_PRECISION_BITS as FP
from rlmpq.results import RunRecord, load_results, log_result

# (w_bits, a_bits) per method; FP (16) = that side unquantized. w4a16 / w16a4 are diagnostics: they check
# the weight quantizer (W4A16 should sit near fp16) and show which side drives the W4A4 gap.
BITS = {"fp16": (FP, FP), "uniform_w4a4": (4, 4), "uniform_w4a16": (4, FP), "uniform_w16a4": (FP, 4)}
# Budget-matched uniform baseline: group size 64 costs 0.5625 B/weight vs 0.53125 at 128, +5.9%,
# about the size of the 5% exception budget (memory.w4_bytes_per_weight).
BITS["uniform_w4a4_g64"] = (4, 4)
GROUP_SIZE = {"uniform_w4a4_g64": 64}  # default 128
METHODS = tuple(BITS)
NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]  # test is only reachable via --include-test
TEST_DEFERRED = set(METHODS) - {"fp16"}  # no test row until the quantizer is frozen
FINAL = {("fp16", "test"), ("uniform_w4a4", "val")}  # the (method, split) rows figures treat as results


def has_row(path: str, method: str, split: str, model_id: str | None = None) -> bool:
    return any(
        r["method"] == method
        and r["split"] == split
        and (model_id is None or r.get("config", {}).get("model") == model_id)
        for r in load_results(path)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=METHODS, default="fp16")
    p.add_argument("--model", default="tinyllama", help=f"model name or HF id ({', '.join(MODELS)})")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="default: results/final_<method>.jsonl")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--splits", nargs="*", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument(
        "--include-test",
        action="store_true",
        help="also score the held-out test split. Final numbers only, once.",
    )
    p.add_argument("--exp-id", default=None, help="optional experiment ID from docs/EXPERIMENTS.md")
    p.add_argument("--match-env", default=None, help="step file whose GPU, batch, versions to match")
    p.add_argument("--force", action="store_true", help="allow a second test row (provenance rerun)")
    a = p.parse_args()
    spec = get_model_spec(a.model)
    out = a.out or out_path(a.method)
    if a.include_test and a.method in TEST_DEFERRED:
        p.error(f"{a.method}: test row deferred until the quantizer is frozen (see TEST_DEFERRED).")
    wanted = list(a.splits) + (["test"] if a.include_test else [])
    if not wanted:
        p.error("nothing to evaluate: pass --splits or --include-test")
    dup = [s for s in wanted if has_row(out, a.method, s, model_id=spec.hf_id)]
    if dup and not a.force:  # the file is append-only: a rerun would add a second row to pick from
        p.error(f"{out} already has {a.method} rows for {dup}. Use --force to append another (test: once).")
    quantized = a.method != "fp16"
    # every scored split, test included: checked here, before the model loads and any split is scored
    refs = {s: fp16_reference(s, model_id=spec.hf_id) for s in wanted} if quantized else {}
    missing = [s for s, ref in refs.items() if ref is None]
    if missing:
        p.error(f"no fp16 rows in {out_path('fp16')} for {missing} ({spec.hf_id}); run --method fp16 first.")

    import types

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rlmpq.quant.apply import apply_uniform_quant  # imports torch: kept out of module scope (CI has none)

    env = environment()
    env["gpu"] = (
        torch.cuda.get_device_name(torch.device(a.device)) if a.device.startswith("cuda") else a.device
    )
    if a.match_env:
        probe = types.SimpleNamespace(env=env, batch_size=a.batch_size, spec=spec)
        assert_env_matches(probe, load_results(a.match_env, allow_stub=True), a.match_env)

    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, torch_dtype=getattr(torch, spec.dtype))
    cfg = QuantConfig.uniform(0.0, model=spec)  # no exception budget: weight_frac = act_frac = 0
    cfg.w_bits, cfg.a_bits = BITS[a.method]
    cfg.group_size = GROUP_SIZE.get(a.method, cfg.group_size)
    if quantized:
        block_linears = frozenset(lin.name for lin in spec.linears)
        # Keep unquantized weights on CPU and quantize linear-by-linear onto a.device (1x VRAM).
        n = apply_uniform_quant(
            model,
            cfg.w_bits,
            cfg.a_bits,
            cfg.group_size,
            block_linears=block_linears,
            target_device=a.device,
        )
        assert n == spec.n_layers * len(spec.linears), n
        print(f"replaced {n} linears with W{cfg.w_bits}A{cfg.a_bits} fake-quant")
    else:
        model.to(a.device)
    env["model_revision"] = model_revision(spec.hf_id)
    env["model_commit"] = getattr(model.config, "_commit_hash", None)
    bos_policy = bos_policy_for(tok)
    cuda = a.device.startswith("cuda")

    for split in wanted:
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
        if quantized:
            ref = refs[split]
            assert_same_tokens(ref, res, split)
            print(f"  matched tokens with fp16 row {ref['run_id']} (ppl {ref['ppl']:.4f})")
        cfg.meta = {
            "method": a.method,
            "join": "\\n\\n",
            "val_subset_windows": VAL_SUBSET_WINDOWS if split == "val_subset" else None,
            **({"exp_id": a.exp_id} if a.exp_id else {}),
            **eval_meta(res, a.batch_size, env, dtype=spec.dtype, bos_policy=bos_policy),
        }
        notes = f"{dt:.1f}s eval (excl. tokenization), {env['gpu']}; deterministic, 1 run, no calibration"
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
                peak_mem_bytes=None
                if quantized
                else peak,  # fake quant stores FP16 weights: not a memory number
                is_final=(a.method, split) in FINAL,  # diagnostics are never final
                notes=notes,
            ),
            out,
        )


if __name__ == "__main__":
    main()
