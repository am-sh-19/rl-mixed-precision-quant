"""C3: time to first token, decode speed, GPU memory and storage for the poster/report setups.

    python scripts/run_systems.py                 # all five setups
    python scripts/run_systems.py --only fp16     # one setup

Same five setups as C2 (scripts/run_hellaswag.py), each rebuilt from its committed row: FP16,
uniform W4A4, static, the best RL seed and the best uniform split. Prompt: the first --prompt-tokens
tokens of WikiText-2 validation, batch 1; greedy generation of --new-tokens tokens; median of --runs.
Rows go to results/final_systems.jsonl (append-only) with the source run_id and the GPU.

Speed and memory are of the simulated quantization (weights rounded once but multiplied in FP16;
activations fake-quantized per token), so they are not a deployed 4-bit model's; see eval/systems.py.
storage_bytes is what a real format would store: 4-bit packed linears (memory.w4a4_weight_bytes), the
FP16 weight-channel exceptions, and every unquantized parameter (embeddings, norms, LM head) in FP16;
FP16 stores every parameter in FP16. Activation outliers are not storage: act_runtime_bytes records
the activation-exception budget charge from memory.py (one 512-token sequence, summed over every
linear), an accounting number, not measured runtime memory (only one linear's outliers exist at a time).
Resumable: a setup already measured with the same settings, GPU and torch in --out is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rlmpq import memory
from rlmpq.config import TINYLLAMA, LayerAlloc, QuantConfig
from rlmpq.results import RunRecord, log_result

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_hellaswag import SOURCES as SOURCE_NAMES  # noqa: E402
from run_hellaswag import load_rows, sources  # noqa: E402  same five setups and source rows


def exception_split(cfg: QuantConfig) -> tuple[float, float]:
    """(weight-channel exception bytes, activation-outlier runtime bytes) of a config, per memory.py."""
    w = sum(memory.layer_exception_bytes(cfg.model, LayerAlloc(a.weight_frac, 0.0)) for a in cfg.allocs)
    act = sum(memory.layer_exception_bytes(cfg.model, LayerAlloc(0.0, a.act_frac)) for a in cfg.allocs)
    return w, act


def storage_bytes(name: str, src: dict, total_params: int) -> float:
    unquantized = (total_params - TINYLLAMA.quantized_params) * memory.FP16_BYTES
    if name == "fp16":
        return total_params * memory.FP16_BYTES
    weight_exc, _ = exception_split(QuantConfig.from_dict(src["config"]))
    return memory.w4a4_weight_bytes(TINYLLAMA) + weight_exc + unquantized


def done(out_path: Path, settings: dict, env: dict) -> set[str]:
    """Source run_ids already measured with these settings on this GPU type and torch version."""
    if not out_path.exists():
        return set()
    rows = [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()]
    return {
        r["config"]["meta"]["source_run_id"]
        for r in rows
        if all(r["config"]["meta"]["systems"].get(k) == v for k, v in settings.items())
        and all(r["config"]["meta"].get(k) == env.get(k) for k in ("gpu", "torch"))
    }


def main(argv=None, ev=None, measure_fn=None, prompt_ids=None) -> list[RunRecord]:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/final_systems.jsonl")
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--only", nargs="*", choices=list(SOURCE_NAMES), help="measure only these setups")
    a = p.parse_args(argv)
    if ev is None:
        from rlmpq.evaluator import get_evaluator

        ev = get_evaluator("torch")
    if measure_fn is None:
        from rlmpq.eval.systems import measure as measure_fn
    if prompt_ids is None:
        import torch

        from rlmpq.eval.perplexity import load_token_ids

        ids = load_token_ids(ev.tok, "val")[: a.prompt_tokens]
        prompt_ids = torch.tensor([ids], device=ev.device)
    total_params = sum(t.numel() for t in ev.base.parameters())
    settings = {"prompt_tokens": a.prompt_tokens, "new_tokens": a.new_tokens, "runs": a.runs}
    skip = done(a.out, settings, ev.env)
    written = []
    for name, src in sources(load_rows()).items():
        if a.only and name not in a.only:
            continue
        if src["run_id"] in skip:
            print(f"skip {name}: already measured ({src['run_id']})")
            continue
        model = ev.base if name == "fp16" else ev.build(QuantConfig.from_dict(src["config"]))
        m = measure_fn(
            model, prompt_ids, new_tokens=a.new_tokens, runs=a.runs, pad_token_id=ev.tok.eos_token_id
        )
        config = dict(src["config"])
        config["meta"] = {
            "source_meta": src["config"].get("meta") or {},
            "setup": name,
            "source_run_id": src["run_id"],
            "source_method": src["method"],
            "systems": {**settings, **m},
            "storage_bytes": storage_bytes(name, src, total_params),
            "act_runtime_bytes": 0.0
            if name == "fp16"
            else exception_split(QuantConfig.from_dict(src["config"]))[1],
            "batch_size": 1,
            **ev.env,
        }
        rec = RunRecord(
            method=src["method"],
            evaluator="torch",
            budget_frac=0.0 if name in ("fp16", "uniform_w4a4") else 0.05,
            seed=src["seed"],
            split="systems",
            ppl=src["ppl"],  # the source row's WikiText-2 val perplexity, for reference
            exception_bytes=src["exception_bytes"],
            config=config,
            latency_ms=m["latency_ms"],
            tokens_per_s=m["tokens_per_s"],
            peak_mem_bytes=m.get("peak_mem_bytes"),  # this model's own tensors + extra during the runs
            is_final=True,
            notes=(
                f"{ev.env.get('gpu')}; simulated quantization; prompt {a.prompt_tokens} tokens, "
                f"{a.new_tokens} new tokens, median of {a.runs}; ppl copied from {src['run_id']}"
                + ("; 1 seed, best of 3 RL seeds by val ppl" if name == "rl_joint" else "")
            ),
        )
        log_result(rec, a.out)
        written.append(rec)
        print(
            f"{name:14s} first token {m['latency_ms']:.1f} ms  decode {m['tokens_per_s']:.1f} tok/s  "
            f"storage {config['meta']['storage_bytes'] / 2**30:.2f} GiB  {rec.run_id}"
        )
    return written


if __name__ == "__main__":
    main()
