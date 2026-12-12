"""A6: C4 calibration statistics for TinyLlama (channel scores, outlier evidence, SalienceStats).

Colab:  python scripts/run_calibration.py
Writes results/{calib_c4_index.json, channel_scores_tinyllama.npz, act_outliers_tinyllama.json,
salience_tinyllama.json}. Calibration windows are 128 x 512 C4 tokens drawn with a fixed seed from
the first 5000 streamed documents; the committed index plus the token hash make the data
reproducible without committing text. If an index exists, the freshly drawn ids must hash the
same (identical data for all three of us) unless --force.
"""

import argparse
import json
import time
from pathlib import Path

from rlmpq.calib.salience import (
    SEED,
    c4_calibration_batches,
    calibration_paths,
    collect,
    save_calibration,
)
from rlmpq.config import MODELS, get_model_spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tinyllama", help=f"model name or HF id ({', '.join(MODELS)})")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--force", action="store_true", help="overwrite results even if the data hash changed")
    p.add_argument(
        "--out-root",
        default=".",
        help="write results/ under this folder (e.g. calib_seed1 for a second calibration draw)",
    )
    a = p.parse_args()
    spec = get_model_spec(a.model)
    index_path, scores_path, _, salience_path = calibration_paths(spec)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    ids, meta = c4_calibration_batches(tok, seed=a.seed)
    print(f"calibration ids {ids.shape}, sha256 {meta['ids_sha256'][:16]}...")
    old = Path(a.out_root) / index_path
    if old.exists() and not a.force:
        committed = json.loads(old.read_text())["ids_sha256"]
        if committed != meta["ids_sha256"]:
            raise SystemExit(f"calibration data differs from the committed index ({committed[:16]}...)")
        print("matches the committed calibration index")

    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, torch_dtype=getattr(torch, spec.dtype)).to(
        a.device
    )
    t0 = time.time()
    block_linears = frozenset(lin.name for lin in spec.linears)
    result = collect(model, ids, a.batch_size, block_linears=block_linears)
    print(f"collected {len(result.channel_scores)} linears in {time.time() - t0:.1f}s")
    save_calibration(result, meta, root=a.out_root, spec=spec)
    s = result.stats
    print(f"saved {scores_path} and {salience_path} under {a.out_root} (source {s.source})")
    print("layer  weight-salience  act-salience")
    for i, (w, x) in enumerate(zip(s.weight, s.act, strict=True)):
        print(f"{i:5d}  {w:15.3f}  {x:12.3f}")


if __name__ == "__main__":
    main()
