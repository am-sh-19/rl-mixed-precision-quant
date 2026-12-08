"""Verbatim-overlap check: do the C4 calibration windows share any 32-token run with the WikiText eval splits?

python scripts/check_calibration_overlap.py     # needs network (C4 is streamed) and the TinyLlama tokenizer
Exits non-zero if any 32-token n-gram is shared with the WikiText validation or test token stream.
A planted overlap (a WikiText slice) must be detected, so a zero result means something.
It finds verbatim token overlap only: WikiText's raw formatting (` @-@ `, spaces before punctuation)
tokenizes differently from the same Wikipedia text in C4, so a reformatted copy is not caught. Report
"no verbatim overlap", not "decontaminated".
"""

import argparse
import json
import sys

import numpy as np

from rlmpq.calib.salience import c4_calibration_batches, calibration_paths
from rlmpq.config import MODELS, get_model_spec
from rlmpq.eval.perplexity import load_token_ids

N = 32


def grams(a) -> set[bytes]:
    a = np.ascontiguousarray(a, dtype=np.int32)
    return {a[i : i + N].tobytes() for i in range(len(a) - N + 1)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="tinyllama", help=f"model name or HF id ({', '.join(MODELS)})")
    a = p.parse_args()
    spec = get_model_spec(a.model)
    index_path, _, _, _ = calibration_paths(spec)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    ids, meta = c4_calibration_batches(tok)
    committed = json.load(open(index_path))["ids_sha256"]
    if meta["ids_sha256"] != committed:
        print(f"calibration ids differ from the committed index ({committed[:16]}...)")
        return 2
    calib = set().union(*(grams(row) for row in ids))
    print(f"calibration: {len(ids)} windows, {len(calib)} distinct {N}-grams")
    shared_total = 0
    for split in ("val", "test"):
        stream = np.asarray(load_token_ids(tok, split), dtype=np.int32)
        shared = len(calib & grams(stream))
        shared_total += shared
        print(f"WikiText {split}: {len(stream)} tokens, shared {N}-grams with calibration: {shared}")
    stream = np.asarray(load_token_ids(tok, "val"), dtype=np.int32)
    planted = len(grams(stream[1000:1100]) & grams(stream))
    assert planted == 100 - N + 1, planted  # the detector finds a known overlap
    print("detector sanity: planted 100-token overlap found")
    return 1 if shared_total else 0


if __name__ == "__main__":
    sys.exit(main())
