"""The real evaluator (owner: A, task A5): TinyLlama with a QuantConfig applied, scored on WikiText-2.

Loads the FP16 model once and builds every config from it (`apply_config` copies, never mutates), so a
config never sees an already-quantized model. Results are cached by `cfg.key()`; the last built model is
kept so scoring one config on two splits quantizes once. Weight protection uses the A6 AWQ-style channel
scores (128 x 512 C4 calibration tokens); the activation path needs none.

Every evaluation checks, before returning, that the bytes the built model actually stores (FP16 weight
sidecar + int32 indices + the per-token outlier tensors of a REF_TOKENS-token probe) match
`memory.exception_bytes(cfg)` within 1% (AGENTS.md sanity check), and that the scored tokens are the
fp16 row's (token hash) when `results/final_fp16.jsonl` has one for the split. torch is imported here,
so `evaluator.get_evaluator("torch")` imports this module lazily (CI without torch never loads it).
"""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..calib.salience import INDEX_PATH, SALIENCE_PATH, SCORES_PATH, load_channel_scores
from ..config import TINYLLAMA, QuantConfig
from ..evaluator import SPLITS, EvalResult, SalienceStats
from ..memory import REF_TOKENS, exception_bytes
from ..quant.apply import apply_config
from ..quant.channels import table_scores
from ..quant.qlinear import QuantLinear
from .perplexity import SEQ_LEN, load_token_ids, wikitext2_eval
from .provenance import assert_same_tokens, fp16_reference


def stored_exception_bytes(model: torch.nn.Module) -> int:
    """Bytes of FP16 exception storage a built model really holds, for a REF_TOKENS-token probe."""
    return sum(
        m.exception_bytes() + m.activation_exception_bytes(REF_TOKENS)
        for m in model.modules()
        if isinstance(m, QuantLinear)
    )


class TorchEvaluator:
    name = "torch"

    def __init__(
        self,
        device: str = "cuda",
        salience_path: str = SALIENCE_PATH,
        scores_path: str = SCORES_PATH,
        batch_size: int = 8,
    ):
        self.device, self.batch_size, self.salience_path = device, batch_size, salience_path
        self.tok = AutoTokenizer.from_pretrained(TINYLLAMA.hf_id)
        self.base = AutoModelForCausalLM.from_pretrained(TINYLLAMA.hf_id, torch_dtype=torch.float16)
        self.base = self.base.to(device).eval()
        self.scores_fn = table_scores(load_channel_scores(scores_path))
        # which calibration draw produced the scores: written next to the scores by run_calibration.py
        index = Path(scores_path).with_name(Path(INDEX_PATH).name)
        self.calibration_sha = json.loads(index.read_text())["ids_sha256"] if index.exists() else None
        self._cache: dict[tuple[str, str], EvalResult] = {}
        self._last: tuple[str, torch.nn.Module] | None = None
        self._refs = {s: fp16_reference(s) for s in SPLITS}  # token-hash check on every split, test too
        for split in SPLITS:
            if split != "test":  # tokenize once, outside every evaluation (test only when first asked)
                load_token_ids(self.tok, split)

    def salience(self) -> SalienceStats:
        return SalienceStats.load(self.salience_path)

    def _model_for(self, cfg: QuantConfig) -> torch.nn.Module:
        key = cfg.key()
        if self._last is None or self._last[0] != key:
            self._last = None  # free the previous model before building the next
            self._last = (key, apply_config(self.base, cfg, self.scores_fn))
        return self._last[1]

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        cache_key = (cfg.key(), split)
        if cache_key in self._cache:
            return self._cache[cache_key]
        model = self._model_for(cfg)
        expected = exception_bytes(cfg)
        stored = stored_exception_bytes(model)
        if abs(stored - expected) > 0.01 * max(expected, 1):
            raise AssertionError(f"stored exception bytes {stored} != memory.py {expected} for {cfg.key()}")
        res = wikitext2_eval(model, self.tok, split, SEQ_LEN, self.batch_size)
        if self._refs.get(split) is not None:
            assert_same_tokens(self._refs[split], res, split)
        out = EvalResult(
            ppl=res.ppl,
            exception_bytes=expected,
            extra={
                "split": split,
                "cfg_key": cfg.key(),
                "n_windows": res.n_windows,
                "token_sha256": res.token_sha256,
                "calibration_ids_sha256": self.calibration_sha,
            },
        )
        self._cache[cache_key] = out
        return out
