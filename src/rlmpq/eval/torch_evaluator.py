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

A quantized model's perplexity is deterministic on one GPU type at one batch size, but differs between GPU
types and between batch sizes. So `EvalResult.extra` records the GPU, library versions, batch size and model
revision next to the token and calibration hashes; compare only rows that agree on them
(`provenance.assert_one_environment`).
"""

import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..calib.salience import calibration_paths, load_channel_scores
from ..config import TINYLLAMA, ModelSpec, QuantConfig
from ..evaluator import SPLITS, EvalResult, SalienceStats
from ..memory import REF_TOKENS, exception_bytes
from ..quant.apply import apply_config
from ..quant.channels import table_scores
from ..quant.qlinear import QuantLinear
from .perplexity import SEQ_LEN, load_token_ids, wikitext2_eval
from .provenance import (
    assert_same_tokens,
    bos_policy_for,
    environment,
    eval_meta,
    fp16_reference,
    model_revision,
)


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
        salience_path: str | None = None,
        scores_path: str | None = None,
        batch_size: int = 8,
        model: ModelSpec = TINYLLAMA,
        offload_base: bool = False,
    ):
        default_index, default_scores, _, default_salience = calibration_paths(model)
        salience_path = salience_path or default_salience
        scores_path = scores_path or default_scores
        self.spec = model
        self.device, self.batch_size, self.salience_path = device, batch_size, salience_path
        self.offload_base = bool(offload_base)
        self.tok = AutoTokenizer.from_pretrained(model.hf_id)
        torch_dtype = getattr(torch, model.dtype)
        self.base = AutoModelForCausalLM.from_pretrained(model.hf_id, torch_dtype=torch_dtype)
        # When offload_base=True (e.g. 7B+ models on L4/A100), keep the base weights in host RAM
        # and quantize each config directly onto `device` so only one copy lives in GPU VRAM.
        self.base = self.base.eval() if self.offload_base else self.base.to(device).eval()
        gpu = torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else device
        self.env = {**environment(), "gpu": gpu, "model_revision": model_revision(model.hf_id)}
        self.bos_policy = bos_policy_for(self.tok)
        self.scores_fn = table_scores(load_channel_scores(scores_path))
        # which calibration draw produced the scores: written next to the scores by run_calibration.py
        index = Path(scores_path).with_name(Path(default_index).name)
        self.calibration_sha = json.loads(index.read_text())["ids_sha256"] if index.exists() else None
        self._cache: dict[tuple[str, str], EvalResult] = {}
        self._last: tuple[str, torch.nn.Module] | None = None
        self._refs = {s: fp16_reference(s, model_id=model.hf_id) for s in SPLITS}
        for split in SPLITS:
            if split != "test":  # tokenize once, outside every evaluation (test only when first asked)
                load_token_ids(self.tok, split)

    def use_scores(self, scores_fn) -> None:
        """Choose protected weight channels with another `scores_fn(weight, key)` from now on (controls).

        Cached results and the last built model are dropped: `cfg.key()` does not say how channels were
        chosen, so results under two score functions must never share the cache."""
        self.scores_fn = scores_fn
        self._cache.clear()
        self._last = None

    def salience(self) -> SalienceStats:
        return SalienceStats.load(self.salience_path)

    def build(self, cfg: QuantConfig) -> torch.nn.Module:
        """The quantized model for `cfg`, on the evaluator's device, in eval mode (tokenizer: `self.tok`).

        For measurements that need the model itself: HellaSwag (C2), latency, tokens/s and peak memory (C3).
        Built from the cached FP16 model with the A6 scores, exactly as `evaluate` scores it. The evaluator
        keeps only the last model it built: the next `build` or `evaluate` of another config frees this one,
        so finish with it first and do not modify it."""
        key = cfg.key()
        if self._last is None or self._last[0] != key:
            self._last = None  # free the previous model before building the next
            if self.offload_base and self.device.startswith("cuda"):
                gc.collect()
                torch.cuda.empty_cache()
            target = self.device if self.offload_base else None
            self._last = (key, apply_config(self.base, cfg, self.scores_fn, target_device=target))
        return self._last[1]

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        cache_key = (cfg.key(), split)
        if cache_key in self._cache:
            return self._cache[cache_key]
        model = self.build(cfg)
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
                "calibration_ids_sha256": self.calibration_sha,
                # protocol, token counts and hash, GPU, library versions, batch size, model revision
                **eval_meta(
                    res,
                    self.batch_size,
                    self.env,
                    dtype=self.spec.dtype,
                    bos_policy=self.bos_policy,
                ),
            },
        )
        self._cache[cache_key] = out
        return out
