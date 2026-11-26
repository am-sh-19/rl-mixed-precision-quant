"""Zero-shot HellaSwag (owner: C, task C2) via lm-evaluation-harness.

Run only for FP16, uniform W4A4, static, and final joint-RL configs (proposal sec. 3).
"""


def hellaswag_acc(model, tokenizer, limit: int | None = None) -> float:
    raise NotImplementedError("C2: lm_eval.simple_evaluate with an HFLM wrapping the in-memory model")
