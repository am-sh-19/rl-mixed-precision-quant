"""Zero-shot HellaSwag (owner: C, task C2) via lm-evaluation-harness.

Scores a model already in memory (FP16 or a quantized model from `TorchEvaluator.build`), so the
quantized forward pass is exactly the one the perplexity numbers used. HellaSwag validation split,
10,042 questions with 4 endings each; `limit` takes the first `limit` questions, the same ones for
every model. Run for FP16, uniform W4A4, static, the best RL seed and the best uniform split
(proposal sec. 3, plus the split that won on perplexity).
"""

from __future__ import annotations

N_QUESTIONS = 10042  # HellaSwag validation split


def hellaswag(model, tokenizer, limit: int | None = None, batch_size: int = 16) -> dict:
    """Zero-shot accuracy. Returns acc_norm (length-normalised, the number usually reported for
    HellaSwag), acc, their standard errors, and the number of questions scored."""
    import lm_eval
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    out = simple_evaluate(model=lm, tasks=["hellaswag"], num_fewshot=0, limit=limit, log_samples=False)
    r = out["results"]["hellaswag"]
    n = (out.get("n-samples") or {}).get("hellaswag", {}).get("effective")
    return {
        "acc_norm": r["acc_norm,none"],
        "acc_norm_stderr": r["acc_norm_stderr,none"],
        "acc": r["acc,none"],
        "acc_stderr": r["acc_stderr,none"],
        "n_questions": n if n is not None else (limit if limit is not None else N_QUESTIONS),
        "lm_eval": getattr(lm_eval, "__version__", None),
        "task_version": (out.get("versions") or {}).get("hellaswag"),
    }
