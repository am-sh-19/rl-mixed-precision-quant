"""Systems metrics (owner: C, task C3): time to first token, decode speed, GPU memory.

Measured on a Tesla T4 for every setup. Quantization is simulated: weights are rounded to 4 bits
once at construction but stored and multiplied in FP16 (a dense F.linear), and activations are
fake-quantized per token on every forward, with top-k outlier selection. So every quantized setup
does the FP16 matmul plus extra activation work: compare speed only among quantized setups (the cost
of the exceptions relative to uniform W4A4 within the simulation), never against FP16 as a speedup or
slowdown. A real 4-bit kernel was not measured.
"""

from __future__ import annotations

import gc
import statistics
import time


def model_bytes(model) -> int:
    """Bytes of the tensors this model owns (parameters and buffers, unique storages)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.untyped_storage().nbytes()
    return total


def measure(
    model, input_ids, new_tokens: int = 128, runs: int = 10, warmup: int = 2, pad_token_id=None
) -> dict:
    """Median over `runs` (after `warmup`), batch 1, greedy decoding:
    - latency_ms: generate exactly 1 token from `input_ids` (prefill + first token, time to first token);
    - tokens_per_s: (new_tokens - 1) / (generate new_tokens - generate 1 token), the decode steps alone.
    Memory: model_bytes (this model's own tensors) plus runtime_extra_bytes (peak during the runs minus
    what was allocated before them) gives peak_mem_bytes, independent of other models on the device."""
    import torch

    dev = input_ids.device
    cuda = dev.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    def gen(n):
        return model.generate(
            input_ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=pad_token_id
        )

    if cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        before = torch.cuda.memory_allocated(dev)
    first, full = [], []
    with torch.inference_mode():
        for i in range(warmup + runs):
            sync()
            t0 = time.perf_counter()
            gen(1)
            sync()
            t1 = time.perf_counter()
            out = gen(new_tokens)
            sync()
            t2 = time.perf_counter()
            if i >= warmup:
                first.append(t1 - t0)
                full.append(t2 - t1)
    n_new = out.shape[1] - input_ids.shape[1]
    g1, g = statistics.median(first), statistics.median(full)
    q1 = statistics.quantiles(first, n=4) if len(first) > 1 else [g1, g1, g1]
    res = {
        "prompt_tokens": int(input_ids.shape[1]),
        "new_tokens": int(n_new),
        "runs": runs,
        "latency_ms": 1000 * g1,
        "tokens_per_s": (n_new - 1) / max(g - g1, 1e-9),
        "generate_ms": 1000 * g,
        "latency_ms_iqr": [1000 * q1[0], 1000 * q1[2]],  # spread over the runs, not only the median
        "model_bytes": model_bytes(model),
    }
    if cuda:
        extra = torch.cuda.max_memory_allocated(dev) - before
        res |= {"runtime_extra_bytes": extra, "peak_mem_bytes": res["model_bytes"] + extra}
    return res
