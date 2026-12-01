"""Systems metrics (owner: C, task C3): prefill latency, decode speed, GPU memory, storage.

Measured on a Tesla T4 for every setup. Quantization is simulated (weights stay FP16 and are rounded
in the forward pass), so measured speed and memory describe the simulation, not a deployed 4-bit
model; `storage_bytes` gives what a real 4-bit format would store, from the budget accounting.
"""

from __future__ import annotations

import statistics
import time


def measure(
    model, input_ids, new_tokens: int = 128, runs: int = 10, warmup: int = 2, pad_token_id=None
) -> dict:
    """Median over `runs` (after `warmup`) of: prefill time for `input_ids` (batch 1), and greedy
    generation of exactly `new_tokens` tokens. GPU memory: allocated before the runs (every model
    resident on the device, not only this one) and the extra peak during them."""
    import torch

    dev = input_ids.device
    cuda = dev.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        resident = torch.cuda.memory_allocated(dev)
    prefill, generate = [], []
    with torch.inference_mode():
        for i in range(warmup + runs):
            sync()
            t0 = time.perf_counter()
            model(input_ids, use_cache=True)
            sync()
            t1 = time.perf_counter()
            out = model.generate(
                input_ids,
                max_new_tokens=new_tokens,
                min_new_tokens=new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
            sync()
            t2 = time.perf_counter()
            if i >= warmup:
                prefill.append(t1 - t0)
                generate.append(t2 - t1)
    n_new = out.shape[1] - input_ids.shape[1]
    p, g = statistics.median(prefill), statistics.median(generate)
    res = {
        "prompt_tokens": int(input_ids.shape[1]),
        "new_tokens": int(n_new),
        "runs": runs,
        "latency_ms": 1000 * p,  # prefill of the prompt (time to first token)
        "tokens_per_s": n_new / max(g - p, 1e-9),  # decode speed, generation time minus its prefill
        "generate_ms": 1000 * g,
    }
    if cuda:
        peak = torch.cuda.max_memory_allocated(dev)
        res |= {"resident_bytes": resident, "peak_bytes": peak, "runtime_extra_bytes": peak - resident}
    return res
