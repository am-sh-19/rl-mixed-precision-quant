"""Systems metrics (owner: C, task C3): fixed-prompt latency, tokens/s, peak memory, storage.

Measure on the same Colab GPU type for every method; record the GPU name in RunRecord.notes.
Warm up, then median of N runs. torch.cuda.max_memory_allocated for peak memory.
"""


def measure(model, tokenizer, prompt: str, new_tokens: int = 128, runs: int = 10) -> dict:
    raise NotImplementedError("C3: return {latency_ms, tokens_per_s, peak_mem_bytes}")
