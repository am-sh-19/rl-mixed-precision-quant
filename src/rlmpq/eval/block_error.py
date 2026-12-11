"""Per-block output error of a quantized model against its FP16 base (B12 proxy reward).

For each decoder block l, err[l] = sum of squared differences between the quantized and FP16 block outputs,
divided by the sum of squares of the FP16 output, over all calibration tokens. Two variants:
  * propagated: the quantized model runs as is, so block l sees the output of the quantized blocks before
    it and errors compound;
  * separable: block l of the quantized model is fed the FP16 input of block l, so err[l] depends only on
    block l's own allocation.
torch is imported lazily so the module imports without it.
"""

from __future__ import annotations

import numpy as np


def _decoder_layers(model):
    return model.model.layers


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def block_errors(base, quant, ids: np.ndarray, batch_size: int = 8) -> dict[str, np.ndarray]:
    """{"propagated": err[n_layers], "separable": err[n_layers]} on token ids [n_seqs, seq_len]."""
    import torch

    f_layers, q_layers = _decoder_layers(base), _decoder_layers(quant)
    if len(f_layers) != len(q_layers):
        raise ValueError("base and quantized model have different numbers of blocks")
    n = len(f_layers)
    sq = {v: np.zeros(n) for v in ("propagated", "separable")}
    ref = np.zeros(n)
    device = next(base.parameters()).device
    f_in: list = [None] * n
    f_out: list = [None] * n
    q_out: list = [None] * n

    def save_in(store, i):
        def hook(mod, args, kwargs):
            store[i] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

        return hook

    def save_out(store, i):
        def hook(mod, args, kwargs, out):
            store[i] = _hidden(out)

        return hook

    def feed_fp16_input(i):
        def hook(mod, args, kwargs):
            if "hidden_states" in kwargs:
                return args, {**kwargs, "hidden_states": f_in[i]}
            return (f_in[i], *args[1:]), kwargs

        return hook

    handles = [
        layer.register_forward_pre_hook(save_in(f_in, i), with_kwargs=True)
        for i, layer in enumerate(f_layers)
    ]
    handles += [
        layer.register_forward_hook(save_out(f_out, i), with_kwargs=True) for i, layer in enumerate(f_layers)
    ]
    handles += [
        layer.register_forward_hook(save_out(q_out, i), with_kwargs=True) for i, layer in enumerate(q_layers)
    ]
    base.eval()
    quant.eval()
    try:
        with torch.no_grad():
            for b in range(0, len(ids), batch_size):
                x = torch.as_tensor(np.asarray(ids[b : b + batch_size]), dtype=torch.long, device=device)
                base(x, use_cache=False)
                for i in range(n):
                    ref[i] += f_out[i].float().pow(2).sum().item()
                quant(x, use_cache=False)
                for i in range(n):
                    sq["propagated"][i] += (q_out[i].float() - f_out[i].float()).pow(2).sum().item()
                feed = [
                    layer.register_forward_pre_hook(feed_fp16_input(i), with_kwargs=True)
                    for i, layer in enumerate(q_layers)
                ]
                try:
                    quant(x, use_cache=False)
                finally:
                    for h in feed:
                        h.remove()
                for i in range(n):
                    sq["separable"][i] += (q_out[i].float() - f_out[i].float()).pow(2).sum().item()
    finally:
        for h in handles:
            h.remove()
    return {v: sq[v] / ref for v in sq}
