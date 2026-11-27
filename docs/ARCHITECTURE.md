# Architecture

Follows one search run from calibration to the poster. Update this file in the same PR as any change to a module, data flow or interface.

```mermaid
flowchart LR
    subgraph A["A: Quantization engine"]
        C4["C4 calibration<br/>128 x 512 tokens"] --> SAL["calib/salience.py<br/>per-channel + per-layer salience"]
        HF["TinyLlama 1.1B FP16"] --> APPLY["quant/apply.py<br/>QuantLinear per block"]
        SAL --> APPLY
        APPLY --> PPL["eval/perplexity.py<br/>WikiText-2"]
        PPL --> TE["TorchEvaluator"]
    end

    subgraph CONTRACT["Contract (all three review changes)"]
        CFG["config.py<br/>QuantConfig: 22 x (weight_frac, act_frac)"]
        MEM["memory.py<br/>exception bytes, feasibility"]
        EVP["evaluator.py<br/>Evaluator protocol, StubEvaluator"]
    end

    subgraph B["B: Search"]
        ENV["rl/env.py<br/>visit blocks 1..22, mask infeasible"] --> PPO["rl/train_ppo.py<br/>MaskablePPO"]
        STAT["baselines: static saliency"]
        RAND["baselines: random valid"]
    end

    subgraph C["C: Evaluation and poster"]
        LOG[("results/runs.jsonl")] --> FIG["scripts/make_figures.py"]
        HS["eval/hellaswag.py"] --> LOG
        SYS["eval/systems.py<br/>latency, tokens/s, peak mem"] --> LOG
        FIG --> POSTER["poster/poster.tex -> PDF"]
    end

    TE -. implements .-> EVP
    ENV --> CFG
    STAT --> CFG
    RAND --> CFG
    CFG --> MEM
    CFG --> EVP
    EVP -->|"ppl, bytes, latency"| ENV
    ENV --> LOG
    STAT --> LOG
    RAND --> LOG
```

## Pieces

| Piece | Owner | What it does | Status |
|---|---|---|---|
| `config.py` | all | Model shape, `QuantConfig`, action grid, budgets | Done |
| `memory.py` | A | Bytes per allocation; the budget is enforced with these numbers | Done, decision A-2 open |
| `evaluator.py` | all | `Evaluator` protocol; `StubEvaluator` (synthetic); `TorchEvaluator` (real) | Stub done, real is A5 |
| `results.py` | C | `RunRecord` schema, `runs.jsonl` append/load, stub filter | Done |
| `quant/` | A | W4A4 fake quant (`fake_quant.py`, round-to-nearest) and `QuantLinear` base path + `apply_uniform_quant` (W4A4 plus W4A16 / W16A4 diagnostics): done (A2). FP16 weight-channel sidecar (A3), FP16 activation-outlier residual (A4), `apply_config` (A5): stubs | A2 done, A3-A5 stubs |
| `calib/` | A | C4 calibration batches, salience statistics | Stubs |
| `eval/perplexity.py` | A | WikiText-2 ppl on val_subset (first 64 windows) / val / test; 512-token windows, token-weighted | Done (A1): FP16 rows in `results/final_fp16.jsonl`; val_subset size is provisional (A-4) |
| `eval/hellaswag.py`, `eval/systems.py` | C | HellaSwag, latency, tokens/s, peak memory | Stubs |
| `rl/env.py` | B | Gymnasium env: 7-float state, 25 actions, AMC-style clipping, reward at block 22 | Done (on stub) |
| `rl/train_ppo.py` | B | MaskablePPO training and logging | Stub |
| `baselines/search.py` | B | Greedy static saliency; random valid search | Done (on stub) |
| `scripts/run_search.py` | B | CLI: one method, one budget, logs every config | Done except `rl_joint` |
| `scripts/run_baselines.py` | A | `--method fp16` (A1) and `--method uniform_w4a4` (A2, plus diagnostics `uniform_w4a16` and `uniform_w16a4`) WikiText-2 rows with env, token hash, window counts; test-once guard; uniform_w4a4 must score the same tokens as the fp16 rows; stopgap that bypasses `Evaluator`, fold into `TorchEvaluator` at A5 | A1 done; A2 code done, Colab run pending |
| `scripts/check_ppl_reference.py` | A | Cross-checks the ppl harness against an independent HF implementation at 512 and 2048 (val only); rows in `results/final_fp16_sanity.jsonl` | Done (A1) |
| `scripts/make_figures.py` | C | Figures from `runs.jsonl`; refuses stub rows unless `--allow-stub` | Pareto done, dot plot is C4 |

## Data splits

| Data | Used for | Never used for |
|---|---|---|
| C4, 128 x 512 tokens, fixed seed | Calibration, salience | Any reported metric |
| WikiText-2 val subset | RL reward, baseline selection | Final numbers |
| WikiText-2 full val | Promoting top configs | Final numbers |
| WikiText-2 test | Final selected configs, once each | Search, tuning |
| HellaSwag | FP16, W4A4, static, final joint RL | Search |
