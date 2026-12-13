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
        CTRL["rl/controller.py<br/>cache, streaming, top-k promotion"]
    end

    subgraph C["C: Evaluation and poster"]
        LOG[("results/runs.jsonl")] -. "committed rows" .-> FINAL
        FINAL[("results/final_*.jsonl")] --> FIG["scripts/make_figures.py"]
        LOG -. "rows with --exp-id" .-> STEP[("results/&lt;step&gt;.jsonl, registered in docs/EXPERIMENTS.md")]
        HS["eval/hellaswag.py"] --> LOG
        SYS["eval/systems.py<br/>latency, tokens/s, peak mem"] --> LOG
        FIG --> POSTER["poster/poster.tex -> PDF"]
        NUM["scripts/poster_numbers.py<br/>-> poster/numbers.tex"] --> POSTER
        PFIG["scripts/poster_figures.py<br/>-> poster/figures"] --> POSTER
        PNUM["scripts/paper_numbers.py<br/>-> paper/numbers.tex, paper/tables"] --> PAPER["paper/main.tex -> PDF"]
        NUM --> PAPER
        FIG -- "--paper" --> PAPER
    end

    TE -. implements .-> EVP
    ENV --> CFG
    STAT --> CFG
    RAND --> CFG
    CFG --> MEM
    CFG --> EVP
    EVP -->|"ppl, bytes, latency"| ENV
    PPO --> CTRL
    STAT --> CTRL
    RAND --> CTRL
    CTRL --> LOG
    CTRL -. "--write-final" .-> FINAL
```

## Pieces

| Piece | Owner | What it does | Status |
|---|---|---|---|
| `config.py` | all | Model specs (`TINYLLAMA`, `QWEN25_7B`, `MODELS` registry), `QuantConfig`, action grid, budgets | Done |
| `memory.py` | A | Bytes per allocation; the budget is enforced with these numbers | Done, decision A-2 open |
| `evaluator.py` | all | `Evaluator` protocol; `StubEvaluator` (synthetic); `get_evaluator`, which imports the real `eval/torch_evaluator.py` lazily | Done (A5) |
| `results.py` | C | `RunRecord` schema, `runs.jsonl` append/load, stub filter | Done |
| `joint_grid.py` | A, C | Joint-grid helpers shared by `run_joint_grid.py --table` and `make_figures.py`: `blocks` (rows grouped by environment and calibration draw), `grid_cells` (latest row per cell per split, via `results.latest_row`), byte re-costing at other contexts / shared inputs (`cost_bytes`), `best_feasible` / `best_cells` under a budget | Done |
| `quant/` | A | W4A4 fake quant, `QuantLinear`, FP16 weight-channel sidecar (+ `channels.py` selection), per-token FP16 activation outliers | A2, A3 and A4 done; `apply_config` (A5) builds a per-layer quantized copy of the cached FP16 model; `apply_uniform_quant` is the uniform special case |
| `calib/` | A | C4 calibration windows (recipe + hash committed, no text), per-channel AWQ-style scores, activation-outlier evidence, per-layer `SalienceStats` | A6 done; artifacts committed (`results/calib_c4_index.json`, `channel_scores_tinyllama.npz`, `salience_tinyllama.json`, `act_outliers_tinyllama.json`) |
| `eval/perplexity.py` | A | WikiText-2 ppl on val_subset (first 64 windows) / val / test; 512-token windows, token-weighted | Done (A1): FP16 rows in `results/final_fp16.jsonl`; val_subset size is provisional (A-4) |
| `eval/torch_evaluator.py` | A | `TorchEvaluator`: loads a `ModelSpec` (`TINYLLAMA` default, or `QWEN25_7B`) once (optional `offload_base=True` keeps FP16 weights in host RAM and quantizes each block linear directly onto CUDA so 7B+ fits in ~15-16 GB VRAM), `apply_config` per config from the cached FP16 model, model-scoped C4 AWQ-style channel scores, results cached by `cfg.key()` and split, byte check against `memory.py` (1%) and model-scoped token-hash check against `final_fp16.jsonl` on every evaluation; records GPU, library versions, batch size and model revision | A5 + B11 multi-model done; rows comparable only within one (GPU type, batch size) |
| `scripts/check_torch_evaluator.py` | A | Scores uniform W4A4, W4A4 + act 0.5% and AWQ 0.5% + act 0.5% through `TorchEvaluator`; requires the identical perplexity from the sweeps' build path in the same session (any GPU), and compares with the committed A2/A4 rows at 1e-4 relative on the rows' GPU type and batch size, at 2% in any other environment; prints seconds per evaluation | A5 done: on a T4 the three configs match their committed rows exactly and the two build paths are identical (follow-up run at `fb45d74`, val_subset) |
| `eval/hellaswag.py` | C | Zero-shot HellaSwag (acc_norm) of a model in memory via lm-eval-harness, so quantized models are scored with the same forward pass as perplexity | C2 |
| `scripts/run_hellaswag.py`, `notebooks/run_hellaswag_colab.ipynb` | C | Rebuilds FP16, uniform W4A4, static, best RL seed and the best uniform split from their committed rows and scores them; rows in `results/final_hellaswag.jsonl` with source run_id, GPU and timing; resumable | C2 |
| `eval/systems.py`, `scripts/run_systems.py` | C | Prefill latency, decode tokens/s and GPU memory (resident, peak, extra during the run) of a model in memory, median of N runs after warm-up; the runner rebuilds the same five setups as C2 and adds storage a real 4-bit format would need (memory.py), rows in `results/final_systems.jsonl`; speed and memory are of the simulated quantization | C3 |
| `rl/env.py` | B | Gymnasium env: 7-float layer-count-invariant state, 25 actions (or 9 in `anchored_fine`), reads `spec` from evaluator (22 blocks for TinyLlama, 28 for Qwen2.5-7B), AMC-style clipping, `action_masks()` (with cheapest-action reservation across remaining blocks), `mode` in `{joint, weight_only, act_only, anchored, anchored_fine}` (supports custom model-calibrated `anchor` + `fine_grid_around(anchor)` 3x3 fine grids), `ref_ppl`, `reward_scale`, `on_eval`, terminal reward (`latency_weight=0.0` default) | B1 + B10 + B11 done |
| `rl/train_ppo.py` | B | `MaskablePPO` training loop (`ppo_hyperparams` sized to `n_layers`, checkpoint/resume, `max_unique_evals`, `on_eval`) plus `rollout_policy` for 1-eval zero-shot checkpoint transfer across models | B4 + B11 done |
| `rl/controller.py` | B | `CachedEvaluator` (forwards `.spec`, disk JSONL cache keyed by `cfg.key()`, split, evaluator, env/calib signature; retry on transient errors) and `SearchController` (trial streaming, deduplicated `promote_top_k` on `val`, `record_final` with model-scoped duplicate `test` guard) | B5 + B11 done |
| `baselines/search.py` | B | `uniform_fill_search` (model-aware uniform splits off the action grid that fill the budget, best on `val_subset`); concave diminishing-returns `static_saliency` (model-aware); seeded `unique` `random_search` / `random_valid` and `random_policy_search` | B2, B3, B9.3, B11 done |
| `scripts/run_search.py` | B | CLI: `--model` (`tinyllama`, `qwen2.5-7b`), `--offload-base`, methods (`uniform_w4a4`, `static`, `rl_zero_shot`, `random`, `uniform_fill`, `rl_*`, `random_anchored*`), dynamic `--anchor-w/--anchor-a` and `--fine-w-grid/--fine-a-grid`, `--zero-shot-ckpt`, `--exp-id`, `--match-env`, wired through `SearchController` | B1-B5, B10, B11 done |
| `scripts/score_test.py` | B | CLI: `--run-id` of a committed final `val` row (git-tracked `results/*.jsonl` only) and `--exp-id`; resolves `ModelSpec` from the row, supports `--offload-base` and `--match-env`, checks model-scoped fp16 test tokens and duplicate-`test` guard across `results/` before evaluating | B9.2, B11 done |
| `scripts/run_b11_colab.py` | B | Resumable Colab A100/L4 orchestrator for B11 (`Qwen2.5-7B`): `--stage b11.1` (calibration, overlap check, 2x2 diagnostics, 2.5% and 5% `uniform_fill` sweeps), `--stage b11.2` (matched val search anchored on B11.1 `uniform_fill` pick, shared cache + PPO checkpoints), `--stage b11.3` (single-session held-out test via `score_test.py`) | B11 ready |
| `scripts/b9_table.py` | B | Renders the README's B9 results block (test and validation means, exceptions used, tuning cost, run_ids) from `results/B9.2.jsonl`, the committed validation rows each test row was selected from (`score_test.find_val_row`), `results/B8.*.jsonl` and the fp16 rows; `--write README.md` replaces the block, `--check` and `tests/test_readme_results.py` fail if it drifts | B9 |
| `scripts/b10_table.py` | B | Renders the README's B10 results block (uniform split, RL policy and random search on the finer grid: test and validation by seed, held-out intervals from `window_intervals.paired_gap`, the decision rule, quick-slice learning curves, quick-slice noise and rank correlation) from `results/B9.2`, `B9.3`, `B10.1` to `B10.4` and the B10.1 trial logs; `--write`/`--check` as for `b9_table.py` | B10 |
| `scripts/window_rescore.py` | B | Rescores a committed configuration (picked row or trial row) on full validation with `wikitext2_eval(..., keep_windows=True)`; must reproduce the source's score and calibration hash; never touches test; writes `results/<step>.jsonl` rows with `window_nll` | B10.4 |
| `scripts/window_intervals.py` | B | Paired block-bootstrap 95% intervals for perplexity gaps between `window_rescore.py` rows, on validation windows outside the quick slice; refuses duplicate, partial or mixed-environment rows | B10.4 |
| `scripts/demo_replay.py`, `scripts/demo_replay_template.html` | B | Builds `docs/demo/replay.html`, a self-contained layer-by-layer replay of committed allocations for TinyLlama (5%: uniform split, exact proxy allocation, RL v3 and random seeds 0-2) and Qwen2.5-7B (2.5%: uniform split, B11 RL and random seeds 0-2). Steps `AllocationEnv` (anchored_fine with each run's own grid, pace cap 1.5) through each allocation's choices for the policy's state and allowed options; adds each option's measured block error and the shadow-price score where a table exists (`results/B12.4_table.json`, TinyLlama only), and test, held-out and quick-slice numbers from committed rows. Evaluates nothing | Demo |
| `scripts/run_b6_colab.py` | B | Turnkey resumable Colab T4 runner coordinating `static` (`min_act_frac=0.0`), `rl_joint`, matched `random`, and optional `--ablations` with Option B `--min-act-frac` (default `0.005` for `rl_joint`, `random`, `rl_act_only`; `0.0` for `static`, `rl_weight_only`) via shared `eval_cache.jsonl`, `min_act_frac`-filtered resume, and PPO checkpoints, then running `make_figures.py` | Done (Option B ready for Colab T4 B6 run) |
| `scripts/run_baselines.py` | A | Baseline rows for `fp16`, `uniform_w4a4`, `uniform_w4a16`, `uniform_w16a4`; stopgap that bypasses `Evaluator`, fold into `TorchEvaluator` at A5 | A1 and A2 done |
| `scripts/check_ppl_reference.py` | A | Cross-checks the ppl harness against an independent HF implementation at 512 and 2048 (val only); rows in `results/final_fp16_sanity.jsonl` | Done (A1) |
| `scripts/run_weight_path.py` | A | A3 sweep: uniform `weight_frac` in every layer, protected channels by AWQ-style (A6) vs weight-norm score vs a seeded per-layer random control (`random_layer`; legacy shared-pattern `random` kept for the committed rows), at W4A16 and W4A4; each config built once, sharing the block linears; asserts sidecar bytes against `memory.py`; resumable; diagnostics only | A3 done; awq, act_only, wnorm, random and random_layer rows committed |
| `scripts/run_calibration.py` | A | A6: draws the 128 x 512 C4 windows (seed 0, first 5000 streamed docs), writes `results/{calib_c4_index.json, channel_scores_tinyllama.npz, act_outliers_tinyllama.json, salience_tinyllama.json}`; refuses if the data hash differs from the committed index | A6 done; artifacts committed (`results/calib_c4_index.json`, `channel_scores_tinyllama.npz`, `salience_tinyllama.json`, `act_outliers_tinyllama.json`) |
| `scripts/check_calibration_overlap.py` | A | Verbatim-overlap check: shared 32-token n-grams between the C4 calibration windows and WikiText val/test (measured: 0; the same text reformatted, e.g. WikiText's ` @-@ `, is not caught); plants a known overlap to prove the detector fires | Done (A6) |
| `scripts/run_act_path.py` | A | A4 sweep: uniform `act_frac` in every layer (per-token top-k by |x| vs a per-linear-seeded random control, plus the `scale_only`, `exact_only` and `static` mechanism controls) under w16a4, w4a4 and w4a4 + 0.5% AWQ weight protection; determinism check, byte check against `memory.py`, calibration-keyed resume; diagnostics only | A4 done: first 62 rows committed; per-layer random seeds and the three controls to run |
| `scripts/act_path_table.py` | A | Prints the A4 rows with perplexity, bytes at `REF_TOKENS` and longer contexts, budget fit and run_ids (torch-free); every quoted A4 number comes from it | A4 |
| `scripts/run_joint_grid.py` | A | A3 joint grid: uniform `(weight_frac, act_frac)` over `WEIGHT_FRAC_GRID` x `ACT_FRAC_GRID` through `TorchEvaluator` (A6 scores, top-k activations), plus weight fractions 0.0102-0.0108 at `act_frac` 0.01 as a noise floor; `--controls` scores weight-norm and seeded random channel selection at the two best cells; rows in `results/final_joint_grid.jsonl` carry the evaluator's environment and the resume key includes it; `--table` prints one block per environment: the grid, the weight trend per activation column, the budget fit re-costed at other contexts and with shared inputs, the controls, and a cross-check against the earlier sweeps' rows (torch-free); diagnostics only | A3 done: 103 rows (T4) in `results/final_joint_grid.jsonl`, 8 batch-size rows in `results/final_env_sensitivity.jsonl`; L4 rows for the GPU-type effect still to run |
| `scripts/make_figures.py` | C | Poster figures F1-F4: the joint grid only from `results/final_joint_grid.jsonl` (the table's source; the one environment + calibration-draw block with all cells on both splits, `--env` to choose), reference rows from `final_fp16` / `final_uniform_*` in the same environment, the random-channel control at F3's joint cell, and final `static`/`random`/`rl_*` rows from committed `results/final_<method>.jsonl` at the first budget (never `runs.jsonl`); latest row per configuration, cells chosen on val_subset and shown on val; prints every plotted number with its run_id; `--paper` writes the report variants to `paper/figures` (5% budget only, Random v2 in F3, F5 per-block allocations, no F1); refuses stub rows unless `--allow-stub`, and quantized rows from more than one (GPU type, batch size, torch version) or with no GPU recorded unless `--allow-mixed-env` | C4 done |
| `scripts/poster_numbers.py` | C | Writes `poster/numbers.tex`: every number on the poster as a LaTeX macro computed from named run_ids in `results/final_*.jsonl` (ppl, MiB, % change, seed mean and sd) and memory sizes from `memory.py`; refuses stub rows, unknown and duplicated run_ids; `--check` fails when the file is stale | C1 |
| `scripts/paper_numbers.py` | all | Writes `paper/numbers.tex` (every report number the poster lacks, as a macro commented with its run_ids) and `paper/tables/joint_grid.tex` from `results/final_*.jsonl` plus step files `results/<step>.jsonl` (and `<step>_windows.jsonl`) that have a heading in `docs/EXPERIMENTS.md`; reuses `poster_numbers.py`'s refusals and `window_intervals.paired_gap` for held-out intervals, checks that each group of test rows (TinyLlama T4, Qwen2.5-7B L4) shares one software environment and that B12.1's rescorings reproduce the rows they rescore, refuses macro names that clash with the poster's, checks matched evaluation counts; `--check` fails when either file is stale | Report |
| `scripts/poster_figures.py` | C | The poster's HellaSwag chart (`poster/figures/hellaswag.pdf`) from the committed C2 rows, the same run_ids `poster_numbers.py` cites; the other poster figures come from `make_figures.py` and `poster/figures/*.tex` | C1, C2 |

## Data splits

| Data | Used for | Never used for |
|---|---|---|
| C4, 128 x 512 tokens, fixed seed | Calibration, salience | Any reported metric |
| WikiText-2 val subset (first 64 val windows) | RL reward, baseline selection | Final numbers |
| WikiText-2 full val | Reporting the selected config of each method (labelled "val"; not fully held out, since the val subset is part of it) | Search, selection |
| WikiText-2 test | Final selected configs, once each | Search, tuning |
| HellaSwag | FP16, W4A4, static, final joint RL | Search |
