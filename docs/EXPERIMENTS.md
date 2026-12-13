# Experiment registry

Every experiment has a numbered ID. This file is the only place that says what an ID means.

## ID format

| Level | Format | Example |
|---|---|---|
| Task | workstream letter and number, as in `docs/WORKSTREAMS.md` | `B8` |
| Step: one round of experiments | `<task>.<n>` | `B8.3` |
| Run: one search with one seed | `<step>-<nn>` | `B8.3-01` |

- A step's rows live in `results/<step>.jsonl`, for example `results/B8.3.jsonl`. A run's per-trial log is `results/<run>.trials.jsonl`.
- Start a run with `scripts/run_search.py --exp-id <run>`. The ID is stored in the row's `config.meta.exp_id`. With `--write-final`, the row goes to the step file.
- The Colab session, the run folder and `--notes` use the run ID.
- Results are never typed here. Each run lists its `run_id`; the numbers come from the step file.
- A run that died before writing a result keeps its ID and is marked lost. IDs are never reused.
- Rows recorded before this scheme keep their original `notes`, whose keyword tags (`t-lr1e3`, `r2-pace2`) predate IDs. Their `exp_id` was added later, marked by `annotated` in the row's settings.
- Settings are compared across runs on `best_val_subset_ppl`, the quick-subset perplexity of the run's own pick. Never compare them on `val` or `test`, which are the reported splits.
- The test split is scored once per method, budget and seed, checked across every file in `results/`. A new step does not allow a second test score.

## B8: RL v2 tuning

**Plan:** the B8 row in `docs/WORKSTREAMS.md`.

**RL v2 defaults.** Each run below lists only its changes from these:

- method `rl_anchored`, 5% budget, 0.5% minimum activation exceptions per block;
- 1 notch (`--notches`): each block moves at most one grid step from the uniform split;
- pace cap 2 (`--pace-cap`): no block may spend more than 2x an even share of the budget still left;
- PPO learning rate 5e-4, entropy bonus 0.01, 2 trials per policy update, 6 epochs per update;
- 300 episodes, validation split, T4 GPU, batch size 8. Episodes can repeat a configuration, so each row's `n_configs_evaluated` (distinct configurations) can be below 300; random search always evaluates 300 distinct ones.

The default run itself is `bac11966` in `results/final_rl_anchored.jsonl`. Its random-search control (seed 0) is `18926d15` in `results/final_random_anchored.jsonl`.

### B8.1: one setting changed at a time (seed 0)

| Run | Change from defaults | Seed | run_id | Status |
|---|---|---|---|---|
| B8.1-01 | learning rate 1e-3 | 0 | `873e5104` | done |
| B8.1-02 | entropy bonus 0.05 | 0 | `a8c6e6b7` | done |
| B8.1-03 | pace cap 3 | 0 | `1c0b5d94` | done |
| B8.1-04 | pace cap 1.5 | 0 | `a730d399` | done |
| B8.1-05 | 4 trials per policy update | 0 | `d55e185c` | done |
| B8.1-06 | entropy bonus 0 | 0 | `4dbd1a21` | done |
| B8.1-07 | learning rate 3e-4 | 0 | none | lost: Colab session ended mid-run |

### B8.2: seed checks

| Run | Change from defaults | Seed | run_id | Status |
|---|---|---|---|---|
| B8.2-01 | learning rate 1e-3 | 1 | `3a819b7c` | done |
| B8.2-02 | random search (`random_anchored`) | 1 | `f001b15f` | done |
| B8.2-03 | random search (`random_anchored`) | 2 | `5d1085cf` | done |
| B8.2-04 | learning rate 1e-3 | 2 | none | lost: Colab session ended mid-run |

### B8.3: two notches

| Run | Change from defaults | Seed | run_id | Status |
|---|---|---|---|---|
| B8.3-01 | 2 notches | 0 | `23958343` | done; its pick stays within one notch in every block |
| B8.3-02 | 2 notches, pace cap 1.5 | 0 | `1edfc75f` | done |

Trial logs were lost in a scratch-folder cleanup for B8.1-01, B8.1-02, B8.1-03, B8.2-02 and B8.2-03, so those rows have no `best_val_subset_ppl`. The lost runs B8.1-07 and B8.2-04 keep their partial trial logs.

## Frozen settings (decided 2026-12-07)

RL v2 defaults with **pace cap 1.5**: 1 notch, learning rate 5e-4, entropy bonus 0.01, 2 episodes per policy update, 6 epochs per update. This is the setting of B8.1-04 (`a730d399`). These settings do not change again; later steps only add seeds, controls and the test split.

- Chosen from the 9 RL settings in B8 on `best_val_subset_ppl`, where B8.1-04 ranks first among the runs whose trial log survives. It also ranks first on `val`, which was used only as a cross-check.
- Two notches were not adopted: neither two-notch run beat one notch, and their picks barely used the wider space.
- Every B8 setting has 1 seed, and the margin is about the size of the seed-to-seed spread. Report the frozen result as "chosen from 9 settings on the quick subset", next to the untuned RL v2 default.
- Matched evaluation counts: RL runs use `--max-unique-evals 300` (with up to 400 episodes), so RL and random search each evaluate 300 distinct configurations. B8.1-04 already evaluated 300.

## B9: frozen settings, seeds and controls

### B9.1: seeds and matched random search (validation split)

Random search uses pace cap 1.5 too, because the pace cap also limits which configurations random search can draw. The B8.2 random runs used pace cap 2.

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B9.1-01 | RL, frozen settings | 1 | `3afcf537` | done |
| B9.1-02 | RL, frozen settings | 2 | none | lost: Colab session ended at episode 62; rerun as B9.1-06; its partial trial log is kept |
| B9.1-03 | random search (`random_anchored`), pace cap 1.5 | 0 | `db817968` | done |
| B9.1-04 | random search (`random_anchored`), pace cap 1.5 | 1 | `50b88070` | done |
| B9.1-05 | random search (`random_anchored`), pace cap 1.5 | 2 | `d61c3ab8` | done |
| B9.1-06 | RL, frozen settings (rerun of B9.1-02) | 2 | `1c977865` | done |

RL seed 0 is B8.1-04.

### B9.2: test split, once each

Each run scores one configuration that is already reported on validation, on the test split, once, with `scripts/score_test.py --run-id <source> --exp-id <run>`. No search or selection happens in this step: test measures exactly the configuration in the validation table. Rows go to `results/B9.2.jsonl`; each records its source in `selected_from`.

| Run | What | Seed | Source run_id | run_id | Status |
|---|---|---|---|---|---|
| B9.2-01 | RL, frozen settings (B8.1-04) | 0 | `a730d399` | `42bdd638` | done |
| B9.2-02 | RL, frozen settings (B9.1-01) | 1 | `3afcf537` | `2aeb110c` | done |
| B9.2-03 | RL, frozen settings (B9.1-06) | 2 | `1c977865` | `1e05869e` | done |
| B9.2-04 | random search, pace cap 1.5 (B9.1-03) | 0 | `db817968` | `d25e346d` | done |
| B9.2-05 | random search, pace cap 1.5 (B9.1-04) | 1 | `50b88070` | `03f9ca11` | done |
| B9.2-06 | random search, pace cap 1.5 (B9.1-05) | 2 | `d61c3ab8` | `e82fcd5c` | done |
| B9.2-07 | uniform W4A4, no exceptions (deterministic, 1 evaluation) | 0 | `e21e2183` | `d3167a8e` | done |
| B9.2-08 | static saliency allocation, 5% budget (deterministic, 1 evaluation) | 0 | `6f3d7cf5` | `0e502ee6` | done |

All eight were scored in one Colab session (Tesla T4, batch size 8, torch 2.14.1, transformers 5.24.1), after B9.1-06 was committed: library versions alone move perplexity by about as much as the RL seed-to-seed spread, and the script refuses a row whose software environment differs from the rows already in the step file.

RL seed 0 (B8.1-04) is the run the frozen settings were chosen from, so its test score is not independent of tuning; seeds 1 and 2 are.

### B9.3: uniform splits that fill the budget

The best uniform split on the action grid (0.5% weights, 1% activations, 20.42 MiB) leaves part of the 5% budget unspent, while the RL picks use almost all of it. This step compares RL against uniform splits sized to the same memory.

- **Candidates (`uniform_fill`).** Weight fractions from 0 to 1% in steps of 0.05% (about one channel of a 2048-wide linear), the same in every block. Each gets the most activation exceptions that still fit, in steps of 0.05%, with the same 0.5% activation floor as RL. That gives 21 splits of 23.97 to 24.46 MiB. The fractions are off the action grid; the quantizer and the memory accounting take any fraction.
- **Selection.** As in the searches: the best on the quick subset is reported on validation, then scored once on test. It is deterministic and evaluates 21 configurations, not 300; tables say so.
- **One environment.** The run must match the B9.2 rows on GPU, batch size, torch, transformers, datasets and Python (`--match-env results/B9.2.jsonl`), checked before any evaluation.
- **Order.** The validation pick is committed and pushed before its test score is taken, on the same VM.
- **Decision rule, fixed before running.** Compare test perplexity with the RL seeds not used for tuning (B9.2-02 and B9.2-03). RL beats the budget-filling uniform split if the uniform test perplexity is above the higher of the two. If it falls between the lowest and highest of the three RL seeds, the result is a tie. If it is below the lowest RL seed, the uniform split wins. Whatever the outcome, it is reported.

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B9.3-01 | `uniform_fill` with 5 weight fractions (0 to 1% in 0.25% steps) | 0 | none | stopped after 2 quick-subset evaluations, before validation or test, when review asked for a finer sweep and a pre-evaluation environment check |
| B9.3-02 | `uniform_fill`, 21 weight fractions, best on the quick subset, reported on validation | 0 | `a2e85e4a` | done |
| B9.3-03 | test score of the B9.3-02 pick `a2e85e4a` (`score_test.py`) | 0 | `e7936db1` | done |

**Outcome under the decision rule:** the budget-filling uniform split scores below the lowest RL seed on test (rows in `results/B9.3.jsonl` and `results/B9.2.jsonl`), so the uniform split wins. RL v2 does not beat a uniform split of the same memory at the 5% budget.

## B10: RL v3, a finer grid around the budget-filling uniform split

**Why.** B9.3 showed that a uniform split filling the 5% budget (0.1% weights, 1.95% activations in every block) beats RL v2 on test. RL v2 picked a similar shape but could only move weights in 0.5% steps. Weight salience is concentrated in the first blocks (`results/salience_tinyllama.json`: blocks 0 to 2 well above the rest), so a per-block policy on a fine enough grid has something a uniform split cannot express.

**RL v3 (`rl_anchored_fine`).** Each block chooses weights 0, 0.1 or 0.2% and activations 1.5, 1.95 or 2.5% (`FINE_WEIGHT_FRACS` x `FINE_ACT_FRACS` in `rl/env.py`; `config.py` is unchanged). The anchor is the B9.3-02 pick, and the reward is improvement over that uniform split on the quick subset, so choosing the anchor in every block reproduces it with zero reward. A weight option of 0 lets the policy take weight protection away from insensitive blocks to pay for more elsewhere. PPO settings are the frozen B8 ones (pace cap 1.5, learning rate 5e-4, entropy 0.01, 2 episodes per update, 6 epochs), not re-tuned for this action space. The random-search control (`random_anchored_fine`) draws from the same actions under the same masks. Every run is pinned to the B9.2 environment (`--match-env results/B9.2.jsonl`).

**Evaluation counts.** The uniform split cost 21 evaluations. RL v3 and its random control each add 300 on top of the sweep that found their anchor; tables label them "21 + 300".

**Decision rule, fixed before running.** U is the B9.3-03 test perplexity. δ is the spread (highest minus lowest) of the RL v2 test perplexities B9.2-01 to B9.2-03.
- RL v3 beats the uniform split if all three RL v3 test perplexities (B10.3-01 to B10.3-03) are below U − δ. Uniform wins if the best of the three is at or above U. Anything else is a tie: local refinement gives no reliable gain.
- A pick identical to the anchor counts as "no improvement found".
- "Learning helps" additionally requires every RL v3 test perplexity to be below every random-control test perplexity (B10.3-04 to B10.3-06). Otherwise the finding is "search near the uniform split helps", not "RL helps".
- The validation split includes the 64 windows used for picking, so validation numbers are reported but test decides.
- **Added 2026-12-08, before any B10 test score, after the B10.1-01 and B10.1-02 validation rows had been seen** (committed in `results/B10.1.jsonl` with this amendment). Those two RL v3 picks scored 11.191 and 11.193 on validation, against 11.164 for the uniform split (a2e85e4a): both worse, so this amendment can only help RL v3 by turning a "uniform wins" into a tie. The rule: a test-based win for either side stands only if B10.4's paired 95% interval for that gap, on the validation windows outside the quick subset, excludes zero in the same direction for every seed the win counts (three RL v3 seeds against the uniform split for a win either way; all nine RL v3 and random pairs for "learning helps"). Otherwise it is a tie. Why: the uniform split's score has no seed spread, but it carries window noise and was itself picked from 21 candidates on the quick subset, which δ does not cover. The interval is validation evidence that a gap of that size exceeds window-to-window variation, not a confidence interval for the test gap (the uniform test score cannot be rescored). **The outcome is reported under both the original rule and this amended one.**

### B10.1: 300 evaluations each (validation split)

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B10.1-01 | RL v3 | 0 | 84d445b5 | done |
| B10.1-02 | RL v3 | 1 | 49c7fb35 | done |
| B10.1-03 | RL v3 | 2 | df7cd96b | done |
| B10.1-04 | random control in the RL v3 action space | 0 | 1462a9f5 | done |
| B10.1-05 | random control in the RL v3 action space | 1 | 7dd16251 | done |
| B10.1-06 | random control in the RL v3 action space | 2 | f65d68f4 | done |

### B10.2: the same RL v3 runs continued to 600 evaluations (validation only)

Each resumes from its B10.1 checkpoint (policy, trials and seen configurations) and picks the best of all 600. Test is scored once per method and seed, and B10.1 uses it, so B10.2 is compared on validation only. It answers "does longer training help" and never replaces the B10.1 headline.

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B10.2-01 | B10.1-01 continued to 600 | 0 | e05fdd41 | done |
| B10.2-02 | B10.1-02 continued to 600 | 1 | 5355b3bb | done |
| B10.2-03 | B10.1-03 continued to 600 | 2 | 5118eff2 | done |

### B10.3: test split, once each

The six B10.1 picks, scored once on test in one session in the B9.2 environment (`score_test.py --match-env results/B9.2.jsonl`), after their validation rows are committed.

| Run | Source | run_id | Status |
|---|---|---|---|
| B10.3-01 | B10.1-01 (RL v3, seed 0) | 2e7ea5ab | done |
| B10.3-02 | B10.1-02 (RL v3, seed 1) | ea4f2731 | done |
| B10.3-03 | B10.1-03 (RL v3, seed 2) | 08b1f0d1 | done |
| B10.3-04 | B10.1-04 (random control, seed 0) | f4aa5677 | done |
| B10.3-05 | B10.1-05 (random control, seed 1) | c56fd3da | done |
| B10.3-06 | B10.1-06 (random control, seed 2) | 163c7dfe | done |

### B10.4: per-window validation losses and paired intervals

**Why.** δ only measures RL's seed spread. The uniform split is deterministic, but its score depends on which text windows are scored, and it was picked as the best of 21 on the quick subset. Every configuration is scored on the same windows, so each gap can be measured window by window and given an interval.

**How.** `scripts/window_rescore.py` rescores a committed configuration on the full validation split and keeps each window's summed loss (`window_nll`); the source's own score must come back (full validation for a picked row; its first 64 windows for a quick-subset trial row), and its calibration data must match. Test is not evaluated. `scripts/window_intervals.py` resamples the 521 windows outside the quick subset in blocks of 10 consecutive windows (10,000 resamples, seed 0) and reports each gap as a relative perplexity change with a 95% percentile interval; blocks of 5 and 20 are printed alongside as a sensitivity check, but the block-10 interval decides. Same session and environment as B10.3 (`--match-env results/B9.2.jsonl`). Nine evaluations; the uniform neighbours show how much of the uniform pick's lead over its own sweep is window noise.

| Run | Source | Source run_id | run_id | Status |
|---|---|---|---|---|
| B10.4-01 | uniform split pick, 0.1% weights + 1.95% activations (B9.3-02) | a2e85e4a | d4a5ad07 | done |
| B10.4-02 | uniform split 0.2% + 1.8% (B9.3-02 trial, 2nd on the quick subset) | f706bcef | a1c48e75 | done |
| B10.4-03 | uniform split 0.15% + 1.85% (B9.3-02 trial, 3rd on the quick subset) | 8729b7a0 | 7f139fe0 | done |
| B10.4-04 to B10.4-06 | RL v3 picks B10.1-01 to B10.1-03 | 84d445b5, 49c7fb35, df7cd96b | ff9e4e2f, 92809bad, ae958f55 | done |
| B10.4-07 to B10.4-09 | random-control picks B10.1-04 to B10.1-06 | 1462a9f5, 7dd16251, f65d68f4 | 126e863e, c984cd50, 339c25d6 | done |

All nine reproduced their source scores (relative difference 0 for the picked rows, below 1e-7 for the two trial rows). The intervals printed on Colab and recomputed locally from `results/B10.4.jsonl` are identical.

### B10 outcome: the uniform split wins, under both the original and the amended rule

All scores are perplexity (lower is better), from `results/B9.2.jsonl`, `B9.3.jsonl`, `B10.3.jsonl` and `B10.4.jsonl`. U = 10.982 (B9.3-03), δ = 0.030, so U − δ = 10.952.

- **Original rule.** RL v3 test: 11.023, 11.037, 11.006. The best seed is at or above U, so the uniform split wins.
- **Amended rule.** On the 521 validation windows outside the quick subset, the uniform split is better than each RL v3 pick by 0.31% [0.16, 0.46], 0.29% [0.12, 0.46] and 0.25% [0.08, 0.43] (95% intervals, block 10). All three exclude zero, so the uniform win stands. Blocks of 5 and 20 agree.
- **Learning helps: no.** Random-control test: 10.996, 11.002, 11.015. Seed 0 of the random control beats all three RL v3 seeds on test. On validation, seed 0 of the random control is better than every RL v3 pick, with intervals that exclude zero; the other RL v3 and random pairs are within noise.
- **The uniform pick is not a lucky draw.** It beats its two nearest uniform neighbours by 0.21% and 0.20%, both intervals excluding zero. Those neighbours are within noise of every RL v3 and random pick.
- **Reading.** Five of the six picks looked better than the uniform split on the 64 quick-subset windows (RL v3 seed 1 never found one that did); all six were worse on the held-out windows, four of them with intervals excluding zero. On 64 windows the differences between these configurations are about the size of the measurement noise, so the best of 300 is largely selected on noise. RL v3 picks were not reliably worse than random ones: random seed 0 beat every RL v3 seed, and the other pairs were within noise. B10 cannot separate a too-noisy reward from the possibility that no meaningfully better per-block allocation exists in this grid at 5%; the PPO settings were also not re-tuned for this action space.

## B11: Qwen2.5-7B generalization (7B+ scale transfer)

**Why.** Low-bit quantization degrades more sharply above ~6.7B parameters because of systematic activation outliers and uneven per-layer sensitivity. Qwen2.5-7B (`Qwen/Qwen2.5-7B`, 28 decoder blocks, 6.53B quantized parameters, ungated Apache 2.0, natively `bfloat16`) shares TinyLlama's 7-linear SwiGLU block structure while exhibiting strong 4-bit activation outliers. Because activation exception bytes in `memory.py` scale as O(d * REF_TOKENS) while weight exception bytes scale as O(d^2), moving from d=2048 to d=3584 halves relative activation cost at `REF_TOKENS=512`. At 5% budget (165.3 MiB), uniform `act_frac=4%` fits in every block (80.2% of budget) and `uniform_fill` reaches 4.95%, saturating `ACT_FRAC_GRID` and artificially capping `static_saliency` at 4%. At **2.5% budget (82.6 MiB)**, the budget binds in the same regime as TinyLlama's 5% budget (`uniform_fill` spans 11 splits from `w=0.00%, a=2.45%` to `w=0.50%, a=0.55%`), so B11 locks **2.5%** unconditionally before any validation evaluation.

**Precision and tokenization.** Qwen2.5-7B is loaded and evaluated in its native `bfloat16` (`ModelSpec.dtype="bfloat16"`; 2 bytes per element, identical storage accounting in `memory.py`, avoiding `float16` overflow on >65,504 activation spikes). Because Qwen2.5's tokenizer has `bos_token=None`, `eval_meta` records `dtype="bfloat16"` and `bos_policy="none (bos_token is None)"`.

**Model-calibrated anchor (`rl_anchored_fine`) and frozen PPO transfer.** To avoid repeating the TinyLlama B9.3 confound (where TinyLlama's hardcoded anchor left budget unspent), the 3x3 fine action grid for Qwen2.5-7B is centered on Qwen2.5-7B's own 2.5% `uniform_fill` validation pick (`fine_grid_around(anchor)` in `rl/env.py`). PPO uses the exact frozen B8 hyperparameters without re-tuning (pace cap 1.5, lr 5e-4, entropy bonus 0.01, 2 episodes per update, 6 epochs, `batch_size=28`, `n_steps=56`). Matched random search (`random_anchored_fine`) draws from the identical 3x3 action set, masks, and pace cap.

**Environment and VRAM.** Every B11 quantized run uses one Colab **NVIDIA L4** GPU (batch size 4, `--offload-base` so host RAM holds the BF16 base model and peak VRAM stays ~15-17 GB). Every B11.2 and B11.3 run pins `--match-env results/B11.1.jsonl` before evaluating anything. All B11 quantized rows stay in `results/B11.*.jsonl` (and `results/B11.3_hellaswag.jsonl`) so `results/final_*.jsonl` remains single-environment TinyLlama T4.

**Evaluation counts (pre-committed before B11.2).** The 2.5% `uniform_fill` sweep cost 11 evaluations (measured 23.2 s/eval on L4, 255.0 s total). RL (`rl_anchored_fine`) and its matched random control (`random_anchored_fine`) each add exactly `N=150` unique evaluations (`--max-unique-evals 150`, up to 220 episodes; ~5.8 hr total across all 6 search runs on L4) on top of the sweep that found the anchor; tables label them "11 + 150".

**Decision rule, fixed before running.** Let U be the B11.3 `uniform_fill` test perplexity, R_min be the lowest of the three B11.3 random-control test perplexities, delta_rl be the spread (max minus min) of the three B11.3 RL test perplexities, and `margin = max(delta_rl, 0.01 * U)` (a non-zero 1% relative floor so converging RL seeds cannot pass on negligible noise):
- Per-block RL beats the budget-filling uniform split if all three RL test perplexities (B11.3-04 to B11.3-06) are below `U - margin`. Uniform wins if the best RL seed is at or above U. Otherwise the result is a tie.
- A pick identical to the anchor counts as "no improvement found".
- "RL learning helps" additionally requires every RL test perplexity to be below R_min. If RL beats U but overlaps random search, the finding is "anchored search helps", not "PPO learning helps".
- Zero-shot policy transfer (B11.2-02 / B11.3-03) is an optional exploratory 1-eval probe (run only if a completed B10 TinyLlama `Discrete(9)` checkpoint exists and Qwen2.5-7B's anchor sits at the center `(1, 1)` of the 3x3 grid, logging source `run_id` and labelled "1 seed"). It does not enter the primary B11 decision rule because weight/activation byte ratios shift 2.3x between 1.1B and 7B.
- Every outcome is reported honestly alongside per-layer salience concentration from `results/salience_qwen2.5-7b.json`.

### B11.1: calibration, 2x2 diagnostics, and 2.5% uniform anchor (validation split)

Sanity gate before B11.2: BF16 WikiText-2 perplexity is finite with zero NaN/Inf (`bos_token=None`, 512-token windows), W4A16 sits close to BF16, uniform W4A4 degrades severely, and C4 calibration passed 0 verbatim 32-gram overlap with WikiText-2 val/test. All numbers live in `results/final_fp16.jsonl` and `results/B11.1.jsonl` (committed in `30ff532` before starting B11.2).

| Run | What | Budget | Seed | run_id | Status |
|---|---|---|---|---|---|
| B11.1-01 | BF16 baseline (`val_subset`, `val`, `test`) -> `results/final_fp16.jsonl` | 0 | 0 | `8293aa41` / `68cb6ff9` / `e0165c1e` | done |
| B11.1-02 | Uniform W4A16 diagnostic (`val_subset`, `val`) | 0 | 0 | `8ceedccc` / `1105def2` | done |
| B11.1-03 | Uniform W16A4 diagnostic (`val_subset`, `val`) | 0 | 0 | `39024cd7` / `d404caef` | done |
| B11.1-04 | Uniform W4A4 baseline (`val_subset`, `val`) | 0 | 0 | `fddc7032` / `7ff629d2` | done |
| B11.1-05 | `uniform_fill` sweep (11 splits, `min_act_frac=0.005`) | 0.025 | 0 | `b43bf105` | done |

### B11.2: matched search at 2.5% budget (validation split)

All runs use the locked 2.5% budget, anchored on the B11.1-05 `uniform_fill` pick `b43bf105` (`w=0.10%, a=2.05%`; 3x3 fine grid `(0.0, 0.1, 0.2)% x (1.54, 2.05, 2.56)%`), pinned to `results/B11.1.jsonl` (NVIDIA L4, batch size 4). Commit all B11.2 rows before touching test.

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B11.2-01 | `static` saliency baseline (deterministic, 1 eval) | 0 | `0013f548` | done |
| B11.2-02 | `rl_zero_shot`: optional exploratory probe from committed B10 checkpoint (1 seed, 1 eval) | 0 | none | skipped (B10 pending) |
| B11.2-03 | `rl_anchored_fine`, frozen B8 PPO settings (`N=150`) | 0 | `a626a5ab` | done |
| B11.2-04 | `rl_anchored_fine`, frozen B8 PPO settings (`N=150`) | 1 | `35e12811` | done |
| B11.2-05 | `rl_anchored_fine`, frozen B8 PPO settings (`N=150`) | 2 | `2787c8d6` | done |
| B11.2-06 | `random_anchored_fine`, matched action space and pace cap 1.5 (`N=150`) | 0 | `5f70f960` | done |
| B11.2-07 | `random_anchored_fine`, matched action space and pace cap 1.5 (`N=150`) | 1 | `97d056d5` | done |
| B11.2-08 | `random_anchored_fine`, matched action space and pace cap 1.5 (`N=150`) | 2 | `bf9312f5` | done |

### B11.3: held-out test split, once each (single session)

Scored once each via `scripts/score_test.py --match-env results/B11.1.jsonl --offload-base` in one NVIDIA L4 session (`batch_size=4`, `torch 2.14.1+cu130`, `transformers 5.24.1`, `datasets 5.0.1`, `python 3.13.16`), after B11.1 (`30ff532`) and B11.2 (`e30576d`) validation rows were committed. Committed in `aeca67f`. Zero-shot HellaSwag was stopped by the `FP16_RANGES` sanity guard in `scripts/run_hellaswag.py` (BF16 scored below the expected 0.74-0.84 range under `lm-eval 0.4.13`, `batch_size=4`, `bos_token=None`) and is omitted rather than reporting an unverified harness score.

| Run | What | Source | run_id | Status |
|---|---|---|---|---|
| B11.3-01 | `uniform_fill` (2.5% budget) | `b43bf105` (B11.1-05) | `578e6c41` | done |
| B11.3-02 | `static` saliency | `0013f548` (B11.2-01) | `72ff922b` | done |
| B11.3-03 | `rl_zero_shot` (optional exploratory probe, 1 seed) | none (B11.2-02 skipped) | none | skipped |
| B11.3-04 | `rl_anchored_fine` seed 0 | `a626a5ab` (B11.2-03) | `28877072` | done |
| B11.3-05 | `rl_anchored_fine` seed 1 | `35e12811` (B11.2-04) | `855e1e01` | done |
| B11.3-06 | `rl_anchored_fine` seed 2 | `2787c8d6` (B11.2-05) | `065a6f5f` | done |
| B11.3-07 | `random_anchored_fine` seed 0 | `5f70f960` (B11.2-06) | `b0efc3aa` | done |
| B11.3-08 | `random_anchored_fine` seed 1 | `97d056d5` (B11.2-07) | `ae9592da` | done |
| B11.3-09 | `random_anchored_fine` seed 2 | `bf9312f5` (B11.2-08) | `6a5639eb` | done |
| B11.3-10 | `uniform_w4a4` (no exceptions) | `7ff629d2` (B11.1-04) | `30bc6502` | done |

**Outcome under the pre-registered decision rule:** all three RL seeds (`28877072`, `855e1e01`, `065a6f5f`) score below `uniform_fill` (`578e6c41`) and `static` (`72ff922b`) on held-out test, with lower mean and lower seed-to-seed spread than matched random search (`b0efc3aa`, `ae9592da`, `6a5639eb`), within the same budget (RL used 73.9 to 82.2 MiB against 81.2 MiB for `uniform_fill`, so seed 1 used slightly more; corrected 2026-12-13 from "equal or less memory"). However, because `uniform_fill` already recovers nearly the entire W4A4 collapse (`30bc6502` to `578e6c41`), the RL margin over `uniform_fill` sits inside the pre-registered 1% relative floor (`U - margin`), and RL seed 2 (`065a6f5f`) overlaps random seed 0 (`b0efc3aa`). Under the pre-registered rule, the formal verdict is a **tie** against `uniform_fill` (local per-block refinement gives a consistent small gain without clearing the 1% relative threshold, and does not strictly separate from every random seed at `N=150`). Every number comes from `results/B11.1.jsonl`, `results/B11.2.jsonl`, `results/B11.3.jsonl`, and `results/final_fp16.jsonl`.

## B12: block-error proxy (B12.1 fails its rule; B12.3 passes; B12.4: the uniform split wins)

B11 is the Qwen2.5-7B transfer study (PR #37), so this proposal is B12.

**Why.** B10 is consistent with the reward being the limit, though it cannot rule out that no better allocation exists in that grid. RL v3 improved steadily on its reward (the quick subset), but the quick subset cannot rank configurations this close: comparing a pick with the uniform split on 64 windows has a standard error of about 0.2%, the size of the gaps searched for, and across the nine B10.4 configurations its ranking is uncorrelated with the held-out ranking. The reward also arrives once, after 22 decisions.

**Proposed reward.** After each block chooses its allocation, the reward is minus that block's output error against the FP16 model, on calibration text (the C4 sequences that already choose the protected channels), not on WikiText-2. Two variants:
- **Propagated:** the block receives the output of the quantized blocks before it, so errors compound and earlier choices change later rewards. This is a sequential problem, so it is a fair task for RL.
- **Separable:** the block receives the FP16 input, so its error depends only on its own choice. Then the total is a sum over blocks, and choosing allocations under the budget is a knapsack problem with an exact solution (dynamic programming over the 22 blocks and 9 choices each), with no need for RL. If only this variant ranks well, the honest conclusion is that RL is not needed.

Both proxy objectives can be optimised without RL: the separable one exactly by dynamic programming over integer byte costs (exact for the proxy, not for perplexity), the propagated one by greedy or beam search block by block, since its dynamics are known and deterministic. RL is justified only if it beats both. Perplexity is used only to choose among finished candidates (on validation) and once on test.

### B12.1: does the proxy rank configurations? (no RL; go/no-go)

The nine B10.4 configurations are too close together to test a ranking: their held-out scores span 0.3%, about the noise. So the check uses 34 configurations with real spread, each with per-window validation losses: B10.4's nine, plus 25 rescored with `window_rescore.py` on full validation (no test). Sources scored with other library versions (three B9.1 picks) are rescored in the B9.2 environment; how far their score moved is recorded, not required to be zero.

**Proxy.** `scripts/block_error.py` (`eval/block_error.py`): for each block, the squared difference between the quantized and FP16 block outputs divided by the squared FP16 output, over the first 16 of the 128 committed C4 calibration sequences (8,192 tokens; the draw is rebuilt from the stream and checked against its hash). The registered scalar for each variant is the sum over the 22 blocks.

**Rule, fixed before running.** `scripts/b12_rank_check.py`: a variant passes if, over the 34 configurations, its rank correlation with perplexity on the held-out validation windows (64 to 584) is at least 0.6 and higher than the quick subset's rank correlation on the same configurations. A pass only licenses B12.2; it is not a result.

| Run | What | Sources (run_id) | Status |
|---|---|---|---|
| B12.1-01 to B12.1-18 | per-window rescoring of the other 18 B9.3-02 uniform splits, weights 0% to 1% (all but 0.1%, 0.15%, 0.2%) | dd9f2165, 1905171f, 1afe9ef9, 98d146fa, f002795f, ddf029a8, 84d8f58d, b227db3e, 7d6f44eb, 7d9412cf, 65e45b26, 497b6c59, 283cec08, fd543aa7, 54ce06f2, fb6a4827, 4db1380f, 3670503a | done |
| B12.1-19 to B12.1-21 | per-window rescoring of the RL v2 picks (B9.1-01, B9.1-03, B9.1-06) | a730d399, 3afcf537, 1c977865 | done |
| B12.1-22 to B12.1-24 | per-window rescoring of the B9 random-search picks | db817968, 50b88070, d61c3ab8 | done |
| B12.1-25 | per-window rescoring of the static allocation | 6f3d7cf5 | done |
| B12.1-26 | both proxy variants for all 34 configurations (`results/B12.1_proxy.jsonl`) | the 25 above and B10.4's nine sources | done |
| B12.1-27 | rank check (CPU, from committed rows) | B10.4, B12.1, B12.1_proxy | done |

**Outcome (registered rule): both variants fail.** Over the 34 configurations, rank correlation with held-out perplexity is +0.950 (propagated) and +0.965 (separable), against +0.971 for the quick subset itself (`scripts/b12_rank_check.py` on `results/B12.1.jsonl`, `results/B10.4.jsonl` and `results/B12.1_proxy.jsonl`). Both clear 0.6 but neither beats the quick subset, so B12.2 does not run. On configurations that differ substantially, the 64-window reward already ranks well; it is not the bottleneck there. All 25 rescorings reproduced their source scores, including the three whose source rows came from other library versions (relative difference below 2e-7).

**Exploratory, not registered (found after the rule was applied):** on the nine close B10.4 configurations alone, the separable variant's rank correlation with held-out perplexity is +0.95, against −0.07 for the quick subset and −0.15 for the propagated variant. Nine configurations is weak evidence and this comparison was not fixed in advance, so it is a lead for a new registered step, not a result. If it held, the separable proxy depends only on each block's own choice, so the best allocation under it is found exactly by dynamic programming over a 22 × 9 table, with no RL.

### B12.2: search with the passing reward (only if B12.1 passes)

Run three RL seeds and three random-search seeds in the B10 action space with the new reward, plus the exact knapsack solution (separable variant) or greedy and beam search (propagated variant) on the same proxy. Each run proposes its top 5 configurations by the proxy; the one with the lowest perplexity on validation windows 64 to 191 (a selection slice, fixed now) is reported and scored once on test. B12's paired intervals use only windows 192 to 584, which no method selects on. B10's decision rule carries over, against the same uniform split (U = B9.3-03), and "RL helps" also requires beating the non-RL optimisers of the same proxy. The runs and their IDs are registered here before they start.

**Team decision needed.** The block-error measurement adds to what the evaluator returns, a change to the `evaluator.py` contract, and the reward changes `rl/env.py`. Both need a `decision` issue before B12.1 runs.

### B12.3: confirm the separable proxy on fresh near-optimal configurations

Registered after the exploratory B12.1 finding, before any of these configurations is rescored. Only the separable variant is tested.

- **Configurations.** 20 drawn uniformly (seed 0) from the last 100 quick-subset trials of each B10.2 run (late-stage RL v3), one per configuration, leaving out any already rescored (`b12_rank_check.sample_late_rl`). They are near the optimum because of when RL produced them, not because of their scores, so the quick subset's range is not cut down by the draw. Sources: d71838e6, af178cb0, e66b5629, b270ec3d, fcfb26a8, 47d3bb40, b8238fc1, a548461c, e561313e, 109cac8a, b522a242, 1f6489bc, c10a3b3d, c76b58d0, 5cbcb79b, d3868e08, 129d3ff3, 51377d8b, d462ba63, 83340cc4.
- **Rule.** The separable proxy passes if, on these 20, its rank correlation with perplexity on the held-out validation windows (64 to 584) is at least 0.6 and higher than the quick subset's (`b12_rank_check.py --windows B12.3 --proxy B12.3_proxy.jsonl --variants separable`). If it fails, B12 stops here.
- **Runs.** B12.3-01 to B12.3-20: per-window rescoring of the sources, in order (`window_rescore.py`, validation only). B12.3-21: separable and propagated proxies for the 20 (`block_error.py`; only separable is judged). B12.3-22: the rank check. Same environment as B9.2. Status: done.
- **Outcome: passes.** On the 20 configurations, rank correlation with held-out perplexity is +0.711 for the separable proxy and +0.499 for the quick subset (`results/B12.3.jsonl`, `results/B12.3_proxy.jsonl`). All 20 rescorings reproduced their quick-subset scores.

### B12.4: the exact allocation under the separable proxy (only if B12.3 passes)

No RL and no search over perplexity. For each of RL v3's nine per-block choices, the configuration with that choice in every block gives every block's separable error for it: a 22 x 9 table from nine proxy passes. The table is solved exactly under the 5% budget as a multiple-choice knapsack (`baselines/proxy_knapsack.py`, `scripts/b12_knapsack.py`), giving one deterministic configuration, evaluated on perplexity only for reporting: once on validation and once on test. No validation window was used to choose it, so all 521 held-out windows are clean for its interval.

- **Decision rule, fixed now.** U and δ as in B10 (U = B9.3-03 test, δ = RL v2 test spread). The proxy allocation beats the uniform split if its test perplexity is below U − δ and its paired 95% interval against the uniform split on the held-out validation windows lies below zero. The uniform split wins if the test perplexity is at or above U. Anything else is a tie. It is also reported against RL v3 (B10.3), which used 21 + 300 perplexity evaluations to this method's 1.
- **Runs.** B12.4-01: table, exact solution and its validation row (`results/B12.4.jsonl`, table in `results/B12.4_table.json`), in the B12.3 session after the rank check passes; done, run_id `7f706046`, committed before B12.4-02 and B12.4-03. B12.4-02: per-window rescoring of the B12.4-01 pick (`window_rescore.py`, to `results/B12.4_windows.jsonl` so the committed validation file stays unchanged until the test score). A first session (2026-12-08 13:09) wrote this row into `results/B12.4.jsonl`; `score_test.py` then refused the uncommitted file before evaluating anything, so no test score was taken, and the session's rows were discarded. A second session (13:14) failed the same way because the runner fix had not been applied; the runner now also refuses to start if `results/B12.4.jsonl` differs from the commit. B12.4-03: its test score, once (`score_test.py`), after B12.4-01 is committed. Status: planned.

**B12.4 outcome: the uniform split wins under the registered rule.** The proxy allocation (B12.4-01 `7f706046`, validation 11.174) scores 10.998 on test (B12.4-03 `e0c158e6`), at or above U = 10.982 (B9.3-03). On the 521 held-out validation windows it is +0.09% against the uniform split, 95% interval [−0.08%, +0.26%] (B12.4-02 `f662c7a4` against B10.4-01, `window_intervals.paired_gap`, blocks of 10): within noise. For comparison, the three RL v3 test scores are 11.006 to 11.037 and the random-search ones 10.996 to 11.015 (B10.3), after 21 + 300 perplexity evaluations each; the proxy allocation used 9 calibration passes and 1 perplexity evaluation. The B12.4-02 rescoring reproduced the B12.4-01 validation score exactly.

**Reading.** The separable proxy ranks near-optimal configurations better than the 64-window quick subset (B12.3), and optimising it exactly matches what 300-evaluation searches found at a fraction of the cost, but it does not beat the uniform split on test. In this grid at a 5% budget, no method tried (RL v2, RL v3, random search, the exact proxy allocation) has beaten spending the budget evenly.

## B13: why the RL policy picked what it picked (no new perplexity)

### B13.1: recover the RL v3 policy's choice probabilities by replaying its training from its log

**Why.** The step-by-step replay (`scripts/demo_replay.py`) shows each layer's options, their cost and measured error, but not why the RL policy chose: no policy checkpoint was committed.

**How.** `scripts/b13_policy_replay.py` retrains each committed RL v3 run (B10.1-01 to B10.1-03) with its own seed and settings on a Colab T4 (same environment as B10.1, `--match-env`-equivalent library versions), answering every evaluation from the run's committed trial log (and the anchor's reference score from B9.3-02), so no model is loaded and no perplexity is computed; validation and test are not touched. The replay counts as exact only if the policy proposes all logged configurations in the logged order; it stops at the first difference and records how far it matched. For exact replays it records the policy's probability for each of the 9 options at every layer of the first episode and of the episode that produced the run's pick. A CPU replay of B10.1-01 diverges at episode 0 (the original ran PPO on the GPU, whose random numbers differ), so CPU results are not used. `tests/test_block_b.py` checks on the stub evaluator that recording does not change the training path.

**Rule.** Only exact replays are used in the demo, labelled with their run_ids. If none is exact, the demo keeps showing no policy probabilities and that is recorded here.

| Run | Source | Status |
|---|---|---|
| B13.1-01 | B10.1-01 (RL v3, seed 0, `84d445b5`) | not exact: matched episode 0, diverged at episode 1 |
| B13.1-02 | B10.1-02 (RL v3, seed 1, `49c7fb35`) | not exact: matched episode 0, diverged at episode 1 |
| B13.1-03 | B10.1-03 (RL v3, seed 2, `df7cd96b`) | not exact: matched episode 0, diverged at episode 1 |
| B13.1-04 | B10.1-01, with the evaluation's random draws (below) | exact: 359 of 359 episodes in the logged order; pick episode 150 |
| B13.1-05 | B10.1-02, with the evaluation's random draws | exact: 301 of 301 episodes in the logged order; pick episode 299 |
| B13.1-06 | B10.1-03, with the evaluation's random draws | exact: 301 of 301 episodes in the logged order; pick episode 208 |

**B13.1-01 to -03 (T4, 2026-12-11, `results/B13.1.jsonl`).** Episode 0 matched for all three seeds, so PPO's initial weights and first samples reproduce on the T4, but every run diverged at episode 1, before any policy update. Cause: in the original runs, each configuration scored for the first time went through `stored_exception_bytes`, which draws a random fp16 probe (512 tokens) for each of the 154 quantized linears on the GPU's default random stream, the stream PPO samples actions from. B13.1-04 to -06 make the same draws, in module order, after each first-seen configuration (repeats came from the evaluation cache and drew nothing); the reference score of the anchor is taken before PPO seeds the generator, so it needs none.

**B13.1-04 to -06 outcome: exact.** With the evaluation's random draws replayed, all three RL v3 runs reproduce every logged episode in order on a T4 (`results/B13.1.jsonl`, same torch build as B10.1), so the recorded probabilities are those of the policies that produced the committed picks. Each of B13.1-04 to -06 ran three times in one session (two commands that timed out on the client kept running on the VM); the three copies were identical to the last digit, and one of each is committed.

## B14: is RL's small Qwen2.5-7B gain larger than the noise?

### B14.1: per-window validation losses for the seven Qwen2.5-7B picks (validation only)

**Why.** At 2.5% on Qwen2.5-7B all three RL test scores (B11.3-04 to -06) are below the uniform split (B11.3-01), by 0.08% to 0.24%, but no committed row has per-window losses, so the gaps have no interval. On TinyLlama, B10.4 showed that gaps of this size can be window noise.

**How.** `scripts/window_rescore.py` (now model-aware: the source row's model, `--offload-base` for 7B on an L4) rescores each pick on full validation with per-window losses; each must reproduce its committed validation score (same L4 environment, `--match-env results/B11.1.jsonl`, batch size 4) and calibration hash. Test is not evaluated. `scripts/window_intervals.py` then gives paired block-bootstrap 95% intervals (blocks of 10 windows, 10,000 resamples, seed 0; blocks of 5 and 20 as a sensitivity check) on the 448 validation windows outside the quick subset that every search selected on.

**Rule, fixed before running.** RL's 7B gain over the uniform split counts as real only if all three RL picks' block-10 intervals against the uniform split lie entirely below zero (lower perplexity). If any interval includes zero, the gain is not distinguishable from window noise. RL against random search is reported alongside (each RL pick against each random pick), as description, not as part of the rule.

| Run | Source | Source run_id | Status |
|---|---|---|---|
| B14.1-01 | uniform split, 2.5% (B11.1-05) | b43bf105 | done: `3cb85c65`, validation reproduced exactly |
| B14.1-02 to B14.1-04 | RL seeds 0-2 (B11.2-03 to -05) | a626a5ab, 35e12811, 2787c8d6 | done: `87441c82`, `3b011e5d`, `25715421`, each reproduced exactly |
| B14.1-05 to B14.1-07 | random-search seeds 0-2 (B11.2-06 to -08) | 5f70f960, 97d056d5, bf9312f5 | done: `f1187f9f`, `6b925450`, `f9ec412b`, each reproduced exactly |
| B14.1-08 | intervals (CPU, from committed rows) | B14.1-01 to -07 | done: `python scripts/window_intervals.py results/B14.1.jsonl` |

**Environment.** One Colab NVIDIA L4 session, batch size 4, `--offload-base`, `--match-env results/B11.1.jsonl` (python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, datasets 5.0.1). The VM's default Python was 3.13.18, so the runs used a separate Python 3.13.16 environment rather than relaxing the environment check. All seven rows share calibration hash `3cb83d76…` with their sources; test was not evaluated. The seven rescorings took 23 minutes in all.

**Outcome (rule not met).** Gaps are each pick's perplexity relative to the uniform split's on the 448 held-out windows (negative = better), block-10 95% interval; blocks of 5 and 20 give the same signs. Intervals are bootstrapped on pick minus uniform (`paper_numbers.held_out_gap`, as in the report); `window_intervals.py` bootstraps uniform minus pick, so its printed bounds can differ from these by 0.01 in the last digit.

| Pick | Gap vs uniform | 95% interval |
|---|---|---|
| RL seed 0 | -0.14% | [-0.34%, +0.06%] |
| RL seed 1 | -0.25% | [-0.45%, -0.05%] |
| RL seed 2 | -0.35% | [-0.56%, -0.13%] |
| random seed 0 | -0.28% | [-0.48%, -0.07%] |
| random seed 1 | -0.07% | [-0.26%, +0.12%] |
| random seed 2 | -0.01% | [-0.20%, +0.18%] |

All six searched picks have lower held-out perplexity than the uniform split, but the RL seed 0 interval includes zero, so under the rule fixed before running RL's 7B gain is not established. Two of three RL seeds and one of three random seeds are below zero with the whole interval. RL against random search (description only): of the nine RL-random pairs, three intervals favour RL entirely (RL seed 1 vs random seed 2; RL seed 2 vs random seeds 1 and 2), none favour random entirely, and six include zero. Three search seeds per method. Unlike TinyLlama (B10.4), where every searched pick was worse than the uniform split on held-out windows, on 7B the searches move in the right direction, by a third of a percent at most.
