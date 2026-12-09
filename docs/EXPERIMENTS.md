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

### B10.1: 300 evaluations each (validation split)

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B10.1-01 | RL v3 | 0 | pending | planned |
| B10.1-02 | RL v3 | 1 | pending | planned |
| B10.1-03 | RL v3 | 2 | pending | planned |
| B10.1-04 | random control in the RL v3 action space | 0 | pending | planned |
| B10.1-05 | random control in the RL v3 action space | 1 | pending | planned |
| B10.1-06 | random control in the RL v3 action space | 2 | pending | planned |

### B10.2: the same RL v3 runs continued to 600 evaluations (validation only)

Each resumes from its B10.1 checkpoint (policy, trials and seen configurations) and picks the best of all 600. Test is scored once per method and seed, and B10.1 uses it, so B10.2 is compared on validation only. It answers "does longer training help" and never replaces the B10.1 headline.

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B10.2-01 | B10.1-01 continued to 600 | 0 | pending | planned |
| B10.2-02 | B10.1-02 continued to 600 | 1 | pending | planned |
| B10.2-03 | B10.1-03 continued to 600 | 2 | pending | planned |

### B10.3: test split, once each

The six B10.1 picks, scored once on test in one session in the B9.2 environment (`score_test.py --match-env results/B9.2.jsonl`), after their validation rows are committed.

| Run | Source | run_id | Status |
|---|---|---|---|
| B10.3-01 to B10.3-06 | B10.1-01 to B10.1-06 | pending | planned |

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

**Outcome under the pre-registered decision rule:** all three RL seeds (`28877072`, `855e1e01`, `065a6f5f`) score below `uniform_fill` (`578e6c41`) and `static` (`72ff922b`) on held-out test, with lower mean and lower seed-to-seed spread than matched random search (`b0efc3aa`, `ae9592da`, `6a5639eb`), while using equal or less memory. However, because `uniform_fill` already recovers nearly the entire W4A4 collapse (`30bc6502` to `578e6c41`), the RL margin over `uniform_fill` sits inside the pre-registered 1% relative floor (`U - margin`), and RL seed 2 (`065a6f5f`) overlaps random seed 0 (`b0efc3aa`). Under the pre-registered rule, the formal verdict is a **tie** against `uniform_fill` (local per-block refinement gives a consistent small gain without clearing the 1% relative threshold, and does not strictly separate from every random seed at `N=150`). Every number comes from `results/B11.1.jsonl`, `results/B11.2.jsonl`, `results/B11.3.jsonl`, and `results/final_fp16.jsonl`.
