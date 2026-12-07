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

The best uniform split on the action grid (0.5% weights, 1% activations, 20.42 MiB) leaves part of the 5% budget unspent, while the RL picks use almost all of it. This step compares against uniform splits sized to the same memory as RL. For each weight fraction in 0, 0.25, 0.5, 0.75 and 1%, `uniform_fill` adds the most activation exceptions that still fit (in steps of 0.05%), giving 5 splits of 24.2 to 24.4 MiB. Like the searches, it keeps the best one on the quick subset, reports it on validation, and scores it once on test. It runs in one Colab session pinned to the B9.2 library versions (`transformers` 5.24.1, `datasets` 5.0.1), so its rows are comparable with the B9.2 test rows.

| Run | What | Seed | run_id | Status |
|---|---|---|---|---|
| B9.3-01 | `uniform_fill`: 5 budget-filling uniform splits, best on the quick subset, reported on validation | 0 | pending | planned |
| B9.3-02 | test score of the B9.3-01 pick (`score_test.py`) | 0 | pending | planned |
