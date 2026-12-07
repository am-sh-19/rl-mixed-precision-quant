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
