# Experiment registry

Every experiment has a numbered ID. This file is the only place that says what an ID means.

## ID format

| Level | Format | Example |
|---|---|---|
| Task | workstream letter and number, as in `docs/WORKSTREAMS.md` | `B8` |
| Step: one round of experiments | `<task>.<n>` | `B8.3` |
| Run: one search with one seed | `<step>-<nn>` | `B8.3-01` |

- A step's rows live in `results/<step>.jsonl`, for example `results/B8.3.jsonl`.
- Start a run with `scripts/run_search.py --exp-id <run>`. The ID is stored in the row's `config.meta.exp_id`. With `--write-final`, the row goes to the step file.
- The Colab session, the run folder and `--notes` use the run ID.
- Results are never typed here. Each run lists its `run_id`; the numbers come from the step file.
- A run that died before writing a result keeps its ID and is marked lost. IDs are never reused.
- Rows recorded before this scheme keep their original `notes`, and have no `exp_id` in their settings. This table maps them.
- The test-split guard counts a test row once per method, budget, seed and step. Rows without a step count as one shared step.

## B8: RL v2 tuning

**RL v2 defaults.** Each run below lists only its changes from these:

- method `rl_anchored`, 5% budget, 0.5% minimum activation exceptions per block;
- step limit 1 (`--anchor-radius`), pace cap 2;
- PPO learning rate 5e-4, entropy bonus 0.01, 2 trials per policy update, 6 epochs per update;
- 300 trials, validation split, T4 GPU, batch size 8.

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
| B8.2-02 | random search (`random_anchored`), 300 configurations | 1 | `f001b15f` | done |
| B8.2-03 | random search (`random_anchored`), 300 configurations | 2 | `5d1085cf` | done |
| B8.2-04 | learning rate 1e-3 | 2 | none | lost: Colab session ended mid-run |

### B8.3: two-step limit

| Run | Change from defaults | Seed | run_id | Status |
|---|---|---|---|---|
| B8.3-01 | step limit 2 | 0 | `23958343` | done |
| B8.3-02 | step limit 2, pace cap 1.5 | 0 | pending | queued on Colab |
