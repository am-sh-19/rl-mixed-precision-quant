# RLQ: RL-Guided Mixed-Precision Quantization

MIT 6.5940 (TinyML and Efficient Deep Learning) final project. Team Quantum Waiters: Steph Xu, Amar Shah, Taylor Pearlman.

TinyLlama 1.1B is quantized to 4-bit weights and activations (W4A4): the 154 decoder-block linears, by fake quantization (no kernel, so no deployed memory or latency numbers); embeddings, `lm_head`, attention matmuls and the KV cache stay FP16. A fixed FP16 exception budget, 5% or 10% of W4A4 weight memory, protects salient weight channels and activation outliers. A reinforcement-learning policy decides how to split that budget across the 22 decoder blocks. We compare it against static-saliency and random allocations at the same memory cost. The same protocol is repeated on Qwen2.5-7B at a 2.5% budget.

**Research question:** under a fixed FP16 exception-memory budget, does a joint RL allocation of salient weight channels and activation outliers give lower WikiText-2 perplexity than static-saliency and random allocations?

## Results: the RL policy does not beat a uniform split

**Short answer to the research question: no, not in this setting.** The RL policy beats random search and static saliency, but a uniform split that spends the same memory, the same fractions in every block, beats it on the test split. A second RL design with finer per-block choices around that uniform split did not beat it either. On Qwen2.5-7B (section 3) RL ties the uniform split on test, and its small gain on held-out validation windows is not established. Every number below is generated from committed result rows by the script named next to each table, and a test fails if the README drifts from them. What each run changed is in `docs/EXPERIMENTS.md` (steps B8 to B14).

**Protocol.** RL and random search each evaluate 300 distinct configurations per run (three runs, one seed each); the uniform split is a deterministic sweep of 21. Every method keeps its best configuration on a quick slice of the validation split (its first 64 windows), reports it on the full validation split, and scores it once on the WikiText-2 test split. All TinyLlama rows come from one software environment on a Colab T4 GPU (batch size 8); the Qwen2.5-7B rows in section 3 come from one environment on an L4 (batch size 4).

### 1. RL against random search and a uniform split of the same memory

The RL policy starts from the best even split on the original grid and moves each block's weight and activation exceptions at most one step up or down. Random search draws from the same choices under the same spending cap. The uniform split row was added afterwards: 21 uniform splits, each with the most exceptions that fit the budget, with the best on the quick slice scored on test.

<!-- b9-table:begin (scripts/b9_table.py) -->

| Method | Test perplexity by seed (0 / 1 / 2) | Test mean | Validation mean | FP16 exceptions used (MiB; budget 24.54) | Configurations evaluated per run |
|---|---|---|---|---|---|
| Uniform split that fills the budget (same in every block) | 10.982 | 10.982 | 11.164 | 24.41 | 21 |
| RL policy, settings frozen after tuning | 11.086 / 11.099 / 11.069 | 11.085 | 11.249 | 24.29 to 24.54 | 300 |
| Random search, same choices per block | 11.290 / 11.305 / 11.337 | 11.311 | 11.482 | 23.55 to 24.46 | 300 |
| Static saliency allocation | 11.785 | 11.785 | 11.979 | 24.38 | 1 (no search) |
| Uniform W4A4, no exceptions | 196.277 | 196.277 | 205.404 | 0.00 | 1 (no search) |
| FP16, no quantization (reference) | 10.045 | | 10.221 | | |

- Uniform split that fills the budget: 0.10% weights and 1.95% activations in every block, chosen from 21 uniform splits. Test 10.982, below every RL seed (best 11.069).
- The test-mean difference between random search and RL is 0.226 (validation: 0.233). Worst RL seed 11.099, best random seed 11.290.
- RL seeds not used to choose the settings (1, 2): test mean 11.084.
- Share of the static-to-FP16 test gap closed: RL 40%, random search 27%.
- Tuning before the settings were frozen (B8): 9 RL runs, 2614 configurations evaluated in total.
- Best quick-slice perplexity found by each search (the score it selects on): RL 9.729 / 9.730 / 9.734; random search pooled over its 3 runs (900 configurations): 9.875.

Rows (`run_id`; the validation row each test row scores is in its `selected_from`):

- Uniform split that fills the budget (same in every block): `e7936db1` (B9.3-03)
- RL policy, settings frozen after tuning: `42bdd638` (B9.2-01), `2aeb110c` (B9.2-02), `1e05869e` (B9.2-03)
- Random search, same choices per block: `d25e346d` (B9.2-04), `03f9ca11` (B9.2-05), `e82fcd5c` (B9.2-06)
- Static saliency allocation: `0e502ee6` (B9.2-08)
- Uniform W4A4, no exceptions: `d3167a8e` (B9.2-07)
- FP16: `a55147c9` (test), `d9ca6d99` (validation)

<!-- b9-table:end -->

`scripts/b9_table.py`

- **RL beats random search on every seed**, on the test split and the validation split. The RL seeds not used to choose its settings (1 and 2) reach a comparable test mean.
- **A uniform split of the same memory beats every RL seed.** Deciding block by block, as the RL policy does, gave no gain over spending the same memory evenly.
- **RL used additional evaluations during tuning,** which random search did not receive.

### 2. A finer grid around the uniform split

Each block may now keep 0, 0.1% or 0.2% of its weight channels and 1.5%, 1.95% or 2.5% of its activation channels in FP16, around the winning uniform split; the reward is improvement over that split on the quick slice. A weight choice of 0 lets the policy take protection away from blocks that need little of it and spend the memory elsewhere, which a uniform split cannot do. Random search draws from the same choices. Both start from the 21-evaluation uniform sweep, so their cost is shown as 21 + 300. This step was designed after the section 1 test result; no configuration was scored on test more than once. The decision rule was registered before the runs; one condition was added later, as noted.

<!-- b10-table:begin (scripts/b10_table.py) -->

| Method | Test perplexity by seed (0 / 1 / 2) | Validation perplexity by seed | Held-out validation windows: perplexity change against the uniform split (positive = worse), 95% interval | FP16 exceptions used (MiB) | Configurations evaluated per run |
|---|---|---|---|---|---|
| Uniform split, 0.10% weights + 1.95% activations in every block | 10.982 | 11.164 | (reference) | 24.41 | 21 |
| RL policy, finer choices per block | 11.023 / 11.037 / 11.006 | 11.191 / 11.193 / 11.189 | +0.31% [+0.16, +0.46] / +0.29% [+0.12, +0.46] / +0.25% [+0.08, +0.43] | 24.49 to 24.52 | 21 + 300 |
| Random search, same choices per block | 10.996 / 11.002 / 11.015 | 11.167 / 11.181 / 11.179 | +0.05% [-0.13, +0.25] / +0.18% [+0.01, +0.36] / +0.16% [-0.03, +0.35] | 24.18 to 24.46 | 21 + 300 |

- The decision rule was registered before the runs: the RL policy wins if all three seeds score below 10.982 − 0.030 = 10.952 on test (the uniform split minus the RL v2 seed spread); the uniform split wins if the best RL seed is at or above 10.982. Best RL seed: 11.006. **Uniform split wins.**
- The amended rule was added after two RL validation scores were seen and before any test score: a win also needs every held-out interval to exclude zero. **Uniform split still wins.** Both RL validation scores seen were worse than the uniform split's, so the amendment could only turn a uniform win into a tie: it could not favour the reported outcome.
- With the same choices available to both methods, RL does not beat random search (best random seed 10.996).
- With 600 evaluations instead of 300 (B10.2, validation only), the RL scores are 11.191 / 11.189 / 11.175.
- RL learned the quick slice: mean quick-slice perplexity of its first 50 evaluations 9.77 to 9.88, of its last 50 9.69 to 9.74; random search 9.83 to 9.90 and 9.85 to 9.89. The uniform split scores 9.659 there.
- 5 of the 6 picks scored better than the uniform split on the quick slice (the other search never found one that did). 6 of 6 scored worse on the held-out windows, 4 of them by more than the noise (interval above zero).
- The quick slice is too noisy to rank these configurations: comparing a pick with the uniform split on its 64 windows has a standard error of 0.20% to 0.24%, about the size of the differences searched for. Across the 9 configurations rescored in B10.4, the quick-slice and held-out rankings are unrelated (rank correlation -0.07; nine close configurations, so weak evidence on its own).
- The intervals use 521 validation windows that no search selected on, resampled in blocks of 10 consecutive windows; test cannot be rescored, so they provide validation evidence rather than intervals on the test gap.

Rows (`run_id`; the validation row each test row scores is in its `selected_from`):

- Uniform split: `e7936db1` (B9.3-03), validation `a2e85e4a` (B9.3-02)
- RL policy, finer choices per block: `2e7ea5ab` (B10.3-01), `ea4f2731` (B10.3-02), `08b1f0d1` (B10.3-03)
- Random search, same choices per block: `f4aa5677` (B10.3-04), `c56fd3da` (B10.3-05), `163c7dfe` (B10.3-06)
- RL policy at 600 evaluations: `e05fdd41` (B10.2-01), `5355b3bb` (B10.2-02), `5118eff2` (B10.2-03)
- Per-window rescoring: `results/B10.4.jsonl` (B10.4-01 to B10.4-09)

<!-- b10-table:end -->

`scripts/b10_table.py`

- **What went wrong.** The RL policy did learn: its typical choice improved steadily on the quick slice, while random search stayed flat. But on 64 windows, the differences between these configurations are about the size of the noise in measuring them, so the best of 300 is largely selected on noise, and doubling RL's evaluations did not help. RL picks were not reliably worse than random-search picks: one random seed beat every RL seed, and the other pairs were within noise.
- **What would change it.** Either a less noisy reward, or evidence that a better per-block allocation exists in this grid at all; B10 cannot separate the two. Step B12 in `docs/EXPERIMENTS.md` proposes a test of the first.
- **Why no greedy search baseline.** Greedy search over measured perplexity needs one full-model evaluation per block per option before it can make a single move. For models above 6B parameters, the scale this project targets, each of those evaluations would be expensive. This project studies settings in which full-model evaluations are scarce.

### 3. Qwen2.5-7B at a 2.5% budget

Section 2 is repeated on Qwen2.5-7B in BF16, its native precision, on a Colab L4 GPU (batch size 4). The uniform split that fills a 2.5% budget sets the centre of a 3 x 3 grid. RL, with the section 1 settings unchanged, and random search each add 150 evaluations per seed, over three seeds. Test was scored once per configuration. A single test score has no interval, so the seven validation picks (the uniform split and six searched picks) were then rescored with per-window losses (B14.1).

<!-- b11-table:begin (scripts/b11_table.py) -->

| Method | Test perplexity by seed (0 / 1 / 2) | Validation perplexity by seed | Held-out validation windows: perplexity change against the uniform split (positive = worse), 95% interval | BF16 exceptions used (MiB; budget 82.6) | Configurations evaluated per run |
|---|---|---|---|---|---|
| Uniform split that fills the budget (same in every block) | 9.673 | 10.295 | (reference) | 81.2 | 11 |
| RL policy, finer choices per block | 9.658 / 9.650 / 9.665 | 10.280 / 10.269 / 10.260 | -0.14% [-0.34, +0.06] / -0.25% [-0.45, -0.05] / -0.35% [-0.56, -0.13] | 73.9 to 82.2 | 11 + 150 |
| Random search, same choices per block | 9.661 / 9.683 / 9.691 | 10.266 / 10.287 / 10.292 | -0.28% [-0.48, -0.07] / -0.07% [-0.26, +0.12] / -0.01% [-0.20, +0.18] | 77.4 to 80.8 | 11 + 150 |
| Static saliency allocation | 9.728 | 10.341 | | 81.7 | 1 (no search) |
| Uniform W4A4, no exceptions | 56,442 | 54,557 | | 0.0 | 1 (no search) |
| BF16, no quantization (reference) | 8.962 | 9.617 | | | |

- Test rule, registered before the runs: RL wins if all three seeds score below 9.576 on test (the uniform split's 9.673 minus the larger of 1% and the RL seed spread); the uniform split wins if the best RL seed is at or above 9.673. All three RL seeds are below the uniform split, but none below 9.576, so the result is a **tie**.
- RL does not separate from random search on test: RL mean 9.658, random mean 9.679; the worst RL seed (9.665) is above the best random seed (9.661).
- Held-out rule (B14.1), registered after the test scores and before any per-window loss: RL's gain counts only if all three RL intervals lie below zero. 2 of 3 do, so **RL's gain is not established**. For random search, 1 of 3 do.
- Unlike TinyLlama in section 2, where all six picks were worse on held-out windows, every searched pick has lower held-out perplexity than the uniform split; the largest improvement is -0.35%.
- The intervals use the 448 validation windows that no search selected on, resampled in blocks of 10 consecutive windows; each B14.1 rescoring reproduced its validation score exactly.

Rows (`run_id`; the validation row each test row scores is in its `selected_from`):

- Uniform split: `578e6c41` (test), `b43bf105` (validation), `3cb85c65` (windows)
- RL policy: test `28877072`, `855e1e01`, `065a6f5f`; windows `87441c82`, `3b011e5d`, `25715421`
- Random search: test `b0efc3aa`, `ae9592da`, `6a5639eb`; windows `f1187f9f`, `6b925450`, `f9ec412b`
- Static saliency `72ff922b`, uniform W4A4 `30bc6502`, BF16 `e0165c1e` (test), `68cb6ff9` (validation)
- Steps: B11.1 to B11.3 and B14.1 in `docs/EXPERIMENTS.md`

<!-- b11-table:end -->

`scripts/b11_table.py`

**Limits.** Quantization is simulated (fake quantization), so there are no deployed memory or latency numbers. The activation exceptions are chosen per token at runtime, which adds a step at inference. TinyLlama 1.1B stands in for larger models because of compute limits; Qwen2.5-7B was run at one budget only, with 150 search evaluations per run instead of 300. The searched methods use only three seeds.

## Deadlines

| What | When |
|---|---|
| Poster PDF on Canvas (one per team) | **Wed Dec 2, 23:59** |
| Final report | Sun Dec 13, 23:59 |

## Reproduce the report and the demo

```bash
uv venv && uv pip install -e ".[model,rl,dev]"
scripts/reproduce.sh            # every report number, table and figure, the demo page and the PDF, from results/
scripts/reproduce.sh --list     # experiment steps that can be rerun on a GPU
scripts/reproduce.sh --rerun b14.1
```

The default run needs no GPU and takes under a minute. It recomputes every number in the report from the committed rows in `results/` (each traced to a `run_id` in `docs/EXPERIMENTS.md`), stops if any differs from the committed report, and then rebuilds the figures, `paper/main.pdf` (with `latexmk` or `tectonic`) and the demo. `--rerun STEP` reruns one step from `--list` on a Colab GPU, appends its rows to `results/` and rebuilds the report, which still cites the committed run_ids.

### Demo

Interactive demo website (in place of a demo video): <https://rlq-allocation-replay.stephxu700296.chatgpt.site/>. `docs/demo/replay.html` is an interactive replay of how each method spends the FP16 budget, layer by layer, for TinyLlama 1.1B and Qwen2.5-7B. At every layer it shows the options that layer had, what each costs in memory, which ones the budget blocked, and the option the method picked; for the TinyLlama RL policy it also shows the policy's own probability for each option, recovered by replaying its training exactly (B13.1). It is one self-contained page that opens in any browser, rebuilt from committed rows by `scripts/demo_replay.py`.

## Quickstart

```bash
uv venv && uv pip install -e ".[dev]"           # core + tests, no torch
.venv/bin/pytest -q                              # contract tests

# Full pipeline on the synthetic stub evaluator (no GPU)
.venv/bin/python scripts/run_search.py --method static --budget 0.05
.venv/bin/python scripts/run_search.py --method random --budget 0.05 --n 64
.venv/bin/python scripts/make_figures.py --allow-stub   # watermarked STUB
```

For model work (Colab Pro or a Mac with MPS): `uv pip install -e ".[model,rl,dev]"`, then pass `--evaluator torch` (e.g. `python scripts/run_search.py --method static --budget 0.05 --evaluator torch`; `python scripts/check_torch_evaluator.py` first checks its build path in-session and, on the rows' GPU type, the committed rows). Quantized perplexity depends on the GPU type and batch size: compare only rows scored in one environment; every row records its GPU and batch size.

### Reproduce the FP16 baseline (A1)

On a Colab GPU (the repo is private: upload a zip that includes `.git`, or clone with a token kept in Colab Secrets, never pasted in a cell):

```bash
pip install -e ".[model,dev]"
python -m pytest -q                                   # torch-gated tests are skipped without torch
python scripts/check_ppl_reference.py                 # independent reference, val only; expect PASS
python scripts/run_baselines.py --method fp16 --include-test   # appends to results/final_fp16.jsonl
python scripts/run_baselines.py --method uniform_w4a4           # A2: results/final_uniform_w4a4.jsonl
```

Expected FP16 TinyLlama perplexity (WikiText-2, 512-token non-overlapping windows, stream-start BOS only):
val_subset (first 64 windows) 8.8646, val 10.2214, test 10.0447. The harness is validated against an
independent Hugging Face implementation (`scripts/check_ppl_reference.py`, rows in
`results/final_fp16_sanity.jsonl`); there is no published number matched to our checkpoint, context
length and split, so we do not claim one. Numbers at 512 context are not comparable to published 2048-context figures.
`results/final_fp16.jsonl` is append-only; if a method has several rows for a split, use the latest by `timestamp`.

### Reproduce the calibration and the weight-path sweep (A6, A3)

On a Colab T4 (the C4 documents are streamed, so this needs network access; the committed index plus a token hash make the calibration data reproducible without committing text):

```bash
pip install -e ".[model,dev]"
python scripts/run_calibration.py            # about 3 min; refuses if the data hash differs from results/calib_c4_index.json
python scripts/check_calibration_overlap.py  # expect 0 shared 32-token runs (verbatim overlap) with WikiText val and test
python scripts/run_weight_path.py            # about 10 min per score per activation setting; resumes where it stopped

# Another calibration draw (written under calib_seed1/, which is gitignored), then AWQ scores from it.
# The sweep keys awq/act_only configs by calibration draw, so these are new rows, not skipped ones.
python scripts/run_calibration.py --seed 1 --out-root calib_seed1
python scripts/run_weight_path.py --scores awq --channel-scores calib_seed1/results/channel_scores_tinyllama.npz
```

```bash
python scripts/run_act_path.py               # A4: activation-outlier sweep (top-k vs per-layer random, 3 seeds), about 75 min on a T4 from an empty file (51 configs at ~90 s); resumes
python scripts/act_path_table.py              # A4 table with run_ids, bytes and budget fit
```

`run_act_path.py` appends to `results/final_act_path.jsonl` (per-token top-k outliers by |x| vs a per-linear-seeded random control and three mechanism controls, under W16A4, W4A4 and W4A4 plus 0.5% weight protection; it refuses to start if two evaluations of one config differ). `run_weight_path.py` appends to `results/final_weight_path.jsonl` and skips configs already there. Scores: `awq` (`mean|x| * ||W[:, c]||`, no scaling, Wanda-like), `act_only` (`mean|x|`, the AWQ criterion), `wnorm` (data-free), `random_layer` (seeded, independent per layer) and `random` (legacy shared-pattern control, needed only to regenerate the first committed rows). Every row is a diagnostic. Status and caveats of the A3 results are in [docs/WORKSTREAMS.md](docs/WORKSTREAMS.md).

## Layout

```
src/rlmpq/
  config.py        contract: model shape, QuantConfig, action grid, budgets
  memory.py        exception-byte accounting and feasibility
  evaluator.py     Evaluator protocol, StubEvaluator, TorchEvaluator (A5)
  results.py       results/runs.jsonl schema
  quant/           W4A4 fake quant and the two FP16 exception paths   (A)
  calib/           C4 calibration and salience statistics             (A)
  eval/            perplexity (A), HellaSwag and systems metrics      (C)
  rl/              gymnasium env and PPO                               (B)
  baselines/       static saliency and random valid search             (B)
scripts/           run_search.py, run_baselines.py, check_ppl_reference.py, make_figures.py
poster/            poster.tex and figures                              (C)
paper/             final report: main.tex (latexmk -pdf), numbers.tex from scripts/paper_numbers.py
docs/              proposal and WORKSTREAMS.md
```

## How we split the work

See [docs/WORKSTREAMS.md](docs/WORKSTREAMS.md): three blocks (quantization engine, search, evaluation and poster), the shared contract, open decisions, the day-by-day plan to the Dec 2 poster, and the rubric map.

**Working with coding agents.** [AGENTS.md](AGENTS.md) is the workflow every agent follows (Claude Code reads it through `CLAUDE.md`; Codex and Cursor read it directly): claim, plan, implement, verify, simplify, independent review, grader gate, push with a session summary. Anyone can push to `main` without approval; CI runs lint, tests and a stub smoke run on every push. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the system diagram.

**Claim before you code.** Every task is a GitHub issue. Before starting one, assign yourself (or comment `Claiming, <name>`) and write your name in the Owner column in WORKSTREAMS.md. If an issue is already claimed, ask in the issue instead of starting in parallel. Whoever picks up the first task: ask the other two to do the same. Full rules in [Claiming work](docs/WORKSTREAMS.md#claiming-work-read-before-starting-anything).

Rules that keep three people unblocked:

- Code against `Evaluator`, never against a model directly. Use `StubEvaluator` until `TorchEvaluator` exists.
- Every evaluated config goes to `results/runs.jsonl` through `log_result`. Figures read nothing else.
- Stub numbers never go on the poster. `make_figures.py` enforces this.
- The WikiText-2 test split is held out. Evaluate only final selected configs on it.
- Push to `main` directly, no approval needed. Pull first. Flag changes to `config.py`, `memory.py` or `evaluator.py` to the other two (a PR is the easiest way).

## Related work

FP16 protection of salient weight channels chosen by activation statistics is not new: LLM.int8() keeps outlier feature dimensions in higher precision [1], AWQ motivates scaling by showing that protecting about 1% of weight channels chosen by activation magnitude recovers most of the 4-bit loss [5], SpQR stores outlier weights in a sparse high-precision side structure [6], and Atom keeps outlier channels in higher precision for W4A4 serving [7]. GPTQ [8] and Wanda [9] are the standard calibration-based weight quantizer and a close relative of our `mean|x| * ||W[:, c]||` score. RL-driven per-layer precision or compression allocation is HAQ [10] and AMC [3]. Our weight path is a reimplementation of this known protection under a memory budget. The contribution under test is the joint allocation of one fixed budget across two exception types (weight channels and activation outliers) by a learned policy, evaluated by the weights-only and activations-only ablations.

## References

1. T. Dettmers et al. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS 2022.
2. G. Xiao et al. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. ICML 2023.
3. Y. He et al. AMC: AutoML for Model Compression and Acceleration on Mobile Devices. ECCV 2018.
4. P. Zhang et al. TinyLlama: An Open-Source Small Language Model. 2024.
5. J. Lin et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys 2024.
6. T. Dettmers et al. SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression. ICLR 2024.
7. Y. Zhao et al. Atom: Low-bit Quantization for Efficient and Accurate LLM Serving. MLSys 2024.
8. E. Frantar et al. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023.
9. M. Sun et al. A Simple and Effective Pruning Approach for Large Language Models (Wanda). ICLR 2024.
10. K. Wang et al. HAQ: Hardware-Aware Automated Quantization with Mixed Precision. CVPR 2019.
