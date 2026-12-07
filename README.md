# RLQ: RL-Guided Mixed-Precision Quantization

MIT 6.5940 (TinyML and Efficient Deep Learning) final project. Team Quantum Waiters: Steph Xu, Amar Shah, Taylor Pearlman.

TinyLlama 1.1B is quantized to 4-bit weights and activations (W4A4): the 154 decoder-block linears, by fake quantization (no kernel, so no deployed memory or latency numbers); embeddings, `lm_head`, attention matmuls and the KV cache stay FP16. A fixed FP16 exception budget, 5% or 10% of W4A4 weight memory, protects salient weight channels and activation outliers. A reinforcement-learning policy decides how to split that budget across the 22 decoder blocks. We compare it against static-saliency and random allocations at the same memory cost.

**Research question:** under a fixed FP16 exception-memory budget, does a joint RL allocation of salient weight channels and activation outliers give lower WikiText-2 perplexity than static-saliency and random allocations?

## Results: RL against matched random search at a 5% budget

The RL policy starts from the best even split of the budget and moves each block's weight and activation exceptions at most one step up or down the grid. Random search draws from exactly the same choices under the same spending cap. Each search evaluates 300 distinct configurations on a quick slice of the validation split (its first 64 windows), keeps the best one, reports it on the full validation split, and scores that same configuration once on the WikiText-2 test split. Static saliency and uniform W4A4 involve no search. Each searched run uses one seed, and each searched method has three runs. All test rows were scored in one Colab session (T4 GPU, batch size 8). What each run changed is in `docs/EXPERIMENTS.md` (steps B8 and B9).

<!-- b9-table:begin (scripts/b9_table.py) -->

| Method | Test perplexity by seed (0 / 1 / 2) | Test mean | Validation mean | FP16 exceptions used (MiB; budget 24.54) | Configurations evaluated per run |
|---|---|---|---|---|---|
| RL policy, settings frozen after tuning | 11.086 / 11.099 / 11.069 | 11.085 | 11.249 | 24.29 to 24.54 | 300 |
| Random search, same choices per block | 11.290 / 11.305 / 11.337 | 11.311 | 11.482 | 23.55 to 24.46 | 300 |
| Static saliency allocation | 11.785 | 11.785 | 11.979 | 24.38 | 1 (no search) |
| Uniform W4A4, no exceptions | 196.277 | 196.277 | 205.404 | 0.00 | 1 (no search) |
| FP16, no quantization (reference) | 10.045 | | 10.221 | | |

- Test mean, random search minus RL: 0.226 (validation: 0.233). Worst RL seed 11.099, best random seed 11.290.
- RL seeds not used to choose the settings (1, 2): test mean 11.084.
- Share of the static-to-FP16 test gap closed: RL 40%, random search 27%.
- Tuning before the settings were frozen (B8): 9 RL runs, 2614 configurations evaluated in total.
- Best quick-slice perplexity found by each search (the score it selects on): RL 9.729 / 9.730 / 9.734; random search pooled over its 3 runs (900 configurations): 9.875.

Rows (`run_id`; the validation row each test row scores is in its `selected_from`):

- RL policy, settings frozen after tuning: `42bdd638` (B9.2-01), `2aeb110c` (B9.2-02), `1e05869e` (B9.2-03)
- Random search, same choices per block: `d25e346d` (B9.2-04), `03f9ca11` (B9.2-05), `e82fcd5c` (B9.2-06)
- Static saliency allocation: `0e502ee6` (B9.2-08)
- Uniform W4A4, no exceptions: `d3167a8e` (B9.2-07)
- FP16: `a55147c9` (test), `d9ca6d99` (validation)

<!-- b9-table:end -->

The block above is generated from the committed rows by `scripts/b9_table.py`, and a test fails if it drifts from them.

- **RL beats random search on every seed**, on the test split and the validation split.
- **The RL seeds not used for tuning reach a comparable test mean.** Seed 0 is the tuning run whose settings won; seeds 1 and 2 were not used to choose them.
- **RL used additional evaluations during tuning,** which random search did not receive. Pooling all three random-search runs still does not reach the best quick-slice score of any single RL run.
- **Budget use differs slightly.** Two random-search picks left part of the budget unspent (exceptions column).
- **Why no greedy search baseline.** Greedy search over measured perplexity needs one full-model evaluation per block per option before it can make a single move. For models above 6B parameters, the scale this project targets, each of those evaluations would be expensive. This project studies settings in which full-model evaluations are scarce.

**Limits.** Quantization is simulated (fake quantization), so there are no deployed memory or latency numbers. The activation exceptions are chosen per token at runtime, which adds a step at inference. TinyLlama 1.1B stands in for larger models because of compute limits. The searched methods use only three seeds.

## Deadlines

| What | When |
|---|---|
| Poster PDF on Canvas (one per team) | **Wed Dec 2, 23:59** |
| Final report | Sun Dec 13, 23:59 |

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
