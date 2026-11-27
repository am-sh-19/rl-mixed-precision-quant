# RL-Guided Mixed-Precision Quantization

MIT 6.5940 (TinyML and Efficient Deep Learning) final project. Team Quantum Waiters: Steph Xu, Amar Shah, Taylor Pearlman.

TinyLlama 1.1B is quantized to 4-bit weights and activations (W4A4): the 154 decoder-block linears, by fake quantization (no kernel, so no deployed memory or latency numbers); embeddings, `lm_head`, attention matmuls and the KV cache stay FP16. A fixed FP16 exception budget, 5% or 10% of W4A4 weight memory, protects salient weight channels and activation outliers. A reinforcement-learning policy decides how to split that budget across the 22 decoder blocks. We compare it against static-saliency and random allocations at the same memory cost.

**Research question:** under a fixed FP16 exception-memory budget, does a joint RL allocation of salient weight channels and activation outliers give lower WikiText-2 perplexity than static-saliency and random allocations?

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

For model work (Colab Pro or a Mac with MPS): `uv pip install -e ".[model,rl,dev]"`, then pass `--evaluator torch` once A5 lands.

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

## References

1. T. Dettmers et al. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS 2022.
2. G. Xiao et al. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. ICML 2023.
3. Y. He et al. AMC: AutoML for Model Compression and Acceleration on Mobile Devices. ECCV 2018.
4. P. Zhang et al. TinyLlama: An Open-Source Small Language Model. 2024.
