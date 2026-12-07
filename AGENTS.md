# Agent instructions

Read by every coding agent on this repo (Claude Code via `CLAUDE.md`, Codex, Cursor). Edit this file only; `CLAUDE.md` imports it so the two cannot drift.

## Project

RL-guided mixed-precision quantization of TinyLlama 1.1B: W4A4 plus a fixed FP16 exception budget, split across 22 decoder blocks by a PPO policy. MIT 6.5940 final project. Poster PDF due Wed Dec 2 23:59, report Sun Dec 13 23:59. Grading rubric (10 points each): motivation, technical soundness, novelty, evaluation, poster, report, open source.

Read before any change: `README.md`, `docs/WORKSTREAMS.md`, `docs/ARCHITECTURE.md`, `docs/EXPERIMENTS.md`, and the GitHub issue you are working on.

## Commands

```bash
uv venv && uv pip install -e ".[dev]"          # add ,model,rl for torch work
.venv/bin/ruff check src scripts tests && .venv/bin/ruff format src scripts tests
.venv/bin/pytest -x --tb=short
.venv/bin/python scripts/run_search.py --method static --budget 0.05   # stub smoke run
```

## The loop (every issue, every agent)

1. **Claim.** The issue must be assigned to, or claimed by, the human you work for. If someone else claimed it, stop and tell your human.
2. **Plan.** Restate the issue's "done when", list files you will touch, and get your human's OK before writing code. If the plan touches `config.py`, `memory.py` or `evaluator.py`, stop: that is a contract change and needs the other two teammates.
3. **Implement.** Work on `main` or on a branch named after the issue (`a1-perplexity`, `b4-ppo`). `git pull --rebase` before you start and before you push. Conventional commits: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `exp:` (experiment runs/results).
4. **Verify.** Run ruff and pytest after every change. New code needs tests; numerical code needs the sanity checks below. Then run the stub smoke command.
5. **Simplify.** Before pushing, run `/simplify` (Claude Code) or an equivalent pass: remove dead code, duplicated logic and needless abstraction. Right-size it: on diffs under ~50 lines a quick self-review is enough.
6. **Independent review.** A fresh agent with no memory of the implementation reviews the diff cold: `/code-review` (Claude Code), `/review` (gstack) or `codex review`. Give it the issue and the diff, not your conclusions. Fix what it confirms.
7. **Grader gate.** For any change that produces results or changes the method, spawn one adversarial agent that role-plays a 6.5940 grader and a NeurIPS reviewer. It attacks the change on technical soundness (test-split leakage, unmatched budgets or calibration data, memory accounting that does not match the code), evaluation (seeds, baseline fairness, matched evaluation counts), and claims vs evidence. Output at most 5 findings ranked by grade risk, each with a concrete fix. Merge only when no finding would cost rubric points.
8. **Writing review.** For any text a reader outside the team sees (poster, report, README, figure titles and captions), run an independent proofread with Codex CLI if it is installed: `codex exec -s read-only -C . "<prompt>"`. Its job is to catch the writing patterns of the agent that drafted the text (telegraphic labels such as "As run:" or "So:", stock phrasing, padded or formulaic sentences, grammar slips), not to rename project vocabulary. It returns old -> new replacements only; the calling agent applies them and never lets them retype a number: every number stays a macro from `poster/numbers.tex` or a value drawn from committed rows. Without Codex, use a fresh agent with the same prompt.
9. **Push.** Anyone can push to `main` directly; no approval needed. Put `Closes #<issue>` and the session summary below in the commit message body. For contract-file changes, open a PR and tag the other two so they see it.
10. **Update `docs/ARCHITECTURE.md`** whenever a module, data flow or interface changes.

## Session summary (goes in the commit message body or PR description)

For each major code block written:
- **Why it works:** the intuition, in two or three sentences.
- **How it could break:** inputs, shapes, devices or future changes that would make it wrong.
- **Simplify:** whether the logic could be shorter or faster.
- **Compute cost:** time per evaluation on the Colab GPU used, and what breaks if we scale to 10x more configs or seeds.

## Research integrity (hard rules)

- Never type a result by hand into the poster, report or README. Every number traces to a `run_id` in a committed `results/final_*.jsonl`, or in a step file `results/<step>.jsonl` registered in `docs/EXPERIMENTS.md`.
- Every experiment step and run gets a numbered ID (`B8.3`, `B8.3-01`) registered in `docs/EXPERIMENTS.md` before it starts. Name files, Colab sessions and notes by ID, not by keyword.
- Never evaluate on the WikiText-2 **test** split during search or tuning. Test is for final selected configs, once each.
- Stub evaluator numbers never leave the repo. `make_figures.py` refuses them by default; do not bypass that for anything shared.
- Every method compared in a table uses the same calibration data, budget, evaluation windows and evaluation count.
- Fix seeds and log them. A result with one seed is labelled "1 seed" wherever it appears.
- Report negative results honestly. A null result with a clear explanation scores; a hidden one does not.

## Numerical sanity checks (quant and eval code)

- `weight_frac = act_frac = 0` reproduces uniform W4A4 exactly.
- Raising either fraction never increases memory accounting and should not raise perplexity on average.
- Fake-quantized tensors take at most 2^bits distinct values per group (weights) or per token (activations).
- FP16 perplexity on WikiText-2 is in the published range for TinyLlama at our context length before trusting anything quantized.
- `memory.exception_bytes(cfg)` matches the bytes actually allocated by `QuantLinear` within 1%.

## Never

- Commit model weights, checkpoints, datasets, API keys or Colab tokens (`.gitignore` covers the usual paths; check `git status` anyway).
- Force-push or rewrite history on `main` (GitHub blocks it). Push red CI and leave it: fix or revert the same day.
- Download TinyLlama or datasets into the repo directory. Use the Hugging Face cache.
- Silently change the action grid, budgets, splits or memory accounting. Those are team decisions with issues (`decision` label).
