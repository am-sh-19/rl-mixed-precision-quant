# Workstreams

Three parallel blocks, one per person. Each block can start today against the stub evaluator; the only hard dependency is that B and C swap in A's real evaluator on **Mon Nov 30**.

## Claiming work (read before starting anything)

GitHub issues are the source of truth for who is doing what. The goal is that no two of us ever build the same thing.

1. **Before you start a task, claim its issue.** Assign yourself, or comment `Claiming, <your name>` if you are not yet a collaborator.
2. **Write your name in the Owner column** of the task table below, in your first commit for that task, or as its own one-line commit.
3. **Check before you start.** If an issue already has an assignee or a claim comment, it is taken. Ask in the issue before touching it.
4. **Link your work.** Push straight to `main` (no approval needed) and put `Closes #<issue>` in the commit message so the issue closes itself.
5. **Blocked or dropping a task?** Say so in the issue and remove your name, so someone else can pick it up.
6. **New work that is not in an issue?** Open an issue first, then claim it.

Whoever picks up the first task: post in the group chat asking Steph and Taylor to claim their tasks the same way, and point them to this section.

| Block | Owner | Scope | Poster sections owned |
|---|---|---|---|
| **A: Quantization engine** | _TBD_ | TinyLlama, W4A4 fake quant, both FP16 exception paths, calibration stats, real evaluator | Method: the two exception paths (figure) |
| **B: Search** | _TBD_ | RL env, PPO, static and random baselines, controller | Method: RL formulation (figure) |
| **C: Evaluation and poster** | _TBD_ | HellaSwag, latency and memory, figures, poster build, submission | Title, motivation, experimental design, results, next steps |

## The contract

Everything crosses the seam in [`src/rlmpq/config.py`](../src/rlmpq/config.py) and [`src/rlmpq/evaluator.py`](../src/rlmpq/evaluator.py):

- `QuantConfig`: budget plus one `LayerAlloc(weight_frac, act_frac)` per decoder block (22).
- `Evaluator.evaluate(cfg, split) -> EvalResult(ppl, exception_bytes, latency_ms, ...)`.
- `Evaluator.salience() -> SalienceStats` (per-layer weight and activation salience).
- `results/runs.jsonl`: one `RunRecord` per evaluated config. Figures read only this.

`StubEvaluator` returns synthetic numbers with the same interface. Stub rows are tagged and `make_figures.py` refuses them unless `--allow-stub`, which also watermarks the output. Stub numbers never go on the poster.

Contract changes affect all three blocks, so tell the other two first (a PR tagging them is easiest).

## Block A: Quantization engine

Critical path. B and C are blocked on A5 for real numbers.

| # | Task | Owner | Done when | Target |
|---|---|---|---|---|
| A1 | Load TinyLlama; WikiText-2 ppl harness (`eval/perplexity.py`); FP16 baseline | Taylor | FP16 val and test ppl logged as `method=fp16` | Fri 11/27 |
| A2 | Uniform W4A4 fake quant (`quant/fake_quant.py`) | Taylor | `uniform_w4a4` ppl logged; time per val_subset eval measured on Colab | Fri 11/27 |
| A3 | FP16 salient weight-channel path (`quant/qlinear.py`) | Taylor | ppl drops as `weight_frac` rises, uniform across layers | Sat 11/28 |
| A4 | FP16 activation-outlier path | Taylor | ppl drops as `act_frac` rises, uniform across layers | Sun 11/29 |
| A5 | `TorchEvaluator` wiring `apply_config` + ppl | Taylor | `run_search.py --evaluator torch --method static` runs | Sun 11/29 |
| A6 | Calibration stats on 128 x 512 C4 seqs (`calib/salience.py`) | Taylor | `results/salience_tinyllama.json` committed | Sun 11/29 |

**Findings from A2 for A3, A5, C4 and the contract** (uniform W4A4 is 20.1x FP16 on val; W4A16 is 1.10x, W16A4 is 14.65x):

- The 2x2 on val (ppl): FP16 10.22, W4A16 11.22, W16A4 149.7, W4A4 205.4. Weight quantization alone costs about 1 ppl (with perfect activations) but is worth about 56 ppl when activations stay 4-bit (205.4 vs 149.7). The two single-side gains sum to more than the total gap, so the sides interact strongly; do not read "1 ppl" as the weight headroom at a 5-10% budget. Activations dominate the gap, so the "joint allocation" claim is a hypothesis with a null to report ("activation-only RL matches joint RL"), not a given. The weight/activation exchange rate depends on `REF_TOKENS` (decision A-2): sweep it.
- `QuantLinear` keeps only the quantized weight, and `apply_uniform_quant` mutates in place. A3 needs the FP16 channels and A5 must re-quantize per config: keep the FP16 weight in `QuantLinear` or deep-copy a cached FP16 model. Do not build `apply_config` on re-calling `apply_uniform_quant`.
- `QuantLinear` treats `w_bits` / `a_bits` of 16 as "leave unquantized" (diagnostics only). `memory.py` ignores bits (decision A-2) and `config.py` never defined 16; if that convention stays, document it in `config.py` with the other two.
- The three FP16 rows from the rerun (commit e70eb1e) record `w_bits=4, a_bits=4` in `config`, written by the pre-A2 script. They are FP16 (`meta.dtype=float16`). The file is append-only, so it is not rewritten.

Decisions A must make and write into the code: **A-1** checkpoint (base 3T vs chat), **A-2** memory accounting in `memory.py` (especially how activation-path bytes count against the budget), **A-3** whether protected channels are removed from the 4-bit path or added as a correction, **A-4** size of `val_subset` (sets how many configs the search can afford).

**A-3 decided (A3):** protected input channels keep their exact FP16 weight columns and are excluded from every quantization group's min/max (so outliers do not stretch the others' scale); the tensor stays dense and their input activations stay 4-bit. The only extra memory is the FP16 sidecar (out_features x 2 B per channel) plus an int32 index, which is exactly what `memory.py` counts, so `memory.py` is unchanged. `QuantLinear.exception_bytes()` is asserted against `memory.exception_bytes` (tests, and at runtime in the sweep). Channel scores are pluggable (`quant/channels.py`): A3 uses data-free column norms and a random control; A6 adds AWQ-style scores. Protecting a channel's activations in FP16 would be a separate, uncounted memory cost and was not chosen.

**A6 definitions (confirm for decision B-3, the static baseline):** channel score = `mean|x| * ||W[:, c]||` over the 128 x 512 C4 calibration tokens (AWQ-style). `SalienceStats.weight[l]` = mean over the layer's 7 linears of the share of score mass in the top 1% of channels (how much protecting them buys); `SalienceStats.act[l]` = mean over the 7 linears of the per-token max/mean ratio of activation magnitudes (what a per-token 4-bit scale pays for the largest value); both normalized to mean 1 over layers. Extra evidence per linear is in `results/act_outliers_tinyllama.json`. The C4 recipe (document indices, offsets, token hash) is committed in `results/calib_c4_index.json`; the text is not.

**A3 status (corrected after the grader gate; this replaces the earlier "plateau after 0.5%" wording).**

- Mechanism: with activation-aware scores the benefit is monotone in `weight_frac` at W4A16 (val 10.648 / 10.640 / 10.595 / 10.549 vs 11.219 uniform), and selection carries the effect (the shared-pattern random control does nothing there).
- At W4A4 there is **no monotone trend in the fraction**. AWQ-style val: 172.58 / 178.10 / 177.32 / 174.10 (0.5% / 1% / 2% / 4%); val_subset: 141.28 / 141.86 / 140.03 / 137.99. The two proxies disagree on the best fraction (0.5% on val, 4% on val_subset), there is one deterministic run from one calibration draw, and no error bars, so differences of about 5 ppl are not shown to be signal. The strict A3 done-when ("perplexity drops as `weight_frac` rises") is therefore met at W4A16 only.
- **Two normalizations of the W4A4 gain** (val, 0.5% fraction, the best of four picked on val, so optimistic): 32.8 of the 195.2 ppl excess over FP16, i.e. **17%** of the total gap; 59% of the gap to the W16A4 diagnostic (149.7), which is not a real configuration. Quote the 17% figure first.
- Proxy fidelity (Spearman of val_subset vs val over the 21 sweep configs): 0.98 at W4A16, **0.73 at W4A4** (0.93 without the legacy shared-pattern random rows). The RL reward uses val_subset, so settle decision A-4 with this in mind.
- **Naming.** The sweep's `awq` score is `mean|x| * ||W[:, c]||` with no scaling or folding (Wanda-like); the AWQ criterion proper is activation magnitude alone, run as `act_only`. Report both.
- **Erratum.** All `weight_path_awq` rows (and every row of the first sweep) carry the note "A3 diagnostic, data-free scores". That text is wrong for the `awq` rows, which use C4-calibrated scores; the file is append-only, so `config.meta.score` is the authority. The committed `weight_path_random` rows used a shared channel pattern (below); `random_layer` replaces it.
- **Unmatched calibration data.** Uniform RTN, the g64 baseline, weight-norm and random use no calibration data; AWQ uses 128 x 512 C4 tokens (measured: no verbatim overlap, i.e. zero shared 32-token n-grams with WikiText val or test, `scripts/check_calibration_overlap.py`; the same text reformatted, as WikiText's ` @-@ ` tokenization does, would not be caught, so say "no verbatim overlap", not "decontaminated"). Every comparison table needs a "calibration data" column. The fair g64 comparison is g64 (28.9 MiB, over the 5% budget of about 24.5 MiB) against the largest AWQ fraction that fits the budget (1%, 18.1 MiB, val 178.1) as well as the 0.5% point.
- **Novelty and budget.** The weight path is a reimplementation of known FP16-outlier protection (README related work); the claim is the RL split of one budget across two exception types, tested by the B7 ablations. The best W4A4 weight fraction (about 0.5%, 9 MiB) is far below the 5% budget, so methods must be allowed to underspend (report ppl against bytes, do not force every method to spend the full budget). Per-layer score concentration (share of score mass in the top 1% of channels, mean over the layer's 7 linears) is 29% in layer 0, 16% in layer 1, 11% in layer 2 and about 5% elsewhere, so a static baseline that funds only layers 0-2 will be strong; RL has to beat it. Add "RL vs best uniform fraction vs concentrate-in-layers-0-2" to the planned tables.
- Open for the next round: the per-layer `random_layer` rows, `act_only` rows, AWQ across 3 calibration draws, and a reproduction of the committed AWQ rows at the final commit (steps in the README).

**Caveat on the committed A3 random rows:** `weight_path_random` (3 seeds) used a shared pattern: the same channel indices in every linear of the same width, so it is a correlated, high-variance control and its W4A4 spread (188-226 at 2%) overstates random-selection noise. The sweep now has `random_layer` (seed mixed with the layer key, independent per linear); use those rows for the control once they are run. The `awq`, `wnorm` and `none` rows are unaffected.

**Open design points from the A3/A6 reviews (for A5, A4 and B-3):**

- **A5 shape.** `apply_uniform_quant(weight_frac, scores_fn)` applies one fraction to every layer; A5 needs `apply_config(model, cfg, scores)` reading `cfg.allocs[layer]`. The stub's `channel_scores[layer][linear_name]` docstring is stale: the real table is flat, keyed like `model.layers.3.self_attn.q_proj` (`calib.salience.load_channel_scores`, `quant.channels.table_scores`). Make `apply_config` the single builder and `apply_uniform_quant` a one-line uniform config; thread A4's `act_frac` through the same path.
- **No FP16 weight kept.** `QuantLinear` keeps only the dense override weight, so it cannot be re-quantized in place. The sweep avoids a full copy with `copy_sharing_block_linears` (shares the never-mutated block linears, 1.9 GB; copies the rest, about 0.26 GB, mostly the embeddings and the untied `lm_head`). A4 needs the original weight again (`deq(W)` on outlier activations), which is a reason to keep it in A5. `weight_sidecar` (FP16 columns plus int32 index) exists only so `exception_bytes()` is measured, not computed; the sweep's measured-vs-`memory.py` check catches shape and rounding errors but not a wrong accounting formula.
- **Per-layer `SalienceStats` is nearly flat outside layers 0-2** (act 3.99 / 3.78 / 1.83, then 0.54-0.80; weight 4.06 / 2.27 / 1.50, then about 0.7). As an RL state feature 19 of 22 layers look alike, and a static baseline built on it just funds the first layers. The per-token max/mean ratio is dominated by a position-0 outlier and says nothing about what a protected channel buys. Before B4 trains on it (decision B-3), consider a rank- or log-normalized version, or a direct "error with and without protecting the top-k" measure.
- **`SalienceStats` lives in `evaluator.py`** (contract file) while calibration produces it; `calib/salience.py` imports it only for typing to avoid the cycle once `TorchEvaluator` imports calibration. Moving it to a neutral module would be a contract change for all three of us.
- **Committed artifacts:** `channel_scores_tinyllama.npz` (2.8 MB) also stores per-channel mean activations (`actmean:`) that no code reads back; dropping them roughly halves the file at the cost of a Colab regeneration.

## Block B: Search

| # | Task | Owner | Done when | Target |
|---|---|---|---|---|
| B1 | Review `rl/env.py` state, action, clipping, reward | _unclaimed_ | Env tests pass; reward and state documented on poster | Fri 11/27 |
| B2 | Static-saliency baseline (`baselines/search.py`, greedy implemented) | _unclaimed_ | Confirmed or replaced; definition written for the poster | Fri 11/27 |
| B3 | Random valid baseline (implemented) | _unclaimed_ | Number of trials matched to RL's evaluation count | Sat 11/28 |
| B4 | MaskablePPO training (`rl/train_ppo.py`) | _unclaimed_ | RL beats random on the stub at 5% budget | Sun 11/29 |
| B5 | Controller: config cache by `cfg.key()`, checkpoint/resume, retry, promote top-k to full val | _unclaimed_ | A Colab disconnect does not lose a run | Sun 11/29 |
| B6 | Swap in `TorchEvaluator`; run random and static at 5%, short RL run | _unclaimed_ | Real rows in `runs.jsonl` | Mon 11/30 |
| B7 | Ablations: RL weights-only, RL activations-only | _unclaimed_ | After poster | Dec 4-10 |

Decisions: **B-1** one action per block vs per linear, **B-2** latency weight in the reward, **B-3** definition of static saliency.

## Block C: Evaluation and poster

| # | Task | Owner | Done when | Target |
|---|---|---|---|---|
| C1 | Poster build (`poster/poster.tex`), fill motivation, method text, experimental design from the proposal | _unclaimed_ | Compiles to PDF with literal placeholders where results go | Fri 11/27 |
| C2 | HellaSwag via lm-eval-harness (`eval/hellaswag.py`) | _unclaimed_ | FP16 HellaSwag logged | Sun 11/29 |
| C3 | Latency, tokens/s, peak memory (`eval/systems.py`) | _unclaimed_ | FP16 and W4A4 measured on one Colab GPU type | Sun 11/29 |
| C4 | Figures (`scripts/make_figures.py`) | _unclaimed_ | Main results figure from real rows | Mon 11/30 |
| C5 | Method figures with A and B (two exception paths, RL loop) | _unclaimed_ | In the poster | Sat 11/28 |
| C6 | Content freeze, export PDF, submit to Canvas | _unclaimed_ | Submitted | **Tue 12/1** (deadline Wed 12/2 23:59) |

Reference rows for C4: FP16 and uniform W4A4 live in `results/final_fp16.jsonl` and `results/final_uniform_w4a4.jsonl`, with `budget_frac=0.0` (budget-independent). `make_figures.py` reads one file (`runs.jsonl`), builds one figure per distinct `budget_frac` (it would emit a stray `pareto_0pct`), and draws the first `is_final` `uniform_w4a4` row. Make it read the final files, skip budget 0 when enumerating figures, and pick reference rows by split (fp16 is final on `test`, uniform_w4a4 on `val` until its test row is scored).

Figure note for C4: every method spends close to the full budget, so a scatter of ppl vs exception memory collapses into one column (the stub run shows it). The main figure should be a dot plot of ppl by method at each budget, with uniform W4A4 and FP16 as reference lines.

## Timeline

Today is Thu 11/26 (Thanksgiving). The proposal's dates assumed work started 11/18, so this compresses its first four milestones into five days.

| Date | A | B | C |
|---|---|---|---|
| Fri 11/27 | A1, A2 | B1, B2 | C1 |
| Sat 11/28 | A3 | B3, B4 | C5 |
| Sun 11/29 | A4, A5, A6 | B4, B5 | C2, C3 |
| Mon 11/30 | Support integration | B6 | C4. **Content freeze 9pm** |
| Tue 12/1 | Review | Review | Export, submit PDF |
| Wed 12/2 | | | Canvas deadline 23:59 |
| Dec 3-13 | Full runs, ablations, final report (due Dec 13 23:59) | | |

## What counts as "early findings" for the poster

Aim for under 20% of the final result set, all from the real evaluator:

1. FP16 vs uniform W4A4 perplexity: the size of the gap we are trying to close.
2. Each exception path alone at a uniform allocation: evidence that both paths help.
3. Static saliency vs random at 5% budget.
4. RL, if a short run finishes. Label it preliminary with seed count.

Everything else (10% budget, ablations, HellaSwag on all methods, multiple seeds) goes in the experimental design section as planned work.

## Rubric map (70 points, 10 each)

| Criterion | Where it is won |
|---|---|
| Motivation | Poster opening: W4A4 gap and why a fixed FP16 budget is hard to allocate |
| Technical soundness | Held-out splits, matched budgets, memory accounting stated explicitly |
| Novelty | Joint allocation of two exception types by RL; the ablations prove it is joint |
| Evaluation | Matched baselines, search cost, honest latency for a reference implementation |
| Poster | One point per panel, real numbers only |
| Written report | Dec 13 |
| Open source / demo | This repo: README quickstart reproduces every number |
