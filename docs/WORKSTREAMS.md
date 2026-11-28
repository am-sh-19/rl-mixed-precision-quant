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

**A-4 decided (A4), activation path:** per token and per linear input, the `round(act_frac * in_features)` channels with the largest |x| stay exact (FP16) and are left out of that token's 4-bit scale, which is computed from the remaining channels; the kept values multiply the same dequantized 4-bit weights, so the result equals `Q4(x_inlier) W^T + x_outlier W^T` and the forward does one matmul on the merged input. Runtime memory is the FP16 values plus int32 indices per token, charged by `memory.py` at `REF_TOKENS = 512` per linear; `QuantLinear.activation_exception_bytes` counts the stored tensors for a 512-token probe and a test checks it against `memory.py` for all 7 TinyLlama shapes. A seeded random per-token control isolates what magnitude-based selection is worth; its seed is mixed with the linear's index (`random_layer`), because one seed for every linear gave same-width linears the same random channels (the first 62 rows used that shared seed, method `act_path_random`, kept as legacy). Decision A-2, activation sharing: q/k/v share one input and gate/up share one input, but `memory.py` charges all 7 linears, so the activation path is over-charged by about 1.5x in bytes (17,920 charged input channels per layer against 11,776 if the shared inputs were stored once). This is kept (conservative, no contract change); say it when comparing budgets. Uniform activation fractions cost (22 layers, per-linear accounting): 0.005 = 5.7 MiB (23% of the 5% budget, 12% of 10%), 0.01 = 11.3 MiB (46% / 23%), 0.02 = 23.1 MiB (94% / 47%), 0.04 = 46.2 MiB (188% / 94%) against budgets of 24.5 MiB (5%) and 49.1 MiB (10%). `scripts/run_act_path.py` runs the sweep (determinism check first: GPU `topk` tie-breaking is not guaranteed stable); rows are diagnostics.

**A4 status (first sweep: 62 diagnostic rows, commit 6d063be, T4; every number below is printed with its run_ids by `python scripts/act_path_table.py`, which also shows the bytes at longer contexts).**

- **What the rows show.** At W4A4 (val 205.4, FP16 10.22) keeping the top 0.5 / 1 / 2 / 4% of channels per token exact and out of the scale gives val 13.64 / 12.35 / 11.82 / 11.55 (run_ids ea18c2cc, adfa4bde, 9370eb05, f46b2e2e); with 0.5% AWQ weight protection 12.50 / 11.58 / 11.11 / 10.94 (caa66518, c8811bf4, ccc3ba91, 6fb7b33d); at W16A4 (149.7) 11.80 / 11.00 / 10.61 / 10.46. The done-when (ppl falls as `act_frac` rises) holds in every top-k series on both splits. The legacy shared-seed random control (1 seed) was not monotone on val_subset and is superseded by `random_layer` below.
- **Noise floor is small here.** Top-k at W4A4 for fractions 0.0100 to 0.0108 spans val 12.26 to 12.35 (under 1%), unlike the ~4% of the unprotected-activation regime, so differences of a few percent between top-k configs are resolvable. These four extra points come from `--fracs`, not the default invocation.
- **Budget feasibility (5% = 24.5 MiB, 10% = 49.1 MiB).** Rows over budget are not results: top-k 4% (46.2 MiB) misses 5%, and `w4a4_awq` at 2% (32.2 MiB) and 4% (55.3 MiB) miss 5%, 4% also 10%. The best budgeted rows at 5% are `w4a4_awq` 1% (20.4 MiB, val 11.58) and W4A4 top-k 2% (23.1 MiB, 11.82). Marginal returns at W4A4: act 0.5% to 1% buys 1.29 ppl for 5.7 MiB; 0.5% weight protection on top of 0.5% act buys 1.14 ppl for 9.1 MiB; on top of 4% act it buys 0.61. This is the one piece of evidence for a non-trivial joint allocation.
- **Do not claim "same budget" or "activations are 12x more byte-efficient".** The activation path is runtime memory charged at `REF_TOKENS = 512`, batch 1; the weight sidecar is a fixed cost. At 4,096 tokens the same 0.5% top-k costs 45.4 MiB (the whole 10% budget) and at 32,768 tokens 363 MiB, so the exchange rate flips with context. A static calibrated channel set (control `static`) stores values only and would cost far less per token; whether per-token selection is worth its runtime cost is what that control decides. Report ppl against bytes at a stated `REF_TOKENS`.
- **Controls (second sweep, commit 9f66e5d, 1 seed each, W4A4 val; deterministic evaluation, so no seed spread).** Top-k 13.64 / 12.35 at 0.5% / 1% (ea18c2cc, adfa4bde). `exact_only` (top-k exact, scale still includes them) 182.13 / 159.68 (34e64bd7, d4b34e0e): almost no gain over 205.4. `scale_only` (top-k out of the scale but quantized and clipped) 9087.68 / 11451.66 (1948d915, 76c456b5): far worse than no protection. `static` (same k channels for every token, A6 `actmean`) 44.36 / 32.16 (d67e3da9, f4a5d0a5). Reading: the gain needs both parts, per-token magnitude selection that removes the outliers from the scale and keeps them exact. Either alone fails, and a fixed calibrated set recovers only part of it (44 vs 13.6 at 0.5%). So claim "dynamic per-token outlier channels, exact and out of the scale"; do not claim "FP16 exceptions per se" or that static channels suffice. `static` stores values per token and indices once (1.9 / 3.8 MiB at 512 tokens, 15.2 / 30.4 at 4,096), which memory.py does not model; it is a diagnostic control, not a budgeted config.
- **random_layer (3 seeds, independent per linear) replaces the legacy shared-seed control.** W4A4 val means 190.49 +-1.14 / 187.93 +-2.75 / 172.79 +-0.79 / 154.38 +-1.57 at 0.5 / 1 / 2 / 4% against 205.4 uniform; W4A4+AWQ 169.92 / 164.75 / 154.89 / 138.96; W16A4 144.58 / 142.55 / 133.69 / 119.59 against 149.7 (run_ids in the table). Random selection helps a little and monotonically, but is 10 to 15x worse than top-k at every fraction.
- **Caveats.** The byte check validates the stored representation against `memory.py`, not the accounting formula itself. The weight-protected setting uses one calibration draw. The legacy `act_path_random` rows (shared seed) stay in the append-only file; quote `random_layer`. Controls are 1 deterministic run each. Dynamic per-token outlier handling is the same family as LLM.int8() and Atom; it is a baseline here, not a contribution. A null result to report if it holds: activation-only allocation matching the joint allocation under this accounting.
- **To reproduce the new rows:** `python scripts/run_act_path.py --selects random_layer` (seeds 0 1 2, all three settings, 36 new configs, about 55 min), then `python scripts/run_act_path.py --settings w4a4 --fracs 0.005 0.01 --selects scale_only exact_only static` (6 configs, about 10 min). Resume keys include the calibration hash, so the AWQ and static rows cannot silently mix draws.

**A5 status (done; T4, commit fd27deb).** `TorchEvaluator` (`eval/torch_evaluator.py`) builds each config with `apply_config` from one cached FP16 model. `scripts/check_torch_evaluator.py` reproduced the committed A2/A4 rows exactly on a T4, the GPU that produced them (val_subset / val): uniform W4A4 161.2093 / 205.4044, W4A4 + 0.5% top-k activations 11.6917 / 13.6424, 0.5% AWQ weights + 0.5% activations 10.7386 / 12.5023. **This holds on that GPU type and batch size only.** A quantized model's perplexity is deterministic in one session but moves with the GPU type and the batch size (4-bit rounding amplifies half-precision differences): for batch size, `results/final_env_sensitivity.jsonl` measures it on a T4 (batch 1 against 8, val_subset: +2.56% for uniform W4A4, +0.20% and +0.33% with activations protected; run_ids in the A3 joint-grid block); for GPU type it was seen on an L4 in the A1-A6 review run of 2026-11-28, whose log is not committed, so no magnitude is quoted until that file has L4 rows (`run_joint_grid.py --out results/final_env_sensitivity.jsonl --weight-fracs 0 0.005 --act-fracs 0 0.005 --no-noise --splits val_subset` on an L4). The cause is unverified; the working hypothesis is that 4-bit rounding amplifies half-precision differences between kernels (unquantized FP16 did not move visibly). A CPU test shows the quantized forward itself is batch-invariant. So the script now requires the two build paths (`apply_config` vs the sweeps' `apply_uniform_quant`) to agree exactly in-session, and judges committed rows at 1e-4 on their own GPU type and batch size and at 2% anywhere else; `TorchEvaluator` records GPU, library versions, batch size and model revision in every result; `make_figures.py` refuses quantized rows from more than one (GPU, batch size, torch version), and real-evaluator rows that do not record a GPU. Time per evaluation: 8-9 s on val_subset, 53-79 s on val (so about 400 reward evaluations per hour). `run_search.py --evaluator torch --method static --budget 0.05` ran: 24.50 MiB of the 24.54 MiB budget, val ppl 23.74, rows carry the token hash and the calibration hash. That row is an uncommitted smoke run (`results/runs*.jsonl` is gitignored, one config, no seeds): not evidence for any table. **Rule for B and C (from the above):** every method in one table or figure is scored in one session on one GPU type at batch size 8, with the uniform references re-run alongside; treat differences under about 1% between sessions as unresolved (batch size alone moves a protected config by 0.2% to 0.3%, an unprotected one by 2.6%). **For C2 and C3:** `ev = get_evaluator("torch")`, then `ev.build(cfg)` is the quantized model for a config and `ev.tok` its tokenizer (`QuantConfig.from_dict(row["config"])` rebuilds a logged config); the evaluator keeps only the last model built. **Note for B:** the greedy static allocation (4% weights and 4% activations in layers 0-2, activation protection scattered over a few later layers, none in layers 10-15 and 17-21) is about 2x worse than uniform top-k activations at 2% (val 11.82 at 23.1 MiB), so "RL beats static" needs the uniform baselines alongside it (decision B-3). `evaluator.py` is a contract file: `TorchEvaluator` moved to the new module and `get_evaluator("torch")` imports it lazily, no signature change.

**A6 definitions (confirm for decision B-3, the static baseline):** channel score = `mean|x| * ||W[:, c]||` over the 128 x 512 C4 calibration tokens (AWQ-style). `SalienceStats.weight[l]` = mean over the layer's 7 linears of the share of score mass in the top 1% of channels (how much protecting them buys); `SalienceStats.act[l]` = mean over the 7 linears of the per-token max/mean ratio of activation magnitudes (what a per-token 4-bit scale pays for the largest value); both normalized to mean 1 over layers. Extra evidence per linear is in `results/act_outliers_tinyllama.json`. The C4 recipe (document indices, offsets, token hash) is committed in `results/calib_c4_index.json`; the text is not.

**A3 joint grid (the done-when, re-read where it is measurable; 103 diagnostic rows in `results/final_joint_grid.jsonl`, Tesla T4, batch 8, torch 2.14.1, 1 calibration draw, deterministic 1 run each; every number below is printed by `python scripts/run_joint_grid.py --table`). Provenance: the first 58 rows (both splits) are stamped `8d4c789-dirty`, scored by the first, then-uncommitted version of `scripts/run_joint_grid.py`; the committed script (`fb45d74`) re-scored all 29 cells on val_subset and reproduced them exactly (29 of 29, zero difference), so the val rows of the first run stand but were not themselves re-scored. The 16 control rows are `fb45d74`.** The same `(weight_frac, act_frac)` in every block, all 25 grid pairs, through `TorchEvaluator`.

- **With activations protected, val ppl falls as `weight_frac` rises (the done-when, in this regime).** Val ppl against `weight_frac` 0 / 0.5% / 4% at fixed `act_frac`: 0.5%: 13.642 / 12.502 / 12.337 (run_ids 41a537ad, c94f007b, bbcc4e75); 1%: 12.348 / 11.579 / 11.440 (e1872d8c, 46cde15f, e8af3275); 2%: 11.821 / 11.114 / 11.013 (dbc7819d, e08153ef, 563b5ac0); 4%: 11.552 / 10.937 / 10.826 (807ce77b, f5993bef, 6680c732). The first 0.5% of channels lowers val ppl by 5.3% to 8.4%; going on to 4% adds 0.9% to 1.3%, with the same sign in all four columns. The step from 0.5% to 1% is not resolved in any column (e.g. 11.579 to 11.595, 603bc307). Say "falls with `weight_frac`, flat between 0.5% and 1%", not "falls at every step".
- **Two noise scales, of similar size where activations are protected.** (a) Channel perturbation: `weight_frac` 0.0100 / 0.0102 / 0.0104 / 0.0106 / 0.0108 at `act_frac` 1% span 11.568 to 11.599 on val, 0.27% (0.22% on val_subset); five points, one column. (b) Batch size, 1 against 8, same GPU (`results/final_env_sensitivity.jsonl`, val_subset, T4, `fb45d74`; printed by `python scripts/run_joint_grid.py --table --out results/final_env_sensitivity.jsonl`): uniform W4A4 161.209 to 165.334, +2.56% (bbe94279, f0c4743f); 0.5% weights only 141.283 to 142.111, +0.59% (1689663e, 924309f0); 0.5% activations only 11.692 to 11.715, +0.20% (c3289ab5, 9ac44704); 0.5% weights + 0.5% activations 10.739 to 10.774, +0.33% (140ad46a, b61fd635). So with activations protected both scales are 0.2% to 0.3%, and the 0.5% step is about 20 to 30 times that, the 0.5%-to-4% gain 3 to 5 times. Limits: (b) is two protected cells, one pair of batch sizes, val_subset only; the GPU-type effect has no committed row yet.
- **With activations unprotected nothing changed:** 205.404 to 172.6-178.1, no trend (the "A3 status" below).
- **Uniform joint against uniform activation-only depends on the accounting (decision A-2).** Under `memory.py` as it is (512 tokens, charged per linear), on val: 5% budget, 0.5% weights + 1% activations 11.579 at 20.4 MiB against 2% activations 11.821 at 23.1 MiB, 2.05% lower; 10% budget, 0.5% weights + 2% activations 11.114 at 32.2 MiB against 4% activations 11.552 at 46.2 MiB, 3.79% lower. Re-costing the same measured cells (the table's "budget fit under other accounting"): per linear at 1024 tokens the best feasible cell under 5% is activation-only (1%, 12.348) and joint still leads under 10% (2.05%); per linear at 2048 tokens activation-only is best under both; with the outliers of a shared input stored once (q/k/v, gate/up: the 1.5x over-charge removed) joint leads by 5.3% to 8.4% at every context from 256 to 2048. So: joint is ahead at short context or under shared-input accounting; under per-linear accounting at 1024 tokens and more the uniform winner is activation-only. val_subset picks the same cells, which is not independent evidence (it is the first 64 windows of val). One calibration draw, a 5-level grid, uniform allocations only.
- **The choice between 0.5% and 1% weights is unresolved** (11.114 against 11.122 at 2% activations).
- **The gain comes from which channels are protected (controls, 0.5% weights, val; `--controls`, rows `fb45d74`).** At 1% activations: no weight protection 12.348; random channels 12.360 +- 0.008 (3 seeds: be05de1c, e69fff42, 339202f4); weight-norm scores 11.848 (ddf572ed); AWQ-style scores 11.579. At 2% activations: 11.821; random 11.799 +- 0.014 (f1eeee85, fbc1738e, 5b2fc2aa); weight-norm 11.344 (31161f6a); AWQ-style 11.114. Random channels recover nothing, so FP16 columns as such are not the mechanism. Data-free weight-norm selection recovers 4.0% in both cells, about two thirds of the gain; the calibrated scores add about 2% more (6.2% and 6.0% in total). val_subset orders them the same way. This differs from the unprotected regime, where weight-norm was no better than random ("A3 status" below). Two cells, one weight fraction, one calibration draw.
- **The bar for B (decision B-3):** beat the best uniform cell under the same accounting (11.579 at 5%, 11.114 at 10% on val under `memory.py` as it is) by more than 1%, with the uniform cells re-scored in the same session, over at least 3 RL seeds. A smaller difference is within a few times the noise scales above. FP16 is 10.22.
- **Build-path parity on a T4:** the 13 grid cells the A2-A4 sweeps had already scored equal their committed rows exactly on both splits (the table's cross-check). Time per evaluation: about 9 s on val_subset including the model build (median 9.1 s), about 80 s on val with the model reused (median 79.4 s, range 53 to 86 s).
- **Caveats.** Cells marked `+` or `x` in the table exceed a budget and are not budgeted results. The best cells were chosen and are quoted on val: diagnostics, not final numbers.

**A3 status (final, with the noise-floor, per-layer random and act_only runs; replaces the earlier "plateau" and "disagree" wording).**

- **What works.** Protecting a small fraction of input channels chosen by calibration activation magnitude cuts W4A4 val perplexity from 205.4 (uniform W4A4) to about 172-178, i.e. 13-16%. As a share of the gap to FP16 (10.22) that is about 17% (32.8 of 195.2 ppl at 0.5%); against the W16A4 diagnostic (149.7, not a real configuration) it is 59%. Quote the 17% figure first. At W4A16 the benefit is monotone in the fraction but tiny (val 11.219 uniform to 10.55-10.64).
- **The fraction does not matter from 0.5% to 4%, within noise.** Noise floor: AWQ-style W4A4 at fractions 0.0100 / 0.0102 / 0.0104 / 0.0106 / 0.0108, which differ by one or two channels per layer, gives val 178.10 / 172.81 / 171.41 / 171.69 / 172.56 (spread 6.7 ppl = 3.9%, sd 2.7) and val_subset 141.86 / 137.49 / 136.66 / 139.50 / 141.44 (spread 5.2 ppl = 3.7%). The earlier "rise from 0.5% to 1%" (172.58 to 178.10) is this noise: the 1.00% point was the high draw. Over all eight AWQ W4A4 fractions val is 173.8 +- 2.5 (min 171.4, max 178.1). Differences under about 4% between nearby W4A4 configurations are not resolvable. The strict A3 done-when ("perplexity drops as `weight_frac` rises") is met at W4A16 and, with activations protected, at W4A4 (joint grid above); not at W4A4 with activations unprotected.
- **val_subset and val agree on direction.** At every step between the committed AWQ fractions both move the same way; only the size of the first step differs, and the argmin differs (0.5% on val, 4% on val_subset) because the curve is flat within noise. Decomposing val into the first 64 windows and the other 521 shows both parts improve by 12-16% at every fraction. W4A16 is perfectly consistent (other-windows / first-64 ppl ratio 1.172-1.175 for every AWQ fraction); only the broken W4A4 regime jitters.
- **Not an implementation error (evidence).** On the real TinyLlama weights the activation-weighted weight error falls monotonically with the fraction in 20 of 20 sampled linears; uniform rows reproduce A2 bit for bit; the AWQ rows reproduce exactly on the GPU at the final commit; the weight is reconstructible bit for bit from int4 codes, FP16 group scales and the sidecar. Perplexity at 17-20x FP16 is a noisy function of weight error (a few percent), and protecting channels re-draws the rounding of every other weight in the affected groups.
- **Controls.** Independent per-layer random protection (`random_layer`, 3 seeds) is roughly the same as protecting nothing: W4A4 val means 203.5 / 196.4 / 196.7 / 200.1 at 0.5% / 1% / 2% / 4% against 205.4 uniform (individual runs 188-212; no gain on val_subset); W4A16 is 11.19-11.23 against 11.219. Every AWQ-style and `act_only` W4A4 val point (171.4-181.5) is below every one of the 12 random_layer runs (minimum 188.0). The weight-norm score alone is no better than random at W4A4 (182-209).
- **`act_only` vs `mean|x|*||W||`.** Indistinguishable: W4A16 val differs by at most 0.02 ppl; W4A4 val 174.75 / 173.43 / 181.47 / 179.33 (act_only) against 172.58 / 178.10 / 177.32 / 174.10, inside the noise floor. The weight-norm factor adds nothing measurable, so the benefit comes from activation magnitude, which is the AWQ criterion proper. Call the score "activation-aware".
- **Consequence for the RL.** val_subset (the reward) has a noise floor of about 4% at W4A4, so an allocation that improves less than that over a good static choice cannot be told apart from noise; decide A-4 and the RL evaluation with this floor in mind. Proxy fidelity (Spearman of val_subset vs val over the 21 first-sweep configs): 0.98 at W4A16, 0.73 at W4A4.
- **Erratum.** All `weight_path_awq` rows from the first sweeps carry the note "A3 diagnostic, data-free scores". That is wrong for the awq rows (C4-calibrated scores); the file is append-only, so `config.meta.score` is the authority.
- **Unmatched calibration data.** Uniform RTN, the g64 baseline, weight-norm and random use no calibration data; the activation-aware scores use 128 x 512 C4 tokens (measured: no verbatim overlap, i.e. zero shared 32-token n-grams with WikiText val or test, `scripts/check_calibration_overlap.py`; the same text reformatted, as WikiText's ` @-@ ` tokenization does, would not be caught, so say "no verbatim overlap", not "decontaminated"). Every comparison table needs a "calibration data" column. The fair g64 comparison is g64 (28.9 MiB, over the 5% budget of about 24.5 MiB) against the largest fraction that fits the budget (1%, 18.1 MiB, val 178.1) as well as the 0.5% point.
- **Novelty and budget.** The weight path is a reimplementation of known FP16-outlier protection (README related work); the claim is the RL split of one budget across two exception types, tested by the B7 ablations. The useful weight fraction (about 0.5%, 9 MiB) is far below the 5% budget, so methods must be allowed to underspend (report ppl against bytes; do not force the full budget). Per-layer score concentration (share of score mass in the top 1% of channels, mean over the layer's 7 linears) is 29% in layer 0, 16% in layer 1, 11% in layer 2 and about 5% elsewhere, so a static baseline that funds only layers 0-2 will be strong; RL has to beat it. Add "RL vs best uniform fraction vs concentrate-in-layers-0-2" to the planned tables.
- **Still open.** AWQ-style scores across 3 calibration draws (`run_calibration.py --seed N --out-root ...`, then the sweep with `--channel-scores` and a separate `--out`); a per-layer ablation (layers 0-2 only vs 3-21 only).

**Caveat on the committed A3 random rows:** `weight_path_random` (3 seeds) used a shared pattern: the same channel indices in every linear of the same width, so it is a correlated, high-variance control and its W4A4 spread (188-226 at 2%) overstates random-selection noise. The `random_layer` rows (seed mixed with the layer key, independent per linear) are now committed and are the control to quote. The `awq`, `wnorm` and `none` rows are unaffected.

**Open design points from the A3/A6 reviews (for A5, A4 and B-3):**

- **A5 shape (done: `apply_config` is the builder, `apply_uniform_quant` its uniform special case; the stale stub docstring is gone).** `apply_uniform_quant(weight_frac, scores_fn)` applies one fraction to every layer; A5 needs `apply_config(model, cfg, scores)` reading `cfg.allocs[layer]`. The stub's `channel_scores[layer][linear_name]` docstring is stale: the real table is flat, keyed like `model.layers.3.self_attn.q_proj` (`calib.salience.load_channel_scores`, `quant.channels.table_scores`). Make `apply_config` the single builder and `apply_uniform_quant` a one-line uniform config; thread A4's `act_frac` through the same path.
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
