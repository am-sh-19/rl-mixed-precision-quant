#!/usr/bin/env bash
# One command to reproduce the report (MIT 6.5940 RLQ).
#
#   scripts/reproduce.sh                 rebuild every report number, table and figure, the demo page and the PDF
#                                        from the committed rows in results/ (CPU, under a minute)
#   scripts/reproduce.sh --list          list the experiment steps that can be rerun, and their GPU
#   scripts/reproduce.sh --rerun STEP    rerun one step on a GPU (Colab), then rebuild the report
#
# Rerunning appends new rows to results/; the report keeps citing the committed run_ids until they are changed.
# Every step, its rule and its run_ids are registered in docs/EXPERIMENTS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"

steps() {
	cat <<'EOF'
step         GPU  what
calibration  T4   C4 calibration windows, channel scores, block salience (A6)
fp16         T4   FP16 validation and test perplexity (A1)
grid         T4   all 25 uniform splits of the 5x5 grid
act-path     T4   activation-path sweep and its controls
b6           T4   static saliency, RL v1 and random search, 3 seeds (B6)
b12.4        T4   exact allocation under the block-error proxy (B12.4-01)
b13.1        T4   exact replays of the three RL v3 runs, recording the policy's probabilities (B13.1)
b14.1        L4   Qwen2.5-7B picks rescored with per-window losses (B14.1)
each committed row records its own run time (search_wall_s) and environment (config.meta)
other steps (B8-B11 searches, test scores): the commands are in docs/EXPERIMENTS.md, by step ID
EOF
}

rerun() {
	case "$1" in
	calibration) "$PY" scripts/run_calibration.py && "$PY" scripts/check_calibration_overlap.py ;;
	fp16) "$PY" scripts/run_baselines.py --method fp16 --include-test ;;
	grid) "$PY" scripts/run_joint_grid.py ;;
	act-path) "$PY" scripts/run_act_path.py ;;
	b6) "$PY" scripts/run_b6_colab.py ;;
	b12.4) "$PY" scripts/b12_knapsack.py --exp-id B12.4-01 --match-env results/B9.2.jsonl ;;
	b13.1)
		for i in 1 2 3; do
			"$PY" scripts/b13_policy_replay.py --exp-id "B13.1-0$((i + 3))" --source "B10.1-0$i" --device cuda
		done
		;;
	b14.1)
		k=1
		for rid in b43bf105 a626a5ab 35e12811 2787c8d6 5f70f960 97d056d5 bf9312f5; do
			"$PY" scripts/window_rescore.py --run-id "$rid" --exp-id "B14.1-0$k" --out results/B14.1_rerun.jsonl \
				--device cuda --batch-size 4 --offload-base --match-env results/B11.1.jsonl
			k=$((k + 1))
		done
		;;
	*)
		echo "unknown step '$1'; see scripts/reproduce.sh --list" >&2
		exit 2
		;;
	esac
}

report() {
	echo "== numbers: every report and poster number from named run_ids"
	"$PY" scripts/poster_numbers.py --check
	"$PY" scripts/paper_numbers.py
	git diff --exit-code --stat -- paper/numbers.tex paper/tables \
		|| { echo "report numbers changed: rows in results/ differ from the committed report" >&2; exit 1; }
	echo "== figures"
	"$PY" scripts/make_figures.py --paper >/dev/null
	echo "== demo: layer-by-layer replay page (docs/demo/replay.html)"
	"$PY" scripts/demo_replay.py
	echo "== PDF"
	if command -v latexmk >/dev/null; then
		(cd paper && latexmk -pdf -interaction=nonstopmode -quiet main.tex)
	elif command -v tectonic >/dev/null; then
		(cd paper && tectonic -X compile main.tex)
	else
		echo "no LaTeX engine (latexmk or tectonic) found: skipped paper/main.pdf"
		return
	fi
	echo "done: paper/main.pdf, paper/figures/, docs/demo/replay.html"
}

case "${1:-}" in
"") report ;;
--list) steps ;;
--rerun)
	rerun "${2:?usage: scripts/reproduce.sh --rerun STEP}"
	report
	;;
*)
	sed -n '2,10p' "$0"
	exit 2
	;;
esac
