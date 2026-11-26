Closes #

## What changed

## Session summary
<!-- PRs are optional: direct pushes to main are allowed. Use one when you want eyes on a change. See AGENTS.md. -->
- **Why it works:**
- **How it could break:**
- **Simplify:**
- **Compute cost:**

## Checklist
- [ ] Issue claimed; my name is in the Owner column of docs/WORKSTREAMS.md
- [ ] ruff and pytest pass locally (CI will re-run them)
- [ ] `/simplify` or equivalent pass done (quick self-review if under ~50 lines)
- [ ] Independent agent review run on the diff (`/code-review`, `/review` or `codex review`); confirmed findings fixed
- [ ] Results or method change: grader-gate agent run, no rubric-risk findings left
- [ ] No test-split use during search; no stub numbers outside the repo; no weights or data committed
- [ ] Contract files (`config.py`, `memory.py`, `evaluator.py`) untouched, or both other teammates requested as reviewers
- [ ] docs/ARCHITECTURE.md updated if a module or interface changed
