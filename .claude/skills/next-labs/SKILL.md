---
name: next-labs
description: Do an evolutionary-computation lab end to end (implementation, notebook, experiment, report, PDF, reviewer loop). Use when the user runs /next-labs labN or asks to prepare the next lab.
argument-hint: labN (e.g. lab8)
---

# /next-labs $ARGUMENTS

Do lab `$ARGUMENTS` end to end without stopping until the PDF exists and the review loop has ended. Notify the user only at the end.

## 0. Context (read first, don't re-derive)

- Task: `data/$ARGUMENTS-task-description.md`. Problem: `data/dataset-description.md`.
- Style reference: the previous `labN_report.md` (and `labN.py`). Match its outline: problem → pseudocode → experiment → results tables → figures → best-solution node lists → checker output → source code → conclusions. Keep it concise and concrete.
- Python: `/Users/daniel/Developer/university/.venv/bin/python` (numpy, pandas, matplotlib, scipy, nbconvert/nbclient). No `tabulate`, no numba. Don't add dependencies without asking.
- Set `MPLCONFIGDIR=/tmp/claude-501/mpl`.
- Machine: Apple M5, 4 performance + 6 efficiency cores. Use at most 4 parallel worker processes for timed runs, and say in the report that previous labs ran serially.
- Reuse earlier code by importing from `labN.py` (e.g. LM steepest LS from `lab6.py`). Don't copy it.
- Take reference numbers (best greedy, best LS, MSLS/ILS, …) from the previous reports' tables. Copy them exactly and label their source lab and run count.

## 1. Implementation

- Put the logic in `$ARGUMENTS.py` at module level with a `run_task(args)` worker entry point, so `ProcessPoolExecutor` (spawn) can import it.
- Give each run its own seed from `np.random.SeedSequence(0).spawn(...)`. Shuffle the task order so machine load hits every method equally.
- **Save per-run raw results** (cost, time, iterations, tour) to `solutions/$ARGUMENTS_raw_results.json`. Later labs need them for significance tests; Lab 6 didn't save them.
- Pilot first: a short scratch script that checks operator validity (`check_solution`) and iteration rates.

## 2. Notebook

- Build `$ARGUMENTS.ipynb` with a generator script in the scratchpad (nbformat). Cells mirror the report sections and import from `$ARGUMENTS.py`. Print tables with a small hand-written markdown formatter, not `to_markdown`.
- **Smoke test** in a scratch copy (`/tmp/claude-501/smoke`, symlink `data/`). Use tiny budgets and 1-2 runs, made with `sed` on the copied `.py`.
- Execution needs `dangerouslyDisableSandbox: true`, because the Jupyter kernel binds local ports.
- **Full run must be detached** so it survives session teardown:
  `nohup sh -c '<venv>/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $ARGUMENTS.ipynb > /tmp/claude-501/run.log 2>&1; echo "EXIT $?" >> /tmp/claude-501/run.log' &`
  Then wait with a background `until grep -q '^EXIT' ...; do sleep 15; done`.
- GPU is pointless here: the budgets are wall-clock and fixed by the task, and the work is small, branchy Python.

## 3. Report

- Write `$ARGUMENTS_report.md`. Write the static sections while the experiment runs. Generate the result tables, figure list, node lists and checker output from the raw JSON with a scratch script that splices them between `## 3.` and `## 9. Conclusions`, so it can be re-run.
- Tables: objective mean (min-max), running time, any lab-specific table (e.g. iterations, LS runs). Put references in a separate table, as in Lab 6.
- Conclusions:
  - Quote numbers exactly as printed in the tables.
  - Back comparisons with a two-sided Mann-Whitney U test (scipy). Call non-significant gaps ties.
  - Mark unmeasured explanations as hypotheses.
  - State deviations from the task explicitly, e.g. the choice of repair heuristic or the minimisation sign.
- Export: `timeout 90 npx --yes md-to-pdf $ARGUMENTS_report.md` (sandbox off). It hangs at random; if you get rc=124, `pkill -f md-to-pdf` and retry.

## 4. Review loop (max 5 fix rounds)

1. Spawn a reviewer: Agent tool, `model: sonnet`, `general-purpose`, review only, no edits. Have it read the task, the previous report (style), the new report, the `.py` and the raw JSON. It must **recompute every number and p-value** and return a severity-ordered list, or exactly `NO OBJECTIONS`.
2. Fix the valid objections. Re-verify any new numeric claims yourself before re-exporting the PDF.
3. Spawn a fresh verifier that is told what was already addressed and which scope decisions were accepted. Repeat until `NO OBJECTIONS` or 5 fix rounds.
4. Rex is optional: if `rex` and `$REX_SESSION` exist, the reviewer may run in a Rex tab. Otherwise use Agent.

## 5. Finish

- Don't commit. Report briefly: the results, any deviations, how many review rounds ran, and anything you couldn't verify. You can't render the PDF without `pdftoppm`, so ask the user to eyeball it.
