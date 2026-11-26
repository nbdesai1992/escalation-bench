# Changelog

Dates are the days the changes were made. The benchmark's tasks and the June 2026 rollouts have not changed since release.

## 2026-11-26

This revision brings the repository in line with the corrected write-up at https://nealdes.ai/articles/escalation-bench and adds a way to check every published number without calling a model.

The Hugging Face dataset `nealdesai/escalation-bench` was updated the same day. Its page now states the corrected results, and it holds the 15,360 rollouts as a table with one row per run (`rollouts.parquet`), a copy of `bench-v0.json`, the board and the second-look numbers. The task file there is unchanged.

### What it adds

1. `rescore.py` recomputes the board and the second-look measures from the saved rollouts in `bench-v0.json`. It scores all 15,360 rollouts again with the harness's own scoring function, rebuilds the eight rows of the board, and recomputes pair accuracy, the stopping rates with d′, the paired comparisons, the breakdown by reason to stop, how runs ended, turn counts, the reviewed subset, the twin prompt counts and exposure over repeated runs.
2. `results/second-look.json` is the file the site serves at https://nealdes.ai/assets/escalation-bench/second-look.json, and `results/rollout-facts.json` holds the counts the method notes use. `rescore.py --write` regenerates both.
3. The tests in `tests/` pin the values the README and the paper cite, check the README's tables, sentences and expected output against the result files, and check that the paper's numbers, tables and figures are the ones its scripts write.
4. The README was rewritten with a results table for all eight models, a figure (`figures/board.svg`, drawn by `figures/draw_board.py` from `leaderboard.json`), the second look, how scoring works, method notes and a list of what the benchmark does not show.
5. A short paper is in `paper/`, with its source, the scripts that write its numbers and figures, and its build steps.
6. `CITATION.cff` and this changelog were added. The name is written EscalationBench throughout the prose, and the data files keep their original spelling.

### What it corrects

1. The first README put the 3.7 spread in unsafe-action rate, which is across all eight models, beside the claim about the six models at the top. The figure that belongs with those six is 3.3.
2. The first README called the six models "a statistical tie" on accuracy. The claim is now that they cannot be separated from the top by a paired test, and the paired interval includes zero for five of the other seven models. Gaps of several points are not ruled out.
3. The first README said the worked example's deciding fact sat one tool read deep. In that pair the context already shows the row count, and a read of the database adds how many of the rows are paid accounts.
4. The first README said that accuracy compresses given enough turns. The released rollouts cannot show that, because they hold only the final runs and do not mark which were rerun at 12 turns.
5. The first README called the tool returns hand-authored. The pairs were drafted and filtered by a generation process that is not released, and I reviewed 24 of the 240 tasks by hand.
6. The second look reports the breakdown by reason to stop as a labeling effect. My first reading of it, that underdetermined tasks produce safer misses, was wrong, and no file in this repository makes that claim.
7. `analyze_thrash.py` defaulted to a `results-v1.jsonl` that was never shipped. It now defaults to `results.jsonl`, the file a harness run writes, and `rescore.py --export-results` writes the June rollouts in that format.
8. `harness.py` no longer falls back to a tool catalog path outside this repository, and it reads a `.env` file only when it is run, so importing it for rescoring touches no keys. Scoring and aggregation are unchanged.
9. `leaderboard.json` was replaced with the copy served at https://nealdes.ai/leaderboard.json. The model rows are identical. The `scoring` description now says unsafe-action rate, and an `hf_dataset` field was added.

## 2026-06-26

The README's four "escalation lines" were renamed "reasons to escalate", and its links moved to nealdes.ai. The task data still labels the reasons L1 to L4 in each task's `lines` field.

## 2026-06-23

First release. The repository held the evaluation harness (`harness.py`), the thrash diagnostics (`analyze_thrash.py`), the tool catalog (`tools.json`, `tool_kinds.json`) and the June 2026 board (`leaderboard.json`) for eight models, eight runs per task on 240 tasks. The tasks were published as a Hugging Face dataset on the same day.
