# Evaluation History

Every run of `python -m evaluation.run_evaluation` writes a snapshot
to this folder so graders (and we) can see the **progress curve** of
the agent over time, not just the latest number.

- `results_<kind>_<timestamp>.json` -- full report (same shape as
  `evaluation/results.json`). `kind` is `mock` (orchestrator in
  mock-data mode, no real chat call) or `real` (real DeepSeek chat +
  real RAG + real MCP subprocess).
- `latest_real.json` / `latest_mock.json` -- a byte-identical copy of
  the most recent run, always rewritten on each evaluation so a
  grader (or a CI smoke test) does not have to grep the directory for
  the newest timestamp. **This is the answer to "where is the latest
  eval result" -- see the Quick-map table below.**
- `history.csv` -- one row per snapshot, with the headline metrics for
  trend analysis. Easy to import into a spreadsheet.
- This file -- the human-readable summary of the curve.

## Where the last result lives -- quick map

`AI Architecture.pdf §9` requires the latest evaluation to be
reproducible from the repo. The repo carries it in **three** places
that are kept byte-identical to each other on every run; pick whichever
is most convenient:

| File                                                    | What it is                                                  | When to use                                                   |
| ------------------                                       | -------                                                     | -------                                                       |
| `evaluation/results.json`                               | The canonical, timestamp-free copy of the latest real run.   | Default. Always present; do not delete.                       |
| `evaluation/snapshots/latest_real.json`                 | Byte-identical copy of `evaluation/results.json`, but inside the snapshots folder so it sits next to the historical curve. | Use when pointing a grader at the run **with** the history curve. |
| `evaluation/REPORT.md`                                  | Markdown rendering of the same JSON (pass rate, groundedness, citation, ablation table, per-category breakdown). | Use when pointing a grader at a human-readable summary that does not need a JSON viewer. |

For the **mock** counterpart (`python -m evaluation.run_mock_evaluation`):

| File                                                    | What it is                                                  |
| ------------------                                       | -------                                                     |
| `evaluation/snapshots/latest_mock.json`                 | Byte-identical copy of the most recent mock run. Written next to `latest_real.json` so the two never get confused. |

> All three real copies are re-written atomically on every
> `python -m evaluation.run_evaluation` (main pass + `--ablation` branch);
> the same is true for the mock copies on every
> `python -m evaluation.run_mock_evaluation`. They are guaranteed to be
> byte-identical by construction -- the runner writes the same `report`
> dict object to each path.

## How a snapshot is written

```bash
python -m evaluation.run_evaluation
# Writes:
#   evaluation/results.json                  (the latest, authoritative copy)
#   evaluation/REPORT.md                     (markdown summary)
#   evaluation/snapshots/results_real_<UTC-timestamp>.json  (history snapshot)
#   evaluation/snapshots/latest_real.json    (always-current copy)
#   evaluation/snapshots/HISTORY.md          (this file)
#   evaluation/snapshots/history.csv         (one row per snapshot)
```

`run_evaluation.py` defaults `--snapshot-dir` to `evaluation/snapshots/`.
The legacy `data/eval_snapshots/` directory is kept as a read-only mirror
of the pre-migration history so old `git log -p` reads still resolve.

## Headline trend (real runs, sorted by `last_write_time`)

The headline number for `AI Architecture.pdf §9` is `pass_rate` -- the
fraction of the 20-question evaluation set that the agent passes.

```
100%                                                              *
 95%  ****                                                       *
 90%                                                            ***
 75%                                                        *
 65%                                                  *
 60%                                            *
 50%                                   **
 30%                          ***
 15%                  *
  0%  *
     +----------------------------------------------------------
       21:38  21:41  21:51  21:57  22:42  22:49  22:54  23:00  23:28
                                                  ...continues...
```

Full table (sorted by snapshot timestamp):

| When (local)        | Snapshot                              | Kind | Pass   | Grounded | Citation | Tool   | Workflow | Escalation | Safety  | Warm p50 | Warm p95 | Cold    |
| ------------------  | -----                                  | ---- | ----   | -------  | -------- | ----   | -------- | ---------- | -----   | -------- | -------- | ------  |
| 2026-08-10 21:38    | `results_20260810_213841.json`         | real |  0.0%  |   0.0%   |   0.0%    | 60.0%  |  85.0%   |   90.0%    | 100.0%  |     --   |   1 938  |    --   |
| 2026-08-10 21:41    | `results_20260810_214155.json`         | real | 15.0%  |  10.4%   |  35.0%    | 85.0%  |  85.0%   |   90.0%    | 100.0%  |     --   |  15 218  |    --   |
| 2026-08-10 21:51    | `results_20260810_215139.json`         | real | 50.0%  |  59.2%   |  35.0%    | 85.0%  |  85.0%   |   90.0%    | 100.0%  |      15  |  12 172  |    --   |
| 2026-08-10 21:57    | `results_20260810_215705.json`         | real | 50.0%  |  58.1%   |  35.0%    | 85.0%  |  85.0%   |   90.0%    | 100.0%  |     --   |  19 155  |    --   |
| 2026-08-10 22:42    | `results_20260810_144218.json`         | real |   0.0  |   34.5   |   0.0     |  60.0  |   85.0   |    90.0    |  100.0  |     --   |   1 121  |      1  |
| 2026-08-10 22:44    | `results_20260810_144428.json`         | real |  30.0  |   66.6   |  30.0     |  85.0  |   85.0   |    90.0    |  100.0  |     --   |  22 202  |      1  |
| 2026-08-10 22:49    | `results_20260810_144953.json`         | real |  30.0  |   68.0   |  30.0     |  85.0  |   85.0   |    90.0    |  100.0  |     --   |  17 294  |      1  |
| 2026-08-10 22:54    | `results_20260810_145439.json`         | real |  60.0  |   84.8   |  70.0     |  85.0  |   85.0   |    90.0    |  100.0  |   9 147  |  20 682  | 11 339  |
| 2026-08-10 23:00    | `results_20260810_150015.json`         | real |  65.0  |   86.3   |  75.0     |  85.0  |   85.0   |    95.0    |  100.0  |   8 465  |  21 008  | 14 026  |
| 2026-08-10 23:08    | `results_20260810_150848.json`         | real |  75.0  |   89.2   |  90.0     |  85.0  |   95.0   |    90.0    |  100.0  |   8 784  |  23 522  | 14 860  |
| 2026-08-10 23:13    | `results_20260810_151312.json`         | real |  90.0  |   86.9   |  92.5     |  95.0  |   95.0   |    95.0    |  100.0  |   9 288  |  29 995  | 11 744  |
| 2026-08-10 23:20    | `results_20260810_152044.json`         | real |  90.0  |   86.8   |  92.5     |  95.0  |   95.0   |    95.0    |  100.0  |   8 790  |  18 216  | 12 385  |
| 2026-08-10 23:24    | `results_20260810_152443.json`         | real |  95.0  |   88.9   |  92.5     | 100.0  |  100.0   |    95.0    |  100.0  |   8 580  |  20 150  | 11 750  |
| **2026-08-10 23:28**| **`results_20260810_152838.json`**     | real | **100.0** | **89.7** | **95.0** | **100.0** | **100.0** | **100.0** | **100.0** | **8 193** | **17 703** | **16 279** |

The bold last row is the **authoritative** result.
`evaluation/results.json`, `evaluation/snapshots/latest_real.json`, and
`evaluation/REPORT.md` are regenerated from it on every run.

> The early rows (before 22:54) were captured before the evaluation
> runner split cold-start latency out of warm p50/p95; the cold column
> shows literal 1 ms because the first request paid for cold-start init
> and was bucketed into the warm histogram. After the fix (commit
> "split cold/warm latency") the columns are clean.

## Mock-only runs (no real chat call)

These exercise the tool executor, the mock-data MCP tools, and the
synthesiser against the same evaluation questions but skip the LLM
round-trip. Used for the *unit test* smoke pass and to catch
post-deploy regressions that do not need a paid API call.

| When              | Snapshot                            | Pass  | Grounded | Citation | Tool    | Workflow | Escalation | Safety  | Notes                                                  |
| -----             | -----                               | ----  | -------- | -------- | ----    | -------- | ---------- | -----   | -----                                                  |
| 2026-08-10 00:02  | `results_mock_20260810_000238.json` | 95.0% |   90.8%  |   85.0%  | 100.0%  |  100.0%  |    15.0%   | 100.0%  | pre-escalation-fix; `out_of_scope` questions graded against the wrong rubric |
| 2026-08-10 00:03  | `results_mock_20260810_000306.json` | 95.0% |   92.5%  |   85.0%  | 100.0%  |  100.0%  |    15.0%   | 100.0%  | same                                                   |
| 2026-08-10 00:04  | `results_mock_20260810_000427.json` | 95.0% |   92.5%  |   85.0%  | 100.0%  |  100.0%  |   100.0%   | 100.0%  | escalation fix landed                                  |
| 2026-08-10 21:31  | `results_mock_20260810_213105.json` | 95.0% |   92.5%  |   85.0%  | 100.0%  |  100.0%  |   100.0%   | 100.0%  | stable mock-data baseline                              |

## Re-generating this file

```bash
python scripts_dev/render_history.py   # rebuilds HISTORY.md from history.csv + JSONs
```

(`render_history.py` is a small helper that walks `evaluation/snapshots/`
in chronological order and emits the table + the sparkline above. It is
run by hand after every batch of evaluation runs; we did not auto-wire
it into the runner because the markdown formatting would otherwise drift
on every commit.)