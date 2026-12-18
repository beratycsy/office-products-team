# Task 2b - evaluation

Protocol, validation experiments, the global holdout test and the report text for the model in `../task2a_modeling/`. The scripts add `../task2a_modeling/` to `sys.path`, so they can be started from any directory.

| File | Purpose |
|---|---|
| `protocol.json` | experiments, selection rule and order; written before any score was computed (read by `pipeline.py`) |
| `run_validation.py` | all validation experiments (resumable) |
| `evaluate_global_holdout.py` | frozen 180-day model on a global chronological 80/20 split |
| `make_report.py` | writes `report_methodology.tex` and `report_results_discussion.tex` from `outputs/` |
| `TASK2_V3_REVIEW.md` | review of the v3 experiments and the selection outcome |
| `reference/` | earlier results the reproduction is compared with (180-day test result, per-user validation AP) |
| `outputs/` | result tables, figures, logs, `MANIFEST.sha256`, `global_holdout/` |

```powershell
python task2b_evaluation/run_validation.py --data task1_preprocessing/data   # about 50 minutes
python task2a_modeling/run_final.py --data task1_preprocessing/data          # refuses to run if outputs/evaluation_results.csv exists
python task2b_evaluation/make_report.py                                      # needs outputs/validation/ from a full repeat
python task2b_evaluation/evaluate_global_holdout.py --output evaluation_repeat
```

`run_validation.py` first recomputes the 180-day reference and stops unless its per-user AP@5 equals `reference/validation_ap_180d.npy` exactly. To repeat the test run, work in a **copy** of the repository and empty `task2b_evaluation/outputs/`. The data hashes in `protocol.json` must match; otherwise use `--allow-data-change` after recording the change.
