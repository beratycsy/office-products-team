# Task 2a - model

Reference model: TF-IDF (1,2), 50k terms, profile of liked items (rating >= 4) with a
180-day half-life, cosine similarity, top 5. This folder holds the model code and the
exported model used by the GUI. Protocol, validation, the holdout test and the report
text are in `../task2b_evaluation/`.

**Outcome:** none of the nine candidates (half-life, weighted max / top-3 scoring,
Rocchio negative feedback) passed the pre-registered selection rule, so the 180-day
model is kept. Details: `../task2b_evaluation/TASK2_V3_REVIEW.md`.

## Files

| File | Purpose |
|---|---|
| `recommender.py` | inference class used by the evaluation **and** the GUI (reads `outputs/artifacts/model_config.json`) |
| `pipeline.py` | data, split, TF-IDF, weights, metrics, selection rule, MMR and popularity re-ranking; loads `../task2b_evaluation/protocol.json` |
| `run_final.py` | refit, export artifacts to `outputs/artifacts/`, one test evaluation (results go to `../task2b_evaluation/outputs/`), consistency checks |
| `test_unit.py` | 15 checks on synthetic data |
| `test_profile_ranking.py` | 6 checks of the profile weights, cosine order, seen-item exclusion, ties and training vocabulary |
| `requirements.txt` | pinned versions of the Task 2 experiment (Python 3.11) |
| `outputs/artifacts/` | exported model served by the GUI |

## Run (from the repository root)

```powershell
python -m pip install -r task2a_modeling/requirements.txt
python -m pytest task2a_modeling/test_unit.py task2a_modeling/test_profile_ranking.py -v
```

`--data <folder>` selects the folder with `interactions.csv` and `cleaned_products.csv`;
by default `task1_preprocessing/data` next to this folder. The two CSV files are not in
the repository; see the root README. For the full evaluation workflow see
`../task2b_evaluation/README.md`.
