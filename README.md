# Office Products Recommender

Content-based product recommender for the Amazon Reviews 2023 *Office Products* category. For a supported user ID the app returns five previously unseen products, using a TF-IDF model with a 180-day half-life profile.

This private repository starts from the team's [original project snapshot](https://github.com/office-products/office-products-recommender/tree/44947833772aa51a7b88f5b552c6ad8f091f1ba5). The initial import collects existing team work. The import account identifies the uploader. Eight text outputs use the original submission line endings to match the archived checksums. The report and scores are unchanged.

See the [team work plan](TASK2_WORK_SPLIT.md) for the next review, tests and presentation roles.

## Original project credits

Group project (Computer Engineering, Ankara Bilim University), completed together by:

| Author | Part |
|---|---|
| Berat Nur Yücesoy | Task 1: data preprocessing and exploratory analysis (`task1_preprocessing/`) |
| Azat Onur Yücesoy | Task 2: modelling and evaluation (`task2a_modeling/`, `task2b_evaluation/`) |
| Tuğçe Çevik | Task 3: Streamlit GUI and report integration (`task3_gui/`) |

## Repository layout

| Folder | Contents |
|---|---|
| `task1_preprocessing/` | Preprocessing code, EDA report sections, figures, validation records. Produces `interactions.csv` and `cleaned_products.csv` (not versioned, see below). |
| `task2a_modeling/` | The model: `recommender.py` (inference, also used by the GUI), `pipeline.py`, `run_final.py`, 15 unit tests, and the exported model in `outputs/artifacts/`. |
| `task2b_evaluation/` | Evaluation: `protocol.json`, `run_validation.py`, `evaluate_global_holdout.py`, `make_report.py`, the earlier reference results, the LaTeX sections, and all result tables, figures and logs in `outputs/`. |
| `task3_gui/` | Streamlit app (`app.py`) and its 39 tests. |
| `report/` | IEEE report (PDF). |
| `docs/` | Notes on the parts of Task 2 (`part1_model_and_pipeline.md`: how the model works and where to find it in the code). |

`task2b_evaluation/` imports `pipeline.py` and `recommender.py` from `task2a_modeling/` (it adds that folder to `sys.path` itself, so the scripts run from any working directory).

## Setup

Python 3.11 or 3.12. From the repository root, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r task3_gui\requirements-dev.txt
```

## Run the GUI

```powershell
.\.venv\Scripts\python.exe -m streamlit run task3_gui/app.py
```

Open the local URL and click **Try example**. Switch between **Cards** and **Table**, open **Product details**, or choose two or three products to compare. **Download CSV** saves the five recommendations in ranking order.

The artifacts in `task2a_modeling/outputs/artifacts/` let the GUI run without training. Turn on **Show profile weights** to see the example user's liked training products; this section reads `task1_preprocessing/data/interactions.csv` on first use.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest task2a_modeling/test_unit.py task2a_modeling/test_profile_ranking.py -v
.\.venv\Scripts\python.exe -m pytest task3_gui/tests -v
```

`test_unit.py` has 15 tests and `test_profile_ranking.py` has 6. `test_app.py` has 30 tests and `test_ranking_contract.py` has 9 (displayed ranking against the model, Tables VIII and IX against the result files); 3 of them (profile explanation) are skipped unless the two Task 1 CSV files are present in `task1_preprocessing/data/`.

## Data files (not in the repository)

`interactions.csv` and `cleaned_products.csv` (about 385 MB together) are produced by `task1_preprocessing/code/` from the public Amazon Reviews 2023 files; see `task1_preprocessing/README.md`. Place both in `task1_preprocessing/data/`. Recommendations work without them; only the profile explanation shows "not available".

## Reproduce the evaluations

- **Model selection and final run** (Python 3.11 with the pinned versions in `task2a_modeling/requirements.txt`: numpy 1.26, pandas 2.1). Work in a fresh copy of the repository with an empty `task2b_evaluation/outputs/`, then run `python task2b_evaluation/run_validation.py --data task1_preprocessing/data`, `python task2a_modeling/run_final.py --data task1_preprocessing/data` and `python task2b_evaluation/make_report.py`.
- **Global chronological 80/20 test** (GUI dependencies): `python task2b_evaluation/evaluate_global_holdout.py --output evaluation_repeat`.

See `task2a_modeling/README.md` and `task2b_evaluation/README.md` for details.

## Results

- Per-user experiments: `task2b_evaluation/outputs/` (`evaluation_results.csv`, `experiment_results.csv`, `popularity_blend_results.csv`, `mmr_results.csv`, `run_summary.json`, figures, logs).
- Global 80/20 test: `task2b_evaluation/outputs/global_holdout/`.
- Task 1 EDA and validation records: `task1_preprocessing/report/`, `task1_preprocessing/validation/`.
- `task2b_evaluation/outputs/MANIFEST.sha256` lists SHA-256 hashes of the model code, protocol and artifacts (paths relative to the repository root). It also lists `tfidf_vectorizer.joblib`, which is not shipped because neither the GUI nor the evaluation scripts load it.

## Large files

`task2a_modeling/outputs/artifacts/tfidf_matrix.npz` is about 53 MB, above GitHub's 50 MB warning threshold (the hard limit is 100 MB). All other files are below 20 MB.
