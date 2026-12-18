# Office Products · Task 1

The two CSVs are ready to use. They contain **1,800,878 interactions**, **223,308 users**, and **77,551 parent products** from the Amazon Reviews 2023 Office Products category. Each user has reviewed at least five distinct products, and each product has reviews from at least five distinct users.

## Folder guide

| Location | Contents |
| --- | --- |
| [README.md](README.md) | Instructions for using the data, including the report in an IEEE paper, and reproducing the results. |
| [data/](data/) | [interactions.csv](data/interactions.csv) contains user ID, parent product ID, star rating, and Unix timestamp in milliseconds. [cleaned_products.csv](data/cleaned_products.csv) stores content once per product. The [data guide](data/README.md) explains the columns and key. |
| [code/](code/) | Python preprocessing and compact export scripts, dependency versions, and a Windows launcher. |
| [report/](report/) | [EDA findings](report/EDA_summary.md), an [IEEE LaTeX section file](report/report_sections.tex), four PNG figures, and their aggregate data. |
| [validation/](validation/) | [Counts for each stage](validation/preprocessing_counts.csv), the [quality audit](validation/data_quality_audit.csv), [CSV checks](validation/validation_results.json), and [handoff verification](validation/handoff_validation.json). |

## Using the data

Read both IDs as strings. Join the tables on `parent_asin` when an interaction needs product attributes. Each interaction matches exactly one product. Use `cleaned_text` from the product table for content processing. Reading the two tables separately avoids repeating the same product text for every review. The ready-to-use tables and report require no raw inputs or preprocessing installation.

The final data retain 14.02% of the original 12,845,712 reviews. The audit records one invalid rating, 130,590 exact duplicate records, and 25,773 further interactions removed when retaining the latest event per user and parent product. The metadata join preserved the number of interactions. The stage table records every iteration of the 5-core filter.

## Scope of the data

The 5-core filter uses the full review history before the train/test split. For example, a user's fifth review may occur in the test period but still determine whether the user is included. The same rule selects frequently reviewed products. A chronological split preserves the order of the retained reviews, but this earlier selection can still introduce temporal selection bias.

See [the Task 1 review](TASK1_REVIEW.md) for the checks and their limits.

## Including the report

Use `graphicx` and `url` (or `hyperref`) in the IEEE paper preamble. Place the paper's main TeX file beside the `report/` folder. Compile from the folder that contains the main TeX file. In the document body use `\input{report/report_sections.tex}`. The four graphics paths begin with `report/figures/`. Sources appear in the section text and EDA summary. The sections do not require a separate bibliography.

## Reproducing Task 1 from raw inputs

Place `Office_Products.jsonl` and `meta_Office_Products.jsonl` beside this README. Both measured inputs were uncompressed JSON Lines. Compare their SHA-256 hashes with [the original input manifest](validation/input_manifest.json). Use Python 3.12 and run these PowerShell commands from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\code\requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader -d nltk_data stopwords wordnet averaged_perceptron_tagger_eng
.\code\run_task1.ps1 -PythonExecutable .\.venv\Scripts\python.exe
```

The launcher runs `code/task1_preprocessing.py` and then `code/create_handoff.py`. The first script writes the full joined CSV to `task1_outputs/cleaned_data.csv`, exports the full product table, and generates `task1_outputs/report/` and `task1_outputs/validation/`. The second writes the compact CSV pair to `task1_outputs/data/` and compares every interaction with the four source fields in order. To repeat only the compact export after preprocessing, run `.\.venv\Scripts\python.exe .\code\create_handoff.py`.

Processing streams the inputs in batches of 50,000 records. DuckDB uses a 2 GB query memory limit and disk spill. Allow tens of gigabytes of free disk for the full joined CSV, checkpoints, and intermediate tables. `work/` holds the database, transient files, and processing log. Run one instance at a time and repeat the same command to resume with the same raw inputs. The [recorded environment](validation/environment.json) identifies the packages, language resources, and preprocessing script used for the verified data run. The environment record describes the original data run. The review checks describe the current code and the two delivered CSVs.

