"""Check the archived Task 1 handoff and the reported Task 2 decision."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "task1_preprocessing/validation"
EVALUATION = ROOT / "task2b_evaluation"
OUT = EVALUATION / "outputs"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_counts(counts, run):
    for key in ("interactions", "users", "products"):
        require(counts[key] == run[key], f"Count mismatch for {key}")
    total = run["train_interactions"] + run["test_interactions"]
    require(total == counts["interactions"], "Split total mismatch")


def check_candidates(rows, selected):
    tests = [row for row in rows if row["stage"] in {"1", "2", "3"}]
    require(len({row["config"] for row in tests}) == len(tests) == 9,
            "Expected nine different candidates")
    for row in tests:
        require(float(row["vs_incumbent_low"]) <= 0 and row["passed"] == "False",
                f"Unexpected selection decision for {row['config']}")
    winners = [row["config"] for row in rows if row["selected"] == "True"]
    require(winners == [selected] == ["h180_profile_b0"], "Unexpected winner")


def verify(data=None):
    counts = read_json(VALIDATION / "review_checks.json")
    run = read_json(OUT / "run_summary.json")
    check_counts(counts, run)
    hashes = read_json(EVALUATION / "protocol.json")["data_sha256"]
    require(hashes == counts["sha256"], "Handoff hash record mismatch")
    if data is not None:
        for name in ("interactions.csv", "cleaned_products.csv"):
            require(digest(data / name) == hashes[name], f"Wrong input file {name}")
    with (OUT / "experiment_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        check_candidates(list(csv.DictReader(stream)), run["selected_id"])
    checked = 0
    for line in (OUT / "MANIFEST.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = ROOT / name
        if name == "task2a_modeling/outputs/artifacts/tfidf_vectorizer.joblib" and not path.exists():
            continue  # The original export excludes this optional object.
        require(digest(path) == expected, f"Checksum mismatch for {name}")
        checked += 1
    require(checked >= 17, "Incomplete manifest")
    print(f"Passed: {checked} files, split totals, nine comparisons and 180-day selection.")
    print("Both CSVs verified." if data else "CSV records only. Use --data to check files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing both Task 1 CSVs")
    verify(parser.parse_args().data)
