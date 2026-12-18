"""Evaluate the frozen 180-day profile on one global chronological 80/20 split.

The split, model and baselines are fixed before scoring. The published GUI
artifacts are not replaced. To repeat, supply a new output directory.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn

# The model code lives in the sibling folder task2a_modeling/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "task2a_modeling"))
import pipeline as pl  # noqa: E402
from recommender import ContentRecommender, POSITIVE_THRESHOLD  # noqa: E402


def run(data, output, threads):
    output.mkdir(parents=True, exist_ok=False)
    model = {"half_life_days": 180, "scoring": "profile", "beta": 0.0}
    protocol = {
        "split": "oldest floor(0.8*N) interactions globally; ties by user_id then parent_asin",
        "catalogue": "products with an interaction in the global training partition",
        "eligibility": "liked training history and >=1 positively rated test item in this catalogue",
        "cutoff": 5,
        "model": model,
        "comparisons": ["Random", "Popularity", "Content-based (180 days)"],
        "seed": pl.SEED,
        "preprocessing_limit": "Task 1 5-core catalogue was filtered using the full review history.",
        "dataset_limit": "Fresh split on the same previously studied Task 1 snapshot.",
        "source_sha256": pl.sha256(Path(__file__)),
        "task2_source_sha256": pl.code_hash(),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    data_record = pl.check_data(data, allow_change=False)
    inter, products = pl.load_data(data)
    inter = inter.sort_values(["timestamp", "user_id", "parent_asin"], kind="mergesort")
    n_train = 4 * len(inter) // 5
    train, test = inter.iloc[:n_train], inter.iloc[n_train:]
    assert int(train.timestamp.max()) <= int(test.timestamp.min())
    assert train.index.intersection(test.index).empty
    assert not inter.duplicated(["user_id", "parent_asin"]).any()

    known = set(train.parent_asin)
    products = products[products.parent_asin.isin(known)].reset_index(drop=True)
    accessible_test = test[test.parent_asin.isin(known)]
    split = pl.Split(train, accessible_test, inter, products)
    positives = int((test.rating >= POSITIVE_THRESHOLD).sum())
    positive_users = test.loc[test.rating >= POSITIVE_THRESHOLD, "user_id"].nunique()
    train_end = int(train.timestamp.max())
    test_start = int(test.timestamp.min())
    previous_train, previous_test = pl.chronological_split(inter)
    previous_index = pd.MultiIndex.from_frame(previous_test[["user_id", "parent_asin"]])
    new_index = pd.MultiIndex.from_frame(test[["user_id", "parent_asin"]])
    old_test_overlap = int(new_index.isin(previous_index).sum())
    del previous_train, previous_test, previous_index, new_index
    print(f"Global split: {len(train):,} train, {len(test):,} test, "
          f"{len(split.eligible):,} eligible users, {len(known):,} known products", flush=True)

    _, features, fitted = pl.fit_tfidf(train, products)
    weights = split.weights(model["half_life_days"])
    recommender = ContentRecommender.from_matrices(
        features, weights, split.seen, split.user_ids, split.item_ids,
        scoring=model["scoring"], beta=model["beta"],
    )
    runs = [
        ("Random", pl.random_fn(split), 256, 1),
        ("Popularity", pl.popularity_fn(split), 256, 1),
        ("Content-based (180 days)", pl.content_fn(recommender), 128, threads),
    ]
    results = {}
    for name, fn, batch, workers in runs:
        result = pl.evaluate_many(fn, [name], split.eligible, split, batch, workers)[name]
        results[name] = result
        print(name, *(f"{m}={result[m]:.6f}" for m in pl.METRICS), flush=True)

    columns = ["model", *pl.METRICS, "users_evaluated", "zero_vector_users", "catalog_coverage"]
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for name, result in results.items():
            writer.writerow({"model": name, **pl.scalars(result)})
    comparison = pl.paired_interval(
        results["Content-based (180 days)"]["ap"], results["Popularity"]["ap"],
        pl.z_value(0.05, 1),
    )
    report = {
        "train_interactions": len(train), "test_interactions": len(test),
        "last_train_utc": pd.to_datetime(train_end, unit="ms", utc=True).isoformat(),
        "first_test_utc": pd.to_datetime(test_start, unit="ms", utc=True).isoformat(),
        "known_products": len(known), "tfidf_fitted_products": fitted,
        "test_interactions_on_unknown_products": len(test) - len(accessible_test),
        "relevant_test_interactions": positives,
        "relevant_test_interactions_on_unknown_products": positives - split.info["relevant_heldout_interactions"],
        "users_with_relevant_test_items": int(positive_users),
        "eligible_users": len(split.eligible),
        "test_interactions_also_in_original_test": old_test_overlap,
        "map_difference_vs_popularity": comparison,
        "data": data_record,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved results in {output}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=pl.default_data_dir())
    cli.add_argument("--output", type=Path, default=pl.EVAL_DIR / "outputs" / "global_holdout")
    cli.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    args = cli.parse_args()
    run(args.data, args.output, args.threads)
