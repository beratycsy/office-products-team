"""
run_final.py -- refit the configuration chosen by run_validation.py on the
complete outer training set, export a complete artifact set, evaluate it ONCE
on the outer test set and run consistency checks.

NOTE: this outer test set had been inspected before (first content-based model
and the 180-day model), so it does NOT give an unbiased estimate.

Run:  python run_final.py [--data <folder>]
No earlier model folder is needed; published earlier results are read from
reference/. The script refuses to run when final results already exist.
"""
import argparse
import json
import sys
import time
from datetime import datetime

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp

import pipeline as pl
from recommender import ContentRecommender

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pl.EVAL_DIR / "outputs"                      # evaluation results (task2b_evaluation)
ART = pl.HERE / "outputs" / "artifacts"            # exported model (task2a_modeling)
REFDIR = pl.EVAL_DIR / "reference"
BASE_ARTIFACTS = ["tfidf_vectorizer.joblib", "tfidf_matrix.npz", "train_weights.npz",
                  "train_seen.npz", "index_maps.json", "product_display.csv",
                  "model_config.json"]
LABEL_REF = "Content-based, 180-day profile (published earlier)"
LABEL_FIRST = "Content-based, first version (published earlier)"


def log(text):
    line = f"{datetime.now():%H:%M:%S}  {text}"
    print(line, flush=True)
    with open(OUT / "logs" / "final_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def model_label(c):
    parts = [{"profile": "profile", "max": "weighted max",
              "top3": "top-3 sum"}[c["scoring"]], f"half-life {c['half_life_days']} d"]
    if c["beta"] > 0:
        parts.append(f"negative beta {c['beta']:g}")
    return "Content-based (" + ", ".join(parts) + ")"


def export(vec, X, W, W_neg, split, prod, cfg):
    ART.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, ART / "tfidf_vectorizer.joblib")
    sp.save_npz(ART / "tfidf_matrix.npz", X)
    sp.save_npz(ART / "train_weights.npz", W)
    sp.save_npz(ART / "train_seen.npz", split.seen)
    neg_file = ART / "train_negative_weights.npz"
    if W_neg is not None:
        sp.save_npz(neg_file, W_neg)
    elif neg_file.exists():
        neg_file.unlink()
    (ART / "index_maps.json").write_text(json.dumps(
        {"user_ids": split.user_ids, "item_ids": split.item_ids}), encoding="utf-8")
    disp = prod.copy()
    disp["category"] = disp["categories"].where(disp["categories"] != "",
                                                disp["main_category"])
    disp["store"] = disp["store"] if "store" in disp.columns else ""
    disp[["parent_asin", "product_title", "category", "main_category", "store"]] \
        .to_csv(ART / "product_display.csv", index=False)
    (ART / "model_config.json").write_text(json.dumps(
        {"scoring": cfg["scoring"], "half_life_days": cfg["half_life_days"],
         "negative_beta": cfg["beta"]}, indent=2), encoding="utf-8")


def full_checks(rec, split, e, batch):
    """Checks on the exported artifacts, loaded from disk exactly like the GUI."""
    report = {}
    eligible = split.eligible
    all_users = np.arange(split.shape[0])
    rest = np.setdiff1d(all_users[split.has_liked], eligible)
    unsupported = [int(u) for u in eligible[~e["supported"]]]
    for s in range(0, len(rest), batch):          # supported but not evaluated
        rows = rest[s:s + batch]
        items, _, supported = rec.recommend_rows(rows)
        pl.check_lists(rows[supported], items[supported], split.seen)
        unsupported += rows[~supported].tolist()
    n_liked = int(split.has_liked.sum())
    report["users_with_liked_train_item_checked"] = n_liked
    report["supported_users_with_5_distinct_unseen"] = n_liked - len(unsupported)
    report["zero_vector_profile_users"] = len(unsupported)

    no_liked = all_users[~split.has_liked]
    for u in no_liked:
        try:
            rec.recommend_top_5(split.user_ids[u])
        except ValueError:
            continue
        raise AssertionError("User without positive training item got a list.")
    report["users_without_liked_train_item_raise_ValueError"] = int(len(no_liked))
    try:
        rec.recommend_top_5("THIS_USER_DOES_NOT_EXIST")
        raise AssertionError("Unknown user accepted.")
    except KeyError:
        report["unknown_user_raises_KeyError"] = True

    rng = np.random.default_rng(pl.SEED)
    pick = np.sort(rng.choice(np.flatnonzero(e["supported"]), 500, replace=False))
    lowest = np.inf
    for i in pick:                                 # GUI call == evaluation list
        df = rec.recommend_top_5(split.user_ids[eligible[i]])
        assert list(df.parent_asin) == list(rec.item_ids[e["items"][i]])
        assert df.parent_asin.nunique() == 5 and df.similarity.is_monotonic_decreasing
        lowest = min(lowest, float(df.similarity.min()))
    report["gui_call_equals_evaluation_list_users"] = int(len(pick))
    report["lowest_score_in_those_lists"] = lowest
    rows = eligible[pick]
    a = np.concatenate([rec.recommend_rows(rows[s:s + 7])[0]
                        for s in range(0, len(rows), 7)])
    assert np.array_equal(a, e["items"][pick])
    report["batch_size_invariance_users"] = int(len(rows))
    t = time.perf_counter()
    for u in rows[:200]:
        rec.recommend_rows([u])
    report["single_user_latency_ms"] = (time.perf_counter() - t) / 200 * 1000
    return report


def figure(res):
    short = {"Random": "Random", "Popularity": "Popularity",
             LABEL_FIRST: "Content, first version", LABEL_REF: "Content, 180-day"}
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    w = 0.8 / len(res)
    for k, row in res.reset_index(drop=True).iterrows():
        ax.bar(np.arange(3) + (k - (len(res) - 1) / 2) * w,
               [row[x] for x in pl.METRICS], w,
               label=short.get(row["model"], row["model"]))
    ax.set_xticks(range(3)); ax.set_xticklabels(pl.METRICS); ax.set_ylabel("score")
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "performance_comparison.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(pl.default_data_dir()))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--allow-data-change", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if (OUT / "evaluation_results.csv").exists():
        raise SystemExit("Final results already exist; the selected model is "
                         "evaluated on the outer test set only once.")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    data_record = pl.check_data(args.data, args.allow_data_change)
    sel = json.loads((OUT / "validation" / "selection.json").read_text(encoding="utf-8"))
    if sel["protocol_sha256"] != pl.sha256(pl.PROTOCOL_FILE):
        raise SystemExit("protocol.json changed after the selection.")
    cfg = sel["selected"]
    log(f"selected configuration: {sel['selected_id']}")

    inter, prod = pl.load_data(args.data)
    train, test = pl.chronological_split(inter)
    split = pl.Split(train, test, inter, prod)
    t = time.time()
    vec, X, n_fit = pl.fit_tfidf(train, prod)
    W = split.weights(cfg["half_life_days"])
    W_neg = split.negative_weights(cfg["half_life_days"]) if cfg["beta"] > 0 else None
    fit_seconds = time.time() - t
    export(vec, X, W, W_neg, split, prod, cfg)
    rec = ContentRecommender(ART)                 # same loader as the GUI
    log(f"train={len(train):,} test={len(test):,} eligible={len(split.eligible):,}")

    label = model_label(cfg)
    runs = [("Random", pl.random_fn(split), 500, 1),
            ("Popularity", pl.popularity_fn(split), 500, 1),
            (label, pl.content_fn(rec), args.batch, args.threads)]
    results = {}
    for name, fn, batch, threads in runs:
        results[name] = pl.evaluate_many(fn, [name], split.eligible, split,
                                         batch, threads, X)[name]
        r = results[name]
        log(f"{name}: " + " ".join(f"{k}={r[k]:.6f}" for k in pl.METRICS)
            + f" [{r['seconds']:.0f}s]")
    e = results[label]
    np.save(OUT / "test_ap_selected.npy", e["ap"])

    # earlier published results, copied from their output files into reference/
    published = pd.read_csv(REFDIR / "test_results_180d.csv")
    old_summary = json.loads((REFDIR / "test_run_summary_180d.json")
                             .read_text(encoding="utf-8"))
    ref_row = published[published.model.str.startswith("Content")].iloc[0]
    first_row = next(r for r in old_summary["baseline_published_results"]
                     if r["model"].startswith("Content"))

    def row(name, r, source):
        return {"model": name, **{k: r[k] for k in pl.METRICS},
                "users_evaluated": int(r["users_evaluated"]), "source": source}

    this_run = "this run (reproduction of the 180-day result)" \
        if sel["is_reference"] else "this run"
    table = [row("Random", results["Random"], "this run"),
             row("Popularity", results["Popularity"], "this run"),
             row(LABEL_FIRST, first_row,
                 "reference/test_run_summary_180d.json (older tie order)")]
    if not sel["is_reference"]:
        table.append(row(LABEL_REF, ref_row, "reference/test_results_180d.csv"))
    table.append(row(label, e, this_run))
    res = pd.DataFrame(table)
    res.to_csv(OUT / "evaluation_results.csv", index=False)

    comparison = {"published_180d": {k: float(ref_row[k]) for k in pl.METRICS},
                  "relative_change_vs_180d": {
                      k: e[k] / float(ref_row[k]) - 1 for k in pl.METRICS}}
    for name in ("Random", "Popularity"):
        old = published[published.model == name].iloc[0]
        comparison[f"{name.lower()}_reproduced"] = bool(
            all(abs(results[name][k] - old[k]) < 1e-15 for k in pl.METRICS))
    if sel["is_reference"]:
        comparison["reference_reproduced"] = bool(
            all(abs(e[k] - ref_row[k]) < 1e-15 for k in pl.METRICS))

    log("running checks ...")
    checks = full_checks(rec, split, e, args.batch)

    # sample user rule unchanged: first eligible user
    sample_user = split.user_ids[int(split.eligible[0])]
    rec.recommend_top_5(sample_user).to_csv(OUT / "sample_recommendation.csv", index=False)
    hist = train[train.user_id == sample_user].merge(
        prod[["parent_asin", "product_title"]], on="parent_asin")
    hist[["user_id", "parent_asin", "rating", "timestamp", "product_title"]] \
        .to_csv(OUT / "sample_user_history.csv", index=False)
    rng = np.random.default_rng(pl.SEED)
    extra = rng.choice(split.eligible[e["supported"]], 5, replace=False)
    pd.concat([rec.recommend_top_5(split.user_ids[u]).assign(user_id=split.user_ids[u])
               for u in [split.eligible[0], *extra]]) \
        .to_csv(OUT / "sample_recommendations_multi.csv", index=False)
    figure(res)

    artifacts = BASE_ARTIFACTS + (["train_negative_weights.npz"] if W_neg is not None else [])
    users_sample = split.eligible[:5000]
    summary = {
        "interactions": len(inter), "users": split.shape[0], "products": split.shape[1],
        "train_interactions": len(train), "test_interactions": len(test),
        "relevant_test_interactions": split.info["relevant_heldout_interactions"],
        "relevant_test_interactions_on_items_absent_from_train":
            split.info["relevant_on_items_absent_from_train"],
        "eligible_users": int(len(split.eligible)),
        "tfidf_shape": list(X.shape), "tfidf_nnz": int(X.nnz), "tfidf_fit_items": n_fit,
        "selected_id": sel["selected_id"], "config": cfg, "is_reference": sel["is_reference"],
        "test_set_previously_inspected": True,
        "catalog_coverage_first_5000_users": len(np.unique(
            e["items"][:len(users_sample)][e["supported"][:len(users_sample)]]))
            / split.shape[1],
        "catalog_coverage_all_evaluated_users": e["catalog_coverage"],
        "intra_list_diversity": e["intra_list_diversity"],
        "distinct_categories_per_list": e["distinct_categories"],
        "comparison": comparison, "checks": checks, "data": data_record,
        "runtime_seconds": {"fit": fit_seconds,
                            **{k: v["seconds"] for k, v in results.items()},
                            "total": time.time() - t0},
        "artifact_mb": {f: (ART / f).stat().st_size / 1024 ** 2 for f in artifacts},
        "environment": pl.environment(), "threads": args.threads, "seed": pl.SEED,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    files = [pl.HERE / "recommender.py", pl.PROTOCOL_FILE,
             *[ART / f for f in artifacts],
             *[OUT / f for f in ("evaluation_results.csv", "run_summary.json",
                                 "experiment_results.csv",
                                 "popularity_blend_results.csv", "mmr_results.csv",
                                 "performance_comparison.png",
                                 "validation_comparison.png", "tradeoffs.png",
                                 "sample_recommendation.csv")]]
    (OUT / "MANIFEST.sha256").write_text("".join(
        f"{pl.sha256(f)}  {f.relative_to(pl.HERE.parent).as_posix()}\n" for f in files),
        encoding="utf-8")
    log(json.dumps({"checks": checks, "comparison": comparison}, indent=2))
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
