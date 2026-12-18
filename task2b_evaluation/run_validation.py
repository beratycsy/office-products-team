"""
run_validation.py -- all experiments of protocol.json on a validation split
taken INSIDE the outer training histories. The outer test interactions are
discarded right after the outer split and are never used here.

Run:  python run_validation.py [--data <folder with the two Task 1 csv files>]

Every evaluation runs in its own process. Finished evaluations are kept and
skipped if the script is started again with unchanged code and protocol.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp

# The model code lives in the sibling folder task2a_modeling/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "task2a_modeling"))
import pipeline as pl  # noqa: E402
from recommender import ContentRecommender

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTPUTS = pl.EVAL_DIR / "outputs"
OUT = OUTPUTS / "validation"
CACHE = OUTPUTS / "cache"
LOG = OUTPUTS / "logs" / "validation_log.txt"
REF = pl.PROTOCOL["reference"]
REF_ID = pl.config_id(REF["half_life_days"], REF["scoring"], REF["beta"])
MAIN = pl.PROTOCOL["main_selection"]
POP = pl.PROTOCOL["popularity_experiment"]
MMR = pl.PROTOCOL["mmr_experiment"]


def log(text):
    line = f"{datetime.now():%H:%M:%S}  {text}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def peak_mb():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 1024 ** 2


def save_result(name, result, extra):
    np.save(OUT / f"ap_{name}.npy", result["ap"])
    record = {"config": name, **pl.scalars(result), **extra,
              "peak_memory_mb": peak_mb(), "code": pl.code_hash()}
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    log(f"{name}: MAP@5={result['MAP@5']:.6f} P@5={result['Precision@5']:.6f} "
        f"R@5={result['Recall@5']:.6f} [{result['seconds']:.0f}s]")


def finished(name):
    f = OUT / f"{name}.json"
    return (f.exists() and (OUT / f"ap_{name}.npy").exists()
            and json.loads(f.read_text(encoding="utf-8"))["code"] == pl.code_hash())


def load_ap(name):
    return np.load(OUT / f"ap_{name}.npy")


def load_result(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #
def prepare(args):
    inter, prod = pl.load_data(args.data)
    outer_train, outer_test = pl.chronological_split(inter)
    del outer_test                                    # not used for selection
    inner, val = pl.chronological_split(outer_train)
    split = pl.Split(inner, val, inter, prod)
    vec, X, n_fit = pl.fit_tfidf(inner, prod)
    split.info.update(tfidf_fit_items=n_fit, vocabulary_size=len(vec.vocabulary_),
                      tfidf_nnz=int(X.nnz))
    split.save(CACHE)
    sp.save_npz(CACHE / "tfidf.npz", X)
    np.save(OUT / "eligible_users.npy", split.eligible)
    (OUT / "split_info.json").write_text(json.dumps(split.info, indent=2),
                                         encoding="utf-8")
    (CACHE / "code.json").write_text(json.dumps(pl.code_hash()), encoding="utf-8")
    log(f"prepared: {split.info}")


def load_cache():
    return pl.Split.load(CACHE), sp.load_npz(CACHE / "tfidf.npz").tocsr()


def build_recommender(split, X, half_life, scoring="profile", beta=0.0,
                      need_negative=False):
    W_neg = split.negative_weights(half_life) if (need_negative or beta > 0) else None
    return ContentRecommender.from_matrices(
        X, split.weights(half_life), split.seen, split.user_ids, split.item_ids,
        W_neg=W_neg, scoring=scoring, beta=beta)


def baselines(args):
    split, X = load_cache()
    for name, fn in (("random", pl.random_fn(split)),
                     ("popularity", pl.popularity_fn(split))):
        r = pl.evaluate_many(fn, [name], split.eligible, split, 500, 1, X)[name]
        save_result(name, r, {"model": name.capitalize(), "threads": 1})


def content(args):
    """One or several (scoring, beta) variants that share a half-life."""
    split, X = load_cache()
    variants = [(s, float(b)) for s, b in
                (v.split(":") for v in args.variants.split(","))]
    names = [pl.config_id(args.half_life, s, b) for s, b in variants]
    rec = build_recommender(split, X, args.half_life,
                            need_negative=any(b > 0 for _, b in variants))
    users = split.eligible
    latency = {}
    sample = np.random.default_rng(pl.SEED).choice(users, 200, replace=False)
    for name, (s, b) in zip(names, variants):
        rec.scoring, rec.beta = s, b
        t = time.perf_counter()
        for u in sample:
            rec.recommend_rows([u])
        latency[name] = (time.perf_counter() - t) / len(sample) * 1000
    results = pl.evaluate_many(pl.content_fn(rec, variants), names, users, split,
                               args.batch, args.threads, X)
    disliked = np.zeros(split.shape[0], dtype=bool)
    disliked[split.neg_rows] = True
    for name, (s, b) in zip(names, variants):
        save_result(name, results[name], {
            "half_life_days": args.half_life, "scoring": s, "beta": b,
            "threads": args.threads, "single_user_latency_ms": latency[name],
            "seconds_shared_with": len(names),
            "eligible_users_with_disliked_train_item": int(disliked[users].sum())})


def final_recommender(split, X):
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    c = sel["selected"]
    return build_recommender(split, X, c["half_life_days"], c["scoring"], c["beta"])


def popularity_blend(args):
    split, X = load_cache()
    rec = final_recommender(split, X)
    prior = pl.popularity_prior(split.item_counts)
    names = [f"popblend_a{a:g}" for a in POP["alphas"]]

    def fn(rows):
        scores = rec.score_users(rows)                 # all users are supported
        ok = np.diff(rec._raw_profiles(rows).indptr) > 0
        out = []
        for a in POP["alphas"]:
            items = np.full((len(rows), 5), -1, dtype=np.int64)
            items[ok] = rec.top_k(pl.blend_popularity(scores[ok], prior, a))
            out.append((items, ok))
        return out

    results = pl.evaluate_many(fn, names, split.eligible, split, args.batch,
                               args.threads, X)
    for name, a in zip(names, POP["alphas"]):
        save_result(name, results[name], {"alpha": a, "threads": args.threads,
                                          "seconds_shared_with": len(names)})


def mmr(args):
    split, X = load_cache()
    rec = final_recommender(split, X)
    lambdas = [1.0] + MMR["lambdas"]                   # 1.0 = sanity check
    names = [f"mmr_l{lam:g}" for lam in lambdas]
    pool_size = MMR["candidate_pool"]

    def fn(rows):
        scores = rec.score_users(rows)
        ok = np.diff(rec._raw_profiles(rows).indptr) > 0
        pools = rec.top_k(scores[ok], pool_size)
        pool_scores = np.take_along_axis(scores[ok], pools, 1)
        lists = [np.full((len(rows), 5), -1, dtype=np.int64) for _ in lambdas]
        for i, row in enumerate(np.flatnonzero(ok)):
            Z = X[pools[i]]
            sim = (Z @ Z.T).toarray()
            for j, lam in enumerate(lambdas):
                lists[j][row] = pl.mmr_select(pools[i], pool_scores[i], sim, lam)
        base = rec.top_k(scores[ok])
        if not np.array_equal(lists[0][ok], base):
            raise AssertionError("MMR with lambda = 1 differs from the model.")
        return [(lst, ok) for lst in lists]

    results = pl.evaluate_many(fn, names, split.eligible, split, args.batch,
                               args.threads, X)
    for name, lam in zip(names, lambdas):
        save_result(name, results[name], {"lambda": lam, "threads": args.threads,
                                          "seconds_shared_with": len(names)})


WORKERS = {"prepare": prepare, "baselines": baselines, "content": content,
           "popularity_blend": popularity_blend, "mmr": mmr}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_worker(args, worker, needed, half_life=None, variants=None):
    if needed and all(finished(n) for n in needed):
        log(f"skip (already finished): {', '.join(needed)}")
        return
    cmd = [sys.executable, "-B", "-W", "ignore", str(pl.EVAL_DIR / "run_validation.py"),
           "--worker", worker, "--data", str(args.data),
           "--threads", str(args.threads), "--batch", str(args.batch)]
    if half_life is not None:
        cmd += ["--half-life", str(half_life), "--variants", variants]
    subprocess.run(cmd, check=True)


def run_content(args, configs):
    """configs: list of dicts that share the half-life."""
    run_worker(args, "content", [pl.config_id(**c) for c in configs],
               configs[0]["half_life_days"],
               ",".join(f"{c['scoring']}:{c['beta']:g}" for c in configs))


def reference_gate():
    """The new code must reproduce the stored 180-day validation result."""
    r = load_result(REF_ID)
    expected = REF["expected_validation"]
    for k in pl.METRICS:
        if abs(r[k] - expected[k]) > 1e-15:
            raise SystemExit(f"GATE FAILED: {k} = {r[k]!r}, expected {expected[k]!r}")
    stored = np.load(pl.EVAL_DIR / "reference" / "validation_ap_180d.npy")
    users = np.load(pl.EVAL_DIR / "reference" / "validation_eligible_users.npy")
    same_users = np.array_equal(users, np.load(OUT / "eligible_users.npy"))
    same_ap = np.array_equal(stored, load_ap(REF_ID))
    record = {"users_identical": bool(same_users), "per_user_ap_identical": bool(same_ap),
              "users": int(len(users)), "metrics": {k: r[k] for k in pl.METRICS}}
    (OUT / "reference_gate.json").write_text(json.dumps(record, indent=2),
                                             encoding="utf-8")
    if not (same_users and same_ap):
        raise SystemExit(f"GATE FAILED: {record}")
    log(f"reference gate passed: {record}")


def select(args):
    """The staged selection of the protocol."""
    z = pl.z_value(MAIN["family_alpha"], MAIN["family_size_m"])
    incumbent = dict(half_life_days=REF["half_life_days"], scoring=REF["scoring"],
                     beta=REF["beta"])
    rows, stages = [], []
    for stage in MAIN["stages_in_order"]:
        key, values = next(iter(stage["candidates"].items()))
        candidates = [{**incumbent, key: v} for v in values]
        if key == "half_life_days":
            for c in candidates:
                run_content(args, [c])
        else:
            run_content(args, candidates)             # shared computation
        ids = [pl.config_id(**c) for c in candidates]
        inc_id = pl.config_id(**incumbent)
        aps = {n: load_ap(n) for n in ids + [inc_id]}
        winner, intervals = pl.pick_stage_winner(aps, inc_id, ids, z)
        for c, n in zip(candidates, ids):
            rows.append({"stage": stage["stage"], "stage_name": stage["name"],
                         "config": n, "incumbent": inc_id, **intervals[n],
                         "passed": intervals[n]["low"] > 0, "stage_winner": n == winner})
        stages.append({"stage": stage["stage"], "name": stage["name"],
                       "incumbent_before": inc_id, "winner": winner})
        log(f"stage {stage['stage']} ({stage['name']}): winner = {winner}")
        incumbent = next((c for c, n in zip(candidates, ids) if n == winner), incumbent)

    final_id = pl.config_id(**incumbent)
    safeguard = None
    if final_id != REF_ID:
        safeguard = pl.paired_interval(load_ap(final_id), load_ap(REF_ID), z)
        if not safeguard["low"] > 0:
            log("final safeguard failed: keeping the reference")
            incumbent = dict(half_life_days=REF["half_life_days"],
                             scoring=REF["scoring"], beta=REF["beta"])
            final_id = REF_ID
    selection = {"selected_id": final_id, "selected": incumbent,
                 "is_reference": final_id == REF_ID, "z_bonferroni": z,
                 "stages": stages, "comparisons": rows,
                 "final_vs_reference": safeguard,
                 "protocol_sha256": pl.sha256(pl.PROTOCOL_FILE),
                 "decided_at": datetime.now().isoformat(timespec="seconds")}
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2),
                                        encoding="utf-8")
    log(f"SELECTED: {final_id}")
    return selection


def row_for(name):
    r = load_result(name)
    r.pop("code")
    return r


def summarise(selection):
    z = selection["z_bonferroni"]
    ref_ap = load_ap(REF_ID)
    compare = {c["config"]: c for c in selection["comparisons"]}
    names = ["random", "popularity", REF_ID, *compare]
    rows = []
    for n in names:
        r = row_for(n)
        ref = pl.paired_interval(load_ap(n), ref_ap, z)
        c = compare.get(n, {})
        r.update(stage=c.get("stage", 0 if n == REF_ID else ""),
                 delta_vs_reference=ref["delta"], vs_reference_low=ref["low"],
                 vs_reference_high=ref["high"], users_better_than_reference=ref["users_better"],
                 users_worse_than_reference=ref["users_worse"],
                 stage_incumbent=c.get("incumbent", ""),
                 delta_vs_incumbent=c.get("delta"), vs_incumbent_low=c.get("low"),
                 vs_incumbent_high=c.get("high"), passed=c.get("passed", ""),
                 selected=n == selection["selected_id"])
        rows.append(r)
    first = ["stage", "config", "half_life_days", "scoring", "beta", "Precision@5",
             "Recall@5", "MAP@5", "stage_incumbent", "delta_vs_incumbent",
             "vs_incumbent_low", "vs_incumbent_high", "passed", "selected",
             "delta_vs_reference", "vs_reference_low", "vs_reference_high"]
    df = pd.DataFrame(rows)
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(OUTPUTS / "experiment_results.csv", index=False)

    base_id = selection["selected_id"]
    base_ap = load_ap(base_id)
    base = row_for(base_id)
    for kind, names, level in (
            ("popularity_blend", [f"popblend_a{a:g}" for a in POP["alphas"]],
             pl.z_value(POP["family_alpha"], POP["family_size_m"])),
            ("mmr", [f"mmr_l{l:g}" for l in MMR["lambdas"]], pl.z_value(0.05, 1))):
        table = [{**base, "config": base_id, "alpha": 0.0} if kind == "popularity_blend"
                 else {**base, "config": base_id, "lambda": 1.0}]
        for n in names:
            r = row_for(n)
            iv = pl.paired_interval(load_ap(n), base_ap, level)
            r.update(compared_with=base_id, delta_MAP=iv["delta"], ci_low=iv["low"],
                     ci_high=iv["high"], users_better=iv["users_better"],
                     users_worse=iv["users_worse"], z=level)
            table.append(r)
        t = pd.DataFrame(table)
        key = "alpha" if kind == "popularity_blend" else "lambda"
        first = ["config", key, "Precision@5", "Recall@5", "MAP@5", "delta_MAP",
                 "ci_low", "ci_high", "intra_list_diversity", "distinct_categories",
                 "catalog_coverage"]
        t[first + [c for c in t.columns if c not in first]].to_csv(
            OUTPUTS / f"{kind}_results.csv", index=False)
    figures(selection)


def short_label(row):
    if row["stage"] == 1:
        return f"half-life {int(row['half_life_days'])} d"
    if row["stage"] == 2:
        return {"max": "weighted max", "top3": "top-3 sum"}[row["scoring"]]
    return f"Rocchio beta {row['beta']:g}"


def figures(selection):
    df = pd.read_csv(OUTPUTS / "experiment_results.csv")
    c = df[df.stage.isin([1, 2, 3])].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    y = np.arange(len(c))
    colors = c.stage.map({1: "C0", 2: "C1", 3: "C2"})
    for i, row in c.iterrows():
        ax.errorbar(row.delta_vs_incumbent, i,
                    xerr=[[row.delta_vs_incumbent - row.vs_incumbent_low],
                          [row.vs_incumbent_high - row.delta_vs_incumbent]],
                    fmt="o", color=colors[i], capsize=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([short_label(r) for _, r in c.iterrows()])
    ax.invert_yaxis(); ax.grid(axis="x", alpha=.3)
    ax.set_xlabel("MAP@5 difference to the stage incumbent (Bonferroni interval)")
    ax.xaxis.label.set_size(8)
    fig.tight_layout(); fig.savefig(OUTPUTS / "validation_comparison.png", dpi=300)
    plt.close(fig)

    p = pd.read_csv(OUTPUTS / "popularity_blend_results.csv")
    m = pd.read_csv(OUTPUTS / "mmr_results.csv").sort_values("lambda")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.8))
    a.plot(p["alpha"], p["MAP@5"], "o-")
    a.set_xlabel("popularity weight alpha"); a.set_ylabel("MAP@5"); a.grid(alpha=.3)
    b.plot(m["intra_list_diversity"], m["MAP@5"], "o-", color="C1")
    for _, r in m.iterrows():
        b.annotate(f"$\\lambda$={r['lambda']:g}",
                   (r["intra_list_diversity"], r["MAP@5"]), fontsize=7)
    b.set_xlabel("intra-list diversity (MMR)"); b.set_ylabel("MAP@5"); b.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUTPUTS / "tradeoffs.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(pl.default_data_dir()))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--allow-data-change", action="store_true")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--half-life", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--variants", help=argparse.SUPPRESS)
    args = ap.parse_args()
    for d in (OUT, CACHE, LOG.parent):
        d.mkdir(parents=True, exist_ok=True)
    if args.worker:
        return WORKERS[args.worker](args)

    t0 = time.time()
    record = {"data": pl.check_data(args.data, args.allow_data_change),
              "code": pl.code_hash(), "threads": args.threads, "batch": args.batch,
              "started_at": datetime.now().isoformat(timespec="seconds"),
              "environment": pl.environment()}
    (OUT / "validation_manifest.json").write_text(json.dumps(record, indent=2),
                                                  encoding="utf-8")
    log("validation started")
    cache_code = CACHE / "code.json"
    if not (cache_code.exists()
            and json.loads(cache_code.read_text(encoding="utf-8")) == pl.code_hash()):
        run_worker(args, "prepare", [])
    # 1) gate: the reference must be reproduced before anything else is scored
    run_content(args, [dict(half_life_days=REF["half_life_days"],
                            scoring=REF["scoring"], beta=REF["beta"])])
    reference_gate()
    run_worker(args, "baselines", ["random", "popularity"])
    # 2) staged selection of the content model
    selection = select(args)
    # 3) separate experiments on the selected model
    stamp = OUT / "separate_experiments_model.txt"
    if stamp.exists() and stamp.read_text() != selection["selected_id"]:
        for f in list(OUT.glob("*popblend*")) + list(OUT.glob("*mmr_*")):
            f.unlink()
    stamp.write_text(selection["selected_id"])
    run_worker(args, "popularity_blend", [f"popblend_a{a:g}" for a in POP["alphas"]])
    run_worker(args, "mmr", [f"mmr_l{l:g}" for l in [1.0] + MMR["lambdas"]])
    summarise(selection)
    log(f"validation finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
