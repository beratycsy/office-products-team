"""
pipeline.py -- shared data, split, feature, re-ranking and evaluation code for
model selection (run_validation.py) and the final run (run_final.py).

load_data, chronological_split, metrics_from_hits, the TF-IDF settings and the
Random / Popularity baselines are unchanged from the 180-day experiment.
"""
import hashlib
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer

from recommender import (ContentRecommender, NEGATIVE_THRESHOLD,
                         POSITIVE_THRESHOLD, TOP_K)

SEED = 42
HERE = Path(__file__).resolve().parent            # task2a_modeling/ (model code, artifacts)
EVAL_DIR = HERE.parent / "task2b_evaluation"      # protocol, reference files, evaluation outputs
PROTOCOL_FILE = EVAL_DIR / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
METRICS = ["Precision@5", "Recall@5", "MAP@5"]
MS_PER_DAY = 86_400_000.0
DATA_FILES = ("interactions.csv", "cleaned_products.csv")
DATA_CANDIDATES = ("task1_extracted/Task1_Berat_Final/data",   # working folder
                   "task1_preprocessing/data",                  # repository layout
                   "Task1/data", "Task1_Berat_Final/data")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def default_data_dir():
    """Task 1 data folder next to this folder (independent of the working dir)."""
    for rel in DATA_CANDIDATES:
        d = HERE.parent / rel
        if all((d / f).exists() for f in DATA_FILES):
            return d
    return HERE.parent / DATA_CANDIDATES[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def code_hash():
    """Identifies the code and protocol that produced a validation result."""
    files = {"protocol.json": EVAL_DIR, "recommender.py": HERE,
             "pipeline.py": HERE, "run_validation.py": EVAL_DIR}
    return {n: sha256(d / n) for n, d in files.items()}


def check_data(data_dir, allow_change=False):
    """Compare the Task 1 files with the verified hashes in protocol.json."""
    record = {}
    for name, expected in PROTOCOL["data_sha256"].items():
        path = Path(data_dir) / name
        if not path.exists():
            raise SystemExit(f"Missing data file: {path}  (use --data <folder>)")
        got = sha256(path)
        record[name] = {"sha256": got, "matches_verified_task1": got == expected}
        if got != expected and not allow_change:
            raise SystemExit(f"{name} differs from the verified Task 1 file.\n"
                             f" expected {expected}\n found    {got}\n"
                             "Re-run with --allow-data-change only after "
                             "recording the change.")
    return record


def load_data(data_dir):
    inter = pd.read_csv(Path(data_dir) / "interactions.csv",
                        dtype={"user_id": str, "parent_asin": str,
                               "rating": np.float32, "timestamp": np.int64})
    prod = pd.read_csv(Path(data_dir) / "cleaned_products.csv",
                       dtype=str, keep_default_na=False)
    prod = prod[prod["cleaned_text"].str.strip() != ""]
    inter = inter[inter["parent_asin"].isin(prod["parent_asin"])]
    return inter, prod.reset_index(drop=True)


def chronological_split(inter, train_frac=0.8):
    """Oldest 80 % of every user's history -> first part, newest -> second.
    At least one interaction per user is kept in each part."""
    inter = inter.sort_values(["user_id", "timestamp", "parent_asin"],
                              kind="mergesort").reset_index(drop=True)
    n = inter.groupby("user_id")["user_id"].transform("size").to_numpy()
    pos = inter.groupby("user_id").cumcount().to_numpy()
    n_train = np.clip(np.floor(train_frac * n).astype(int), 1, n - 1)
    is_train = pos < n_train
    return inter[is_train].copy(), inter[~is_train].copy()


# --------------------------------------------------------------------------- #
# One train / held-out pair as matrices (training interactions only)
# --------------------------------------------------------------------------- #
def decayed_matrix(rows, cols, base, timestamps, half_life_days, shape):
    """user x item matrix with base * 2^(-age / half_life); age is counted from
    the newest of the given interactions of the same user."""
    w = np.asarray(base, dtype=np.float64).copy()
    if half_life_days:
        last = np.full(shape[0], np.iinfo(np.int64).min, dtype=np.int64)
        np.maximum.at(last, rows, timestamps)
        age_days = (last[rows] - timestamps) / MS_PER_DAY
        w *= np.power(2.0, -age_days / half_life_days)
    # very short half-lives would underflow float32 and silently drop items
    w = np.maximum(w, float(np.finfo(np.float32).tiny)).astype(np.float32)
    W = sp.csr_matrix((w, (rows, cols)), shape=shape)
    if W.nnz != len(rows) or not (W.data > 0).all():
        raise RuntimeError("A profile weight vanished or was merged.")
    return W


class Split:
    """Everything an evaluation needs from one train / held-out pair."""

    ARRAYS = ("liked_rows", "liked_cols", "liked_rating", "liked_ts",
              "neg_rows", "neg_cols", "neg_ts", "eligible", "has_liked",
              "item_counts", "category_code")

    def __init__(self, train, holdout, inter, prod):
        self.user_ids = sorted(inter["user_id"].unique())
        self.item_ids = prod["parent_asin"].tolist()
        uidx = pd.Series(np.arange(len(self.user_ids)), index=self.user_ids)
        iidx = pd.Series(np.arange(len(self.item_ids)), index=self.item_ids)
        self.shape = (len(self.user_ids), len(self.item_ids))

        def index(df):
            return (uidx.loc[df["user_id"]].to_numpy(),
                    iidx.loc[df["parent_asin"]].to_numpy())

        r, c = index(train)
        self.seen = sp.csr_matrix((np.ones(len(train), dtype=np.float32), (r, c)),
                                  shape=self.shape)
        liked = train[train.rating >= POSITIVE_THRESHOLD]
        self.liked_rows, self.liked_cols = index(liked)
        self.liked_rating = liked.rating.to_numpy(np.float64)
        self.liked_ts = liked.timestamp.to_numpy(np.int64)
        neg = train[train.rating <= NEGATIVE_THRESHOLD]
        self.neg_rows, self.neg_cols = index(neg)
        self.neg_ts = neg.timestamp.to_numpy(np.int64)

        rel = holdout[holdout.rating >= POSITIVE_THRESHOLD]
        rr, rc = index(rel)
        self.R = sp.csr_matrix((np.ones(len(rel), dtype=np.int8), (rr, rc)),
                               shape=self.shape)
        self.has_liked = np.zeros(self.shape[0], dtype=bool)
        self.has_liked[self.liked_rows] = True
        # eligibility depends on the interactions only, never on a configuration
        self.eligible = np.flatnonzero(self.has_liked & (np.diff(self.R.indptr) > 0))
        self.item_counts = np.asarray(self.seen.sum(0)).ravel()
        category = prod["categories"].where(prod["categories"] != "",
                                            prod["main_category"])
        self.category_code = pd.factorize(category)[0]
        self.info = {
            "train_interactions": len(train),
            "heldout_interactions": len(holdout),
            "relevant_heldout_interactions": len(rel),
            "relevant_on_items_absent_from_train":
                int((~rel.parent_asin.isin(set(train.parent_asin))).sum()),
            "eligible_users": int(len(self.eligible)),
            "train_interactions_rated_2_or_lower": len(neg),
        }

    def weights(self, half_life_days):
        """Liked items: rating x 2^(-age / half_life)."""
        return decayed_matrix(self.liked_rows, self.liked_cols, self.liked_rating,
                              self.liked_ts, half_life_days, self.shape)

    def negative_weights(self, half_life_days):
        """Items rated <= 2: 2^(-age / half_life), no rating weight."""
        return decayed_matrix(self.neg_rows, self.neg_cols,
                              np.ones(len(self.neg_rows)), self.neg_ts,
                              half_life_days, self.shape)

    # cache, so that every worker process starts from identical matrices ------
    def save(self, d):
        d = Path(d)
        sp.save_npz(d / "seen.npz", self.seen)
        sp.save_npz(d / "relevant.npz", self.R)
        np.savez(d / "arrays.npz", **{k: getattr(self, k) for k in self.ARRAYS})
        (d / "ids.json").write_text(json.dumps(
            {"user_ids": self.user_ids, "item_ids": self.item_ids,
             "info": self.info}), encoding="utf-8")

    @classmethod
    def load(cls, d):
        d = Path(d)
        obj = cls.__new__(cls)
        meta = json.loads((d / "ids.json").read_text(encoding="utf-8"))
        obj.user_ids, obj.item_ids = meta["user_ids"], meta["item_ids"]
        obj.info = meta["info"]
        obj.shape = (len(obj.user_ids), len(obj.item_ids))
        obj.seen = sp.load_npz(d / "seen.npz").tocsr()
        obj.R = sp.load_npz(d / "relevant.npz").tocsr()
        with np.load(d / "arrays.npz") as z:
            for k in cls.ARRAYS:
                setattr(obj, k, z[k])
        return obj


def fit_tfidf(train, prod):
    """Vocabulary and IDF are fitted on products in `train` only."""
    cfg = PROTOCOL["unchanged_definitions"]["tfidf"]
    train_items = prod[prod.parent_asin.isin(set(train.parent_asin))]
    vec = TfidfVectorizer(max_features=cfg["max_features"],
                          ngram_range=tuple(cfg["ngram_range"]),
                          min_df=cfg["min_df"], sublinear_tf=cfg["sublinear_tf"],
                          dtype=np.float32)
    vec.fit(train_items["cleaned_text"])
    return vec, vec.transform(prod["cleaned_text"]).tocsr(), len(train_items)


def config_id(half_life_days, scoring, beta):
    return f"h{half_life_days}_{scoring}_b{beta:g}"


# --------------------------------------------------------------------------- #
# Re-ranking experiments (validation only, not part of the model)
# --------------------------------------------------------------------------- #
def popularity_prior(item_counts):
    p = np.log1p(item_counts.astype(np.float64))
    return (p / p.max()).astype(np.float32)


def blend_popularity(scores, prior, alpha):
    """(1-alpha) * s / max(s) + alpha * prior; seen items (-inf) stay excluded."""
    seen = np.isneginf(scores)
    top = scores.max(axis=1, keepdims=True)
    sim = np.divide(scores, top, out=np.zeros_like(scores), where=top > 0)
    out = np.float32(1 - alpha) * sim + np.float32(alpha) * prior
    out[seen] = -np.inf
    return out


def mmr_select(pool, rel_scores, sim, lam, k=TOP_K):
    """Greedy maximal marginal relevance on one user's candidate pool.

    pool: item indices ordered by (score desc, index asc); rel_scores: their
    scores; sim: pool x pool cosine matrix. Returns k item indices.
    """
    s = np.asarray(rel_scores, dtype=np.float64)
    rel = s / s[0] if s[0] > 0 else s                 # keeps the model's order
    chosen = [0]
    closest = sim[0].astype(np.float64).copy()
    while len(chosen) < k:
        value = lam * rel - (1 - lam) * closest
        value[chosen] = -np.inf
        best = np.flatnonzero(value == value.max())
        j = int(best[np.argmin(pool[best])])          # tie: catalogue order
        chosen.append(j)
        closest = np.maximum(closest, sim[j])
    return pool[chosen]


# --------------------------------------------------------------------------- #
# Metrics, selection rule and evaluation
# --------------------------------------------------------------------------- #
def metrics_from_hits(hits, n_relevant, k=TOP_K):
    """hits: (n_users, k) 0/1 matrix, n_relevant: (n_users,) relevant counts."""
    precision = hits.sum(1) / k
    recall = hits.sum(1) / n_relevant
    prec_at_i = np.cumsum(hits, 1) / np.arange(1, k + 1)
    ap = (prec_at_i * hits).sum(1) / np.minimum(n_relevant, k)   # AP@k
    return precision, recall, ap


def hit_matrix(R, rows, items):
    """0/1 matrix: is items[i, k] relevant for user rows[i]?  -1 = no item."""
    valid = items >= 0
    found = np.asarray(R[np.repeat(rows, items.shape[1]),
                         np.where(valid, items, 0).ravel()]).reshape(items.shape)
    return ((found > 0) & valid).astype(float)


def z_value(family_alpha, m):
    """Two-sided normal quantile at level family_alpha / m (Bonferroni)."""
    return float(norm.ppf(1 - family_alpha / (2 * m)))


def paired_interval(ap_candidate, ap_other, z):
    d = ap_candidate - ap_other
    half = z * d.std(ddof=1) / np.sqrt(len(d))
    return {"delta": float(d.mean()), "low": float(d.mean() - half),
            "high": float(d.mean() + half),
            "users_better": int((d > 0).sum()), "users_worse": int((d < 0).sum())}


def pick_stage_winner(aps, incumbent, candidates, z):
    """Stage rule of the protocol. Returns (new incumbent, intervals)."""
    intervals = {c: paired_interval(aps[c], aps[incumbent], z) for c in candidates}
    passing = [c for c in candidates if intervals[c]["low"] > 0]
    winner = max(passing, key=lambda c: aps[c].mean()) if passing else incumbent
    return winner, intervals


def check_lists(rows, items, seen):
    """Every list has 5 distinct item indices, none of them seen in training."""
    if (items < 0).any() or (items >= seen.shape[1]).any():
        raise AssertionError("Invalid item index in a recommendation list.")
    if (np.diff(np.sort(items, axis=1), axis=1) == 0).any():
        raise AssertionError("Duplicate item inside a recommendation list.")
    s = np.asarray(seen[np.repeat(rows, TOP_K), items.ravel()]).ravel()
    if s.any():
        raise AssertionError("A seen item was recommended.")


def list_diversity(items, X, squared_norm, category_code):
    """Per list: 1 - mean pairwise cosine, and number of distinct categories.
    squared_norm: squared length of every row of X (1, or 0 for empty texts)."""
    n, k = items.shape
    S = sp.csr_matrix((np.ones(n * k, dtype=np.float32),
                       (np.repeat(np.arange(n), k), items.ravel())),
                      shape=(n, X.shape[0]))
    total = S @ X
    total_sq = np.asarray(total.multiply(total).sum(1)).ravel()
    own = squared_norm[items].sum(1)
    diversity = 1 - (total_sq - own) / (k * (k - 1))
    codes = np.sort(category_code[items], axis=1)
    return diversity, 1 + (np.diff(codes, axis=1) != 0).sum(1)


def evaluate_many(recommend_fn, names, users, split, batch, threads=1, X=None):
    """recommend_fn(rows) -> one (items (n,5), supported (n,)) pair per name.
    Unsupported users stay in the denominator and score zero on every metric."""
    squared_norm = None if X is None else np.asarray(X.multiply(X).sum(1)).ravel()

    def one(start):
        rows = users[start:start + batch]
        nrel = np.diff(split.R.indptr)[rows].astype(float)
        out = []
        for items, supported in recommend_fn(rows):
            check_lists(rows[supported], items[supported], split.seen)
            P, R, A = metrics_from_hits(hit_matrix(split.R, rows, items), nrel)
            div = np.full(len(rows), np.nan)
            cats = np.full(len(rows), np.nan)
            if X is not None and supported.any():
                div[supported], cats[supported] = list_diversity(
                    items[supported], X, squared_norm, split.category_code)
            out.append((P, R, A, items, supported, div, cats))
        return out

    starts = range(0, len(users), batch)
    t = time.time()
    if threads > 1:
        with ThreadPoolExecutor(threads) as pool:
            parts = list(pool.map(one, starts))
    else:
        parts = [one(s) for s in starts]
    seconds = time.time() - t
    results = {}
    for j, name in enumerate(names):
        P, R, A, I, S, D, C = (np.concatenate([p[j][f] for p in parts])
                               for f in range(7))
        results[name] = {
            "Precision@5": float(P.mean()), "Recall@5": float(R.mean()),
            "MAP@5": float(A.mean()), "users_evaluated": int(len(users)),
            "zero_vector_users": int((~S).sum()),
            "catalog_coverage": len(np.unique(I[S])) / split.shape[1],
            "intra_list_diversity": float(np.nanmean(D)) if X is not None else None,
            "distinct_categories": float(np.nanmean(C)) if X is not None else None,
            "seconds": seconds, "P": P, "R": R, "ap": A, "items": I,
            "supported": S}
    return results


ARRAY_KEYS = ("P", "R", "ap", "items", "supported")


def scalars(result):
    return {k: v for k, v in result.items() if k not in ARRAY_KEYS}


def content_fn(rec, variants=None):
    """Content-based lists through the same method the GUI uses."""
    def fn(rows):
        v = variants or [(rec.scoring, rec.beta)]
        return [(items, supported)
                for items, _, supported in rec.recommend_rows_variants(rows, v)]
    return fn


def popularity_fn(split):
    pop = split.item_counts                               # train popularity

    def fn(rows):
        s = np.tile(pop, (len(rows), 1)).astype(np.float64)
        sc = split.seen[rows].tocoo(); s[sc.row, sc.col] = -np.inf
        return [(ContentRecommender.top_k(s), np.ones(len(rows), dtype=bool))]
    return fn


def random_fn(split):
    """Seeded; must be evaluated with threads=1 to be reproducible."""
    rng = np.random.default_rng(SEED)

    def fn(rows):
        s = rng.random((len(rows), split.shape[1]))
        sc = split.seen[rows].tocoo(); s[sc.row, sc.col] = -np.inf
        return [(ContentRecommender.top_k(s), np.ones(len(rows), dtype=bool))]
    return fn


def environment():
    import joblib, matplotlib, scipy, sklearn
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "joblib": joblib.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(), "processor": platform.processor()}
