"""
profile_explain.py -- read-only explanation of a user's time-weighted profile.

Task 3 helper. It does not change or replace the Task 2 model. It re-derives,
for ONE user, the profile weights that Task 2 stored in train_weights.npz, so
that the GUI can show which liked training products form the profile:

1. Interactions come from the Task 1 file interactions.csv (read-only).
   Only products in the model catalogue are kept (as in Task 2 load_data).
2. Training part: the user's interactions sorted by timestamp, then
   parent_asin; the oldest floor(0.8 n) interactions, clipped to [1, n-1]
   (Task 2 chronological_split). Test interactions are never used.
3. Liked items: training interactions with rating >= 4.
4. Weight: rating * 2^(-age_days / 180), where age is measured from the
   user's most recent LIKED training interaction (Task 2 Matrices.weights),
   not from today's date.

The result is only shown if it matches the user's row in train_weights.npz
(same products, weights equal within float32 precision). Otherwise the
caller receives verified=False and must not show the explanation.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_FRAC = 0.8
POSITIVE_THRESHOLD = 4.0
HALF_LIFE_DAYS = 180.0
MS_PER_DAY = 86_400_000.0


class InteractionIndex:
    """All interactions sorted by (user_id, timestamp, parent_asin), with the
    row range of every user. Built once; lookups are O(log n)."""

    def __init__(self, csv_path, catalogue_ids):
        d = pd.read_csv(csv_path, dtype={"user_id": str, "parent_asin": str,
                                         "rating": np.float32, "timestamp": np.int64})
        d = d[d["parent_asin"].isin(set(catalogue_ids))]
        d = d.sort_values(["user_id", "timestamp", "parent_asin"],
                          kind="mergesort").reset_index(drop=True)
        users = d["user_id"].to_numpy()
        self.user_ids, self.start = np.unique(users, return_index=True)
        self.end = np.append(self.start[1:], len(d))
        self.asin = d["parent_asin"].to_numpy()
        self.rating = d["rating"].to_numpy()
        self.timestamp = d["timestamp"].to_numpy()

    def rows(self, user_id):
        i = np.searchsorted(self.user_ids, user_id)
        if i >= len(self.user_ids) or self.user_ids[i] != user_id:
            return None
        return slice(self.start[i], self.end[i])


def training_part(n):
    """Number of training interactions for a user with n interactions."""
    return int(np.clip(np.floor(TRAIN_FRAC * n), 1, n - 1))


@dataclass
class ProfileExplanation:
    table: pd.DataFrame          # one row per liked training product
    reference_ms: int            # most recent liked training interaction
    n_interactions: int
    n_training: int
    verified: bool
    max_abs_diff: float
    message: str


def explain(index, rec, user_id):
    """Profile explanation for user_id, verified against rec.W (train_weights)."""
    sl = index.rows(user_id)
    if sl is None or user_id not in rec.user_index:
        return None
    asin = index.asin[sl]
    rating = index.rating[sl]
    ts = index.timestamp[sl]
    n = len(asin)
    n_train = training_part(n)
    asin, rating, ts = asin[:n_train], rating[:n_train], ts[:n_train]   # training only
    liked = rating >= POSITIVE_THRESHOLD
    asin, rating, ts = asin[liked], rating[liked], ts[liked]
    if len(asin) == 0:
        return None
    last = ts.max()
    age_days = (last - ts) / MS_PER_DAY
    w = (rating.astype(np.float64) * np.power(2.0, -age_days / HALF_LIFE_DAYS)).astype(np.float32)

    # Verify against the artifact row (same products, same weights).
    u = rec.user_index[user_id]
    row = rec.W[u]
    art = dict(zip(rec.item_ids[row.indices], row.data))
    same_items = set(art) == set(asin) and len(art) == len(asin)
    max_diff = (float(np.max(np.abs(np.array([art.get(a, np.nan) for a in asin]) - w)))
                if same_items else float("inf"))
    verified = bool(same_items and np.allclose([art[a] for a in asin], w, rtol=1e-6, atol=0))
    if not same_items:
        message = "The liked training products do not match train_weights.npz."
    elif not verified:
        message = "The weights do not match train_weights.npz."
    else:
        message = "Matches train_weights.npz."

    titles = rec.products["product_title"].reindex(asin).fillna("").to_numpy()
    table = pd.DataFrame({
        "parent_asin": asin,
        "product_title": titles,
        "rating": rating.astype(int),
        "review_date_utc": pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d"),
        "age_days": age_days,
        "weight": w,
        "share": w.astype(np.float64) / w.astype(np.float64).sum(),
    }).sort_values(["share", "review_date_utc"], ascending=[False, False]).reset_index(drop=True)
    return ProfileExplanation(table, int(last), n, n_train, verified, max_diff, message)


def default_data_dir(app_dir):
    return Path(app_dir).parent / "task1_preprocessing" / "data"
