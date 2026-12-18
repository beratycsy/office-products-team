"""
recommender.py  --  Inference layer of the content-based recommender (Task 2).

Used by BOTH the evaluation pipeline (pipeline.py) and the Streamlit GUI
(Task 3): every content-based list, offline or in the GUI, is produced by
`ContentRecommender.recommend_rows_variants`.

Method
------
1. Every product is a TF-IDF vector built from its cleaned text.
2. Liked products are those rated >= 4 in the TRAINING part of the user's
   history. Their weights (rating x time decay) are stored in train_weights.npz.
3. A candidate gets a positive score by one of three rules ("scoring"):
     profile : cosine to the weighted average of the liked item vectors
     max     : best weighted cosine to a single liked item
     top3    : average of the three best weighted cosines
4. Optionally, beta * cosine to the profile of disliked items (rated <= 2) is
   subtracted (Rocchio negative feedback).
5. Products seen in training are excluded and the top 5 are returned. Equal
   scores are ordered by ascending catalogue position (deterministic).

Which rule is used is read from artifacts/model_config.json. Without that file
the defaults are "profile" and beta = 0.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

POSITIVE_THRESHOLD = 4.0   # rating >= 4  ->  "liked"
NEGATIVE_THRESHOLD = 2.0   # rating <= 2  ->  "disliked"
TOP_K = 5
SCORINGS = ("profile", "max", "top3")
MAX_CHUNK_LIKED = 600      # bounds memory of the item-by-item similarities


class ContentRecommender:
    """Loads the exported artifacts and serves recommendations."""

    def __init__(self, artifact_dir="artifacts"):
        d = Path(artifact_dir)
        cfg_file = d / "model_config.json"
        cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        scoring = cfg.get("scoring", "profile")
        beta = float(cfg.get("negative_beta", 0.0))
        W_neg = None
        if beta != 0.0:                         # required only if it is used
            neg_file = d / "train_negative_weights.npz"
            if not neg_file.exists():
                raise ValueError("Inconsistent artifact set: negative_beta > 0 but "
                                 "train_negative_weights.npz is missing.")
            W_neg = sp.load_npz(neg_file)
        meta = json.loads((d / "index_maps.json").read_text(encoding="utf-8"))
        products = pd.read_csv(d / "product_display.csv", dtype=str,
                               keep_default_na=False).set_index("parent_asin")
        self._init(sp.load_npz(d / "tfidf_matrix.npz"),     # item x vocab, unit rows
                   sp.load_npz(d / "train_weights.npz"),    # weight if liked
                   sp.load_npz(d / "train_seen.npz"),       # 1 if item in train
                   meta["user_ids"], meta["item_ids"], products,
                   W_neg, scoring, beta)

    @classmethod
    def from_matrices(cls, X, W, seen, user_ids, item_ids, products=None,
                      W_neg=None, scoring="profile", beta=0.0):
        """Build a recommender from in-memory matrices (used for validation)."""
        obj = cls.__new__(cls)
        obj._init(X, W, seen, user_ids, item_ids, products, W_neg, scoring, beta)
        return obj

    def _init(self, X, W, seen, user_ids, item_ids, products, W_neg, scoring, beta):
        self.X, self.W, self.seen = X.tocsr(), W.tocsr(), seen.tocsr()
        self.W_neg = None if W_neg is None else W_neg.tocsr()
        self.scoring, self.beta = scoring, float(beta)
        self.user_ids = list(user_ids)
        self.item_ids = np.array(item_ids)
        self.products = products
        n_users, n_items = len(self.user_ids), len(self.item_ids)
        shapes = [self.W.shape, self.seen.shape]
        if self.W_neg is not None:
            shapes.append(self.W_neg.shape)
        if self.X.shape[0] != n_items or any(s != (n_users, n_items) for s in shapes):
            raise ValueError("Inconsistent artifact set: matrix shapes do not "
                             "match the index maps.")
        self._check_variant(self.scoring, self.beta)
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.XT = self.X.T.tocsr()              # converted once, used by every score

    def _check_variant(self, scoring, beta):
        if scoring not in SCORINGS:
            raise ValueError(f"Unknown scoring rule: {scoring}")
        if beta < 0 or (beta > 0 and self.W_neg is None):
            raise ValueError("beta needs to be >= 0 and requires negative weights.")

    # ------------------------------------------------------------------ #
    def _raw_profiles(self, user_rows):
        """sum_i w_ui x_i for each requested user (sparse, not yet normalised)."""
        prof = (self.W[user_rows] @ self.X).tocsr()
        prof.eliminate_zeros()
        return prof

    def has_profile(self, user_id):
        """True if the user is known and has a non-zero content profile."""
        u = self.user_index.get(user_id)
        return u is not None and self._raw_profiles([u]).nnz > 0

    def _multi_interest(self, user_rows, wanted):
        """'max' and/or 'top3' scores computed from item-to-item cosines."""
        n_items = len(self.item_ids)
        out = {s: np.zeros((len(user_rows), n_items), dtype=np.float32) for s in wanted}
        W = self.W[user_rows]
        n_liked = np.diff(W.indptr)
        start = 0
        while start < len(user_rows):
            # users [start, stop) share one similarity block
            stop, total = start, 0
            while stop < len(user_rows) and (stop == start
                                             or total + n_liked[stop] <= MAX_CHUNK_LIKED):
                total += n_liked[stop]
                stop += 1
            a, b = W.indptr[start], W.indptr[stop]
            if b > a:
                items, inv = np.unique(W.indices[a:b], return_inverse=True)
                sims = (self.X[items] @ self.XT).toarray()     # liked x catalogue
                for r in range(start, stop):
                    lo, hi = W.indptr[r], W.indptr[r + 1]
                    if hi == lo:
                        continue
                    w = W.data[lo:hi]
                    # best, second and third weighted cosine per candidate
                    first = np.zeros(n_items, dtype=np.float32)
                    second, third = first.copy(), first.copy()
                    for k, weight in zip(inv[lo - a:hi - a], w):
                        v = sims[k] * weight
                        higher = np.maximum(first, v)
                        v = np.minimum(first, v)
                        first = higher
                        higher = np.maximum(second, v)
                        v = np.minimum(second, v)
                        second = higher
                        np.maximum(third, v, out=third)
                    largest = np.sort(w)[::-1][:3]
                    if "max" in out:
                        out["max"][r] = first / largest[0]
                    if "top3" in out:
                        out["top3"][r] = (first + second + third) / largest.sum()
            start = stop
        return out

    def score_variants(self, user_rows, variants, profiles=None):
        """Scores for several (scoring, beta) pairs, sharing intermediate work.

        Returns one dense array (n_users x n_items) per pair, with seen items set
        to -inf.
        """
        user_rows = np.asarray(user_rows, dtype=np.int64)
        for s, b in variants:
            self._check_variant(s, b)
        positive = {}
        if any(s == "profile" for s, _ in variants):
            if profiles is None:
                profiles = self._raw_profiles(user_rows)
            # Dividing by sum_i w_ui would not change the cosine; L2
            # normalisation makes the profile scale irrelevant.
            positive["profile"] = (normalize(profiles) @ self.XT).toarray()
        multi = {s for s, _ in variants if s != "profile"}
        if multi:
            positive.update(self._multi_interest(user_rows, multi))
        negative = None
        if any(b > 0 for _, b in variants):
            neg = (self.W_neg[user_rows] @ self.X).tocsr()
            negative = (normalize(neg) @ self.XT).toarray()   # zero rows stay zero
        seen = self.seen[user_rows].tocoo()
        out = []
        for s, b in variants:
            scores = positive[s] - np.float32(b) * negative if b > 0 else positive[s].copy()
            scores[seen.row, seen.col] = -np.inf
            out.append(scores)
        return out

    def score_users(self, user_rows, profiles=None):
        """Scores of the configured model (n_users x n_items), seen items -inf."""
        return self.score_variants(user_rows, [(self.scoring, self.beta)], profiles)[0]

    @staticmethod
    def top_k(scores, k=TOP_K):
        """Column indices of the k best scores per row, best first.

        Ties are broken by ascending column index. Raises ValueError if a row
        has fewer than k finite (unseen) candidates.
        """
        n = scores.shape[1]
        if n < k:
            raise ValueError(f"Catalogue has fewer than {k} items.")
        out = np.empty((len(scores), k), dtype=np.int64)
        for r, row in enumerate(scores):
            threshold = np.partition(row, n - k)[n - k]       # k-th largest
            if not np.isfinite(threshold):
                raise ValueError(f"Fewer than {k} unseen candidates.")
            cand = np.flatnonzero(row >= threshold)           # includes all ties
            out[r] = cand[np.lexsort((cand, -row[cand]))[:k]]
        return out

    def recommend_rows_variants(self, user_rows, variants):
        """Top-5 for a batch of user rows, for each (scoring, beta) pair.

        Returns a list of (items, scores, supported). Rows of users with a zero
        profile (no liked training item, or only zero item vectors) are marked
        unsupported and filled with -1 / NaN: no list is invented for them.
        """
        user_rows = np.asarray(user_rows, dtype=np.int64)
        profiles = self._raw_profiles(user_rows)
        supported = np.diff(profiles.indptr) > 0
        result = [(np.full((len(user_rows), TOP_K), -1, dtype=np.int64),
                   np.full((len(user_rows), TOP_K), np.nan, dtype=np.float64),
                   supported) for _ in variants]
        if supported.any():
            where = np.flatnonzero(supported)
            all_scores = self.score_variants(user_rows[where], variants, profiles[where])
            for (items, sims, _), scores in zip(result, all_scores):
                idx = self.top_k(scores)
                items[where] = idx
                sims[where] = np.take_along_axis(scores, idx, 1)
        return result

    def recommend_rows(self, user_rows):
        """(items, similarities, supported) of the configured model."""
        return self.recommend_rows_variants(user_rows, [(self.scoring, self.beta)])[0]

    def recommend_top_5(self, user_id):
        """Return a DataFrame with the top-5 products for `user_id`.

        Raises KeyError for an unknown user and ValueError for a user whose
        content profile cannot be built.
        """
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user ID: {user_id}")
        u = self.user_index[user_id]
        items, sims, supported = self.recommend_rows([u])
        if not supported[0]:
            raise ValueError("User has no usable rating >= 4 in training data.")
        out = self.products.loc[self.item_ids[items[0]]].reset_index()
        out.insert(0, "rank", range(1, len(out) + 1))
        out["similarity"] = sims[0].astype(np.float32)
        return out
