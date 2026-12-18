"""
Fast unit checks on small synthetic data (no Task 1 files needed).
Run:  python test_unit.py
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import pipeline as pl
import recommender as rc
from recommender import ContentRecommender

DAY = 86_400_000


# --------------------------------------------------------------------------- #
# synthetic data and brute-force reference implementations
# --------------------------------------------------------------------------- #
def synthetic(n_users=60, n_items=50, n_terms=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n_items, n_terms)) * (rng.random((n_items, n_terms)) < 0.25)
    X[X.sum(1) == 0, 0] = 1
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    rows = []
    for u in range(n_users):
        n = rng.integers(5, 16)
        items = rng.choice(n_items, n, replace=False)
        times = rng.integers(0, 2000, n) * DAY
        for i, t in zip(items, times):
            rows.append((f"u{u:03d}", f"p{i:03d}", float(rng.integers(1, 6)), int(t)))
    inter = pd.DataFrame(rows, columns=["user_id", "parent_asin", "rating", "timestamp"])
    prod = pd.DataFrame({"parent_asin": [f"p{i:03d}" for i in range(n_items)],
                         "categories": [f"c{i % 4}" for i in range(n_items)],
                         "main_category": "m"})
    train, test = pl.chronological_split(inter)
    return pl.Split(train, test, inter, prod), sp.csr_matrix(X), train, test


def build(split, X, H=180, scoring="profile", beta=0.0):
    products = pd.DataFrame({"parent_asin": split.item_ids}).set_index("parent_asin")
    return ContentRecommender.from_matrices(
        X, split.weights(H), split.seen, split.user_ids, split.item_ids, products,
        W_neg=split.negative_weights(H), scoring=scoring, beta=beta)


def brute_scores(train, split, X, user, H, scoring, beta):
    """Direct implementation of the formulas of protocol.json for one user."""
    Z = X.toarray().astype(np.float64)
    index = {a: i for i, a in enumerate(split.item_ids)}
    t = train[train.user_id == user]
    liked, bad = t[t.rating >= 4], t[t.rating <= 2]
    cos = lambda v: Z @ (v / np.linalg.norm(v))
    ids = [index[a] for a in liked.parent_asin]
    w = (liked.rating * 2.0 ** (-(liked.timestamp.max() - liked.timestamp) / DAY / H)
         ).to_numpy()
    if scoring == "profile":
        s = cos((w[:, None] * Z[ids]).sum(0))
    else:
        m = w[:, None] * (Z[ids] @ Z.T)
        if scoring == "max":
            s = m.max(0) / w.max()
        else:
            s = np.sort(m, axis=0)[::-1][:3].sum(0) / np.sort(w)[::-1][:3].sum()
    if beta and len(bad):
        nid = [index[a] for a in bad.parent_asin]
        nw = (2.0 ** (-(bad.timestamp.max() - bad.timestamp) / DAY / H)).to_numpy()
        s = s - beta * cos((nw[:, None] * Z[nid]).sum(0))
    s[[index[a] for a in t.parent_asin]] = -np.inf
    return s


def reference_metrics(rec_list, relevant):
    hits, total = 0, 0.0
    for k, item in enumerate(rec_list, 1):
        if item in relevant:
            hits += 1
            total += hits / k
    return hits / 5, hits / len(relevant), total / min(len(relevant), 5)


# --------------------------------------------------------------------------- #
def test_metrics_and_hits():
    rng = np.random.default_rng(0)
    R = sp.csr_matrix((rng.random((200, 40)) < 0.2).astype(np.int8))
    R = R[np.flatnonzero(np.diff(R.indptr) > 0)]
    rows = np.arange(R.shape[0])
    items = np.array([rng.choice(40, 5, replace=False) for _ in rows])
    items[3] = -1                                      # unsupported user
    items[4, 0] = 39
    got = pl.metrics_from_hits(pl.hit_matrix(R, rows, items),
                               np.diff(R.indptr).astype(float))
    for u in rows:
        relevant = set(R[u].indices.tolist())
        np.testing.assert_allclose([g[u] for g in got],
                                   reference_metrics(items[u], relevant))
    assert all(g[3] == 0 for g in got)


def test_split():
    rows = [("u", f"p{i}", 5.0, t) for i, t in enumerate([9, 1, 5, 3, 7, 11, 2, 8, 4, 6])]
    rows += [("v", "p0", 5.0, 1), ("v", "p1", 5.0, 2)]
    df = pd.DataFrame(rows, columns=["user_id", "parent_asin", "rating", "timestamp"])
    train, test = pl.chronological_split(df)
    inner, val = pl.chronological_split(train)
    u = lambda d: d[d.user_id == "u"].timestamp
    assert (len(u(train)), len(u(test)), len(u(inner)), len(u(val))) == (8, 2, 6, 2)
    assert u(inner).max() < u(val).min() and u(val).max() < u(test).min()
    keys = lambda d: set(zip(d.user_id, d.parent_asin))
    assert not (keys(inner) | keys(val)) & keys(test)


def test_ties_and_exclusion():
    s = np.array([[0.5, 0.9, 0.5, 0.5, -np.inf, 0.5, 0.5, 0.5]])
    assert ContentRecommender.top_k(s).tolist() == [[1, 0, 2, 3, 5]]
    assert ContentRecommender.top_k(np.zeros((1, 9))).tolist() == [[0, 1, 2, 3, 4]]
    try:
        ContentRecommender.top_k(np.array([[1, 1, 1, 1, -np.inf, -np.inf]]))
    except ValueError:
        return
    raise AssertionError("fewer than 5 unseen candidates must raise")


def test_time_decay_and_underflow():
    train = pd.DataFrame({"user_id": ["u"] * 3, "parent_asin": ["a", "b", "c"],
                          "rating": [5.0, 4.0, 1.0],
                          "timestamp": [0, 180 * DAY, 999 * DAY]})
    prod = pd.DataFrame({"parent_asin": ["a", "b", "c"], "categories": "",
                         "main_category": ""})
    s = pl.Split(train, train.iloc[:0], train, prod)
    # age is measured from the latest LIKED item, so the 1-star item is ignored
    np.testing.assert_allclose(s.weights(180).toarray(), [[2.5, 4, 0]], rtol=1e-6)
    np.testing.assert_allclose(s.negative_weights(180).toarray(), [[0, 0, 1]])
    train.loc[1, "timestamp"] = 20_000 * DAY           # 2^-666 underflows float32
    s = pl.Split(train, train.iloc[:0], train, prod)
    W = s.weights(30)
    assert W.nnz == 2 and (W.data > 0).all()


def test_scoring_rules_match_formulas():
    split, X, train, _ = synthetic()
    rec = build(split, X)
    users = np.flatnonzero(split.has_liked)
    variants = [(s, b) for s in rc.SCORINGS for b in (0.0, 0.25)]
    got = rec.score_variants(users, variants)
    for (scoring, beta), scores in zip(variants, got):
        for row, u in enumerate(users):
            want = brute_scores(train, split, X, split.user_ids[u], 180, scoring, beta)
            finite = np.isfinite(want)
            assert np.array_equal(finite, np.isfinite(scores[row]))
            np.testing.assert_allclose(scores[row][finite], want[finite], atol=2e-5)


def test_no_negative_item_leaves_scores_unchanged():
    split, X, train, _ = synthetic()
    rec = build(split, X)
    disliked = set(train[train.rating <= 2].user_id)
    users = np.array([i for i in np.flatnonzero(split.has_liked)
                      if split.user_ids[i] not in disliked])
    assert len(users) > 0
    for s in rc.SCORINGS:
        a, b = rec.score_variants(users, [(s, 0.0), (s, 0.5)])
        assert np.array_equal(a, b)


def test_batch_and_chunk_invariance():
    split, X, _, _ = synthetic(seed=3)
    rec = build(split, X)
    users = np.arange(split.shape[0])
    variants = [("profile", 0.0), ("max", 0.1), ("top3", 0.0)]
    full = rec.recommend_rows_variants(users, variants)
    old = rc.MAX_CHUNK_LIKED
    try:
        rc.MAX_CHUNK_LIKED = 7                         # force many small chunks
        one = [rec.recommend_rows_variants([u], variants) for u in users]
        chunked = rec.recommend_rows_variants(users, variants)
    finally:
        rc.MAX_CHUNK_LIKED = old
    for j in range(len(variants)):
        assert np.array_equal(full[j][0], np.concatenate([o[j][0] for o in one]))
        assert np.array_equal(full[j][0], chunked[j][0])
        ok = full[j][2]
        np.testing.assert_allclose(full[j][1][ok], chunked[j][1][ok], atol=1e-6)


def test_unsupported_users_and_interface():
    X = np.eye(8, dtype=np.float32); X[7] = 0           # item 7: zero vector
    W = np.zeros((3, 8), dtype=np.float32); W[0, 0] = 5; W[2, 7] = 5
    seen = (W > 0).astype(np.float32); seen[1, 2] = 1   # user 1: nothing liked
    products = pd.DataFrame({"parent_asin": [f"p{i}" for i in range(8)],
                             "product_title": "t", "category": "c",
                             "main_category": "m", "store": ""}
                            ).set_index("parent_asin")
    for scoring in rc.SCORINGS:
        rec = ContentRecommender.from_matrices(
            sp.csr_matrix(X), sp.csr_matrix(W), sp.csr_matrix(seen),
            ["ok", "nolike", "zerovec"], list(products.index), products,
            scoring=scoring)
        out = rec.recommend_top_5("ok")
        assert list(out.columns) == ["rank", "parent_asin", "product_title",
                                     "category", "main_category", "store",
                                     "similarity"]
        assert len(out) == 5 and "p0" not in set(out.parent_asin)
        for uid in ("nolike", "zerovec"):
            assert not rec.has_profile(uid)
            try:
                rec.recommend_top_5(uid)
            except ValueError:
                continue
            raise AssertionError(uid)
        try:
            rec.recommend_top_5("nobody")
        except KeyError:
            continue
        raise AssertionError("unknown user")


def test_artifact_config_roundtrip():
    split, X, _, _ = synthetic()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        sp.save_npz(d / "tfidf_matrix.npz", X)
        sp.save_npz(d / "train_weights.npz", split.weights(180))
        sp.save_npz(d / "train_seen.npz", split.seen)
        (d / "index_maps.json").write_text(json.dumps(
            {"user_ids": split.user_ids, "item_ids": split.item_ids}))
        pd.DataFrame({"parent_asin": split.item_ids}).to_csv(
            d / "product_display.csv", index=False)
        old = ContentRecommender(d)                    # no model_config.json
        assert (old.scoring, old.beta, old.W_neg) == ("profile", 0.0, None)
        (d / "model_config.json").write_text(json.dumps(
            {"scoring": "top3", "negative_beta": 0.25}))
        try:
            ContentRecommender(d)
        except ValueError:
            pass
        else:
            raise AssertionError("missing negative weights must raise")
        sp.save_npz(d / "train_negative_weights.npz", split.negative_weights(180))
        new = ContentRecommender(d)
        mem = build(split, X, scoring="top3", beta=0.25)
        uid = split.user_ids[int(np.flatnonzero(split.has_liked)[0])]
        assert new.recommend_top_5(uid).equals(mem.recommend_top_5(uid))


def test_cache_roundtrip():
    split, X, _, _ = synthetic()
    with tempfile.TemporaryDirectory() as d:
        split.save(d)
        other = pl.Split.load(d)
    assert (split.weights(30) != other.weights(30)).nnz == 0
    assert (split.R != other.R).nnz == 0 and np.array_equal(split.eligible, other.eligible)


def test_popularity_blend():
    s = np.array([[0.2, 0.4, -np.inf, 0.1], [0.0, 0.0, 0.0, -np.inf]], dtype=np.float32)
    p = pl.popularity_prior(np.array([0.0, 1.0, 100.0, 10.0]))
    out = pl.blend_popularity(s, p, 0.2)
    want = 0.8 * np.array([0.5, 1.0, 0, 0.25]) + 0.2 * p
    np.testing.assert_allclose(out[0][[0, 1, 3]], want[[0, 1, 3]], rtol=1e-6)
    assert out[0, 2] == -np.inf and out[1, 3] == -np.inf
    np.testing.assert_allclose(out[1][:3], 0.2 * p[:3], rtol=1e-6)


def test_mmr():
    pool = np.array([10, 4, 7, 2, 9, 11])
    scores = np.array([0.9, 0.8, 0.8, 0.5, 0.4, 0.3])
    sim = np.eye(6)
    sim[0, 1] = sim[1, 0] = 1.0                        # item 4 duplicates item 10
    assert pl.mmr_select(pool, scores, sim, 1.0).tolist() == [10, 4, 7, 2, 9]
    assert pl.mmr_select(pool, scores, sim, 0.5).tolist() == [10, 7, 2, 9, 11]


def test_list_diversity():
    split, X, _, _ = synthetic()
    items = np.array([[0, 1, 2, 3, 4], [5, 9, 13, 17, 21]])
    sq = np.asarray(X.multiply(X).sum(1)).ravel()
    div, cats = pl.list_diversity(items, X, sq, split.category_code)
    Z = X.toarray()
    for r, row in enumerate(items):
        S = Z[row] @ Z[row].T
        np.testing.assert_allclose(div[r], 1 - (S.sum() - np.trace(S)) / 20, atol=1e-5)
    assert cats.tolist() == [4, 1]


def test_selection_rule():
    z = pl.z_value(0.05, 9)
    assert abs(z - 2.7729) < 1e-3
    rng = np.random.default_rng(0)
    base = rng.random(5000)
    aps = {"ref": base,
           "clear": base + 0.05 + rng.normal(0, 0.01, 5000),
           "better": base + 0.08 + rng.normal(0, 0.01, 5000),
           "noisy": base + 0.001 + rng.normal(0, 1.0, 5000),
           "worse": base - 0.05}
    win, iv = pl.pick_stage_winner(aps, "ref", ["clear", "better", "noisy", "worse"], z)
    assert win == "better" and iv["worse"]["high"] < 0
    assert pl.pick_stage_winner(aps, "ref", ["noisy", "worse"], z)[0] == "ref"


def test_evaluate_many():
    split, X, _, _ = synthetic(seed=5)
    rec = build(split, X)
    names = ["a", "b"]
    fn = pl.content_fn(rec, [("profile", 0.0), ("max", 0.0)])
    one = pl.evaluate_many(fn, names, split.eligible, split, 1000, 1, X)
    many = pl.evaluate_many(fn, names, split.eligible, split, 7, 3, X)
    for n in names:
        assert np.array_equal(one[n]["ap"], many[n]["ap"])
        for row, u in enumerate(split.eligible):
            relevant = set(split.R[u].indices.tolist())
            np.testing.assert_allclose(
                one[n]["ap"][row], reference_metrics(one[n]["items"][row], relevant)[2])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} checks passed")
