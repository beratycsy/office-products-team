"""
Synthetic checks of the profile and ranking rules (TF-IDF vocabulary, 180-day
profile weights, cosine order, exclusion of seen items, catalogue order for ties).

They use the existing code only (pipeline.Split, pipeline.fit_tfidf and
recommender.ContentRecommender); no model setting or published result is changed.

Run from the repository root:
    python -m pytest task2a_modeling/test_profile_ranking.py -v
or directly:
    python task2a_modeling/test_profile_ranking.py
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

import pipeline as pl
from recommender import ContentRecommender

DAY = 86_400_000                      # one day in milliseconds (Unix ms timestamps)
T0 = 1_600_000_000_000                # time of the user's newest liked review

# Catalogue (row order = catalogue position)
#   0 recent   liked, 4 stars, newest          -> e1
#   1 old      liked, 5 stars, 180 days older  -> e2
#   2 neutral  3 stars, seen in training       -> (e1+e2)/sqrt(2), must be excluded
#   3 mix      candidate                       -> (e1+e2)/sqrt(2)
#   4 like1    candidate                       -> e1
#   5 like2    candidate                       -> e2
#   6..8 tieA, tieB, tieC candidates with the same vector e3 (score 0)
ITEMS = ["recent", "old", "neutral", "mix", "like1", "like2", "tieA", "tieB", "tieC"]


def unit(*parts):
    v = np.zeros(3)
    for p in parts:
        v[p] = 1.0
    return v / np.linalg.norm(v)


VECTORS = [unit(0), unit(1), unit(0, 1), unit(0, 1), unit(0), unit(1),
           unit(2), unit(2), unit(2)]


def products():
    return pd.DataFrame({"parent_asin": ITEMS, "product_title": ITEMS,
                         "categories": "c", "category": "c",
                         "main_category": "m", "store": ""})


def build(half_life_days=180):
    """One user with a recent 4-star, a 180-day-old 5-star and a 3-star item."""
    train = pd.DataFrame({
        "user_id": ["u", "u", "u", "v"],
        "parent_asin": ["recent", "old", "neutral", "tieC"],
        "rating": [4.0, 5.0, 3.0, 5.0],
        "timestamp": [T0, T0 - 180 * DAY, T0 - 10 * DAY, T0],
    })
    inter = train
    split = pl.Split(train, train.iloc[:0], inter, products())
    X = sp.csr_matrix(np.array(VECTORS, dtype=np.float32))
    rec = ContentRecommender.from_matrices(
        X, split.weights(half_life_days), split.seen, split.user_ids,
        split.item_ids, products().set_index("parent_asin"))
    return split, rec


def weights_of(split, W, user="u"):
    row = W[split.user_ids.index(user)].toarray().ravel()
    return {ITEMS[i]: float(row[i]) for i in np.flatnonzero(row)}


# --------------------------------------------------------------------------- #
def test_profile_weights_rating_times_180_day_decay():
    split, _ = build()
    w = weights_of(split, split.weights(180))
    # recent 4-star: 4 * 2^0 = 4 ; 180-day-old 5-star: 5 * 2^-1 = 2.5
    np.testing.assert_allclose([w["recent"], w["old"]], [4.0, 2.5], rtol=1e-6)
    # the 3-star item is neutral: it is not part of the profile
    assert set(w) == {"recent", "old"}


def test_cosine_order_seen_items_excluded_and_ties_by_catalogue_order():
    _, rec = build()
    out = rec.recommend_top_5("u")
    # profile ~ 4*e1 + 2.5*e2 ; cos(mix) = 6.5/sqrt(2)/sqrt(22.25), cos(e1) = 4/sqrt(22.25),
    # cos(e2) = 2.5/sqrt(22.25), cos(e3) = 0 for the three tied items
    assert list(out.parent_asin) == ["mix", "like1", "like2", "tieA", "tieB"]
    norm = np.sqrt(4.0 ** 2 + 2.5 ** 2)
    expected = [6.5 / np.sqrt(2) / norm, 4.0 / norm, 2.5 / norm, 0.0, 0.0]
    np.testing.assert_allclose(out.similarity.to_numpy(), expected, atol=1e-6)
    assert out.similarity.is_monotonic_decreasing
    # items reviewed in training are never recommended, also the neutral 3-star
    # item that has the same vector as "mix"
    assert not {"recent", "old", "neutral"} & set(out.parent_asin)
    assert list(out["rank"]) == [1, 2, 3, 4, 5]


def test_decay_changes_the_order_of_old_and_recent_interests():
    # without decay the weights are 4 and 5, so the older interest (e2) wins
    _, rec = build(half_life_days=None)
    order = list(rec.recommend_top_5("u").parent_asin)
    assert order.index("like2") < order.index("like1")
    # with the 180-day half-life the recent interest (e1) wins
    _, rec = build(180)
    order = list(rec.recommend_top_5("u").parent_asin)
    assert order.index("like1") < order.index("like2")


def test_ties_use_catalogue_order_not_input_order():
    s = np.array([[0.2, 0.7, 0.2, -np.inf, 0.2, 0.7, 0.2]])
    assert ContentRecommender.top_k(s).tolist() == [[1, 5, 0, 2, 4]]


def test_zero_profile_and_unknown_user():
    split, rec = build()
    # user "v" liked only a product whose vector is not zero -> supported
    assert rec.has_profile("v")
    # a profile is zero when all liked products have empty text vectors
    X0 = rec.X.toarray()
    X0[ITEMS.index("tieC")] = 0
    zero = ContentRecommender.from_matrices(
        sp.csr_matrix(X0), rec.W, rec.seen, rec.user_ids, rec.item_ids, rec.products)
    assert not zero.has_profile("v")
    try:
        zero.recommend_top_5("v")
    except ValueError:
        pass
    else:
        raise AssertionError("a zero profile must not produce a list")
    try:
        rec.recommend_top_5("nobody")
    except KeyError:
        return
    raise AssertionError("unknown user must raise KeyError")


def test_vocabulary_is_learned_from_training_products_only():
    texts = {f"p{i}": t for i, t in enumerate(
        ["alpha beta", "alpha gamma", "beta gamma alpha", "gamma beta",
         "zebra alpha", "zebra beta", "zebra gamma"])}
    prod = pd.DataFrame({"parent_asin": list(texts), "cleaned_text": list(texts.values())})
    # p4..p6 (the only ones with "zebra") are not in the training interactions
    train = pd.DataFrame({"user_id": ["u", "u", "w", "w"],
                          "parent_asin": ["p0", "p1", "p2", "p3"],
                          "rating": 5.0, "timestamp": T0})
    vec, X, n_fit = pl.fit_tfidf(train, prod)
    assert n_fit == 4
    assert "zebra" not in vec.vocabulary_ and "alpha" in vec.vocabulary_
    # every product is transformed with the training vocabulary; rows are unit length
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    np.testing.assert_allclose(norms, 1.0, rtol=1e-6)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} checks passed")
