"""
Ranking contract and evaluation-table checks (issue 3, branch tugce/evaluation-ui).

Part A: the order shown in the GUI is the order of the scoring class.
  The GUI cards are compared with recommend_top_5() AND with a ranking rebuilt
  independently from score_users() + top_k(). A user without a usable profile
  must get no list at all (no invented fallback).

Part B: Tables VIII and IX of the report equal the shipped result files.
  The published (rounded) numbers are written down below, copied from the
  report PDF. They are compared with the CSV/JSON files in
  task2b_evaluation/outputs/ after rounding to five decimals. Nothing is
  recomputed and no result file is changed.

Run:  python -m pytest task3_gui/tests/test_ranking_contract.py -v
"""
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
ROOT = APP.parents[1]
TASK2_DIR = ROOT / "task2a_modeling"
ARTIFACT_DIR = TASK2_DIR / "outputs" / "artifacts"
EVAL_OUT = ROOT / "task2b_evaluation" / "outputs"
GLOBAL_OUT = EVAL_OUT / "global_holdout"

VALID_USER = "AE222KSFP7UXSULU6I34OU2A2DUQ"
NO_PROFILE_USER = "AE24YU6ZXW5QHLJCCLVYOGPRCITQ"   # known, but no training rating >= 4

CARD_RE = re.compile(
    r'<div class="rec-card" data-rank="(\d+)" data-asin="([^"]*)" data-score="([^"]*)">')


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def model():
    sys.modules.pop("recommender", None)
    if str(TASK2_DIR) not in sys.path:
        sys.path.insert(0, str(TASK2_DIR))
    from recommender import ContentRecommender
    return ContentRecommender(ARTIFACT_DIR)


def run_app(user_id):
    at = AppTest.from_file(str(APP), default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    at.text_input(key="user_id").input(user_id)
    at.button(key="recommend_btn").click()
    at.run()
    assert not at.exception, at.exception
    return at


def shown_cards(at):
    text = "\n".join(m.value for m in at.markdown)
    return [(int(r), html.unescape(a), float(s)) for r, a, s in CARD_RE.findall(text)]


# --------------------------------------------------------------------------- #
# Part A: displayed ranking == scoring class
# --------------------------------------------------------------------------- #
def test_displayed_order_equals_recommend_top_5(model):
    expected = model.recommend_top_5(VALID_USER)
    got = shown_cards(run_app(VALID_USER))
    assert [g[0] for g in got] == [1, 2, 3, 4, 5]
    assert [g[1] for g in got] == list(expected["parent_asin"])
    assert [g[2] for g in got] == [float(v) for v in expected["similarity"]]


def test_displayed_order_equals_independent_rescoring(model):
    """Rebuild the list from score_users() + top_k(), not from recommend_top_5()."""
    u = model.user_index[VALID_USER]
    scores = model.score_users([u])
    idx = model.top_k(scores)[0]
    want_asins = list(model.item_ids[idx])
    want_scores = [float(scores[0, i]) for i in idx]
    got = shown_cards(run_app(VALID_USER))
    assert [g[1] for g in got] == want_asins
    # recommend_top_5 stores float32, so compare with float32 resolution
    assert [g[2] for g in got] == pytest.approx(want_scores, abs=1e-6)
    # best first, no ties broken the wrong way, nothing already seen in training
    assert all(a >= b for a, b in zip(want_scores, want_scores[1:]))
    assert all(np.isfinite(s) for s in want_scores)
    assert model.seen[u, idx].nnz == 0


def test_unsupported_profile_gets_no_list(model):
    u = model.user_index[NO_PROFILE_USER]
    # model level: no liked item, no profile, ValueError, rows filled with -1/NaN
    assert model.W[u].nnz == 0 and not model.has_profile(NO_PROFILE_USER)
    with pytest.raises(ValueError):
        model.recommend_top_5(NO_PROFILE_USER)
    items, sims, supported = model.recommend_rows([u])
    assert not supported[0] and (items[0] == -1).all() and np.isnan(sims[0]).all()
    # GUI level: a warning, no card, no table, no download
    at = run_app(NO_PROFILE_USER)
    assert shown_cards(at) == []
    assert len(at.table) == 0 and not at.get("download_button")
    assert len(at.error) == 0 and len(at.warning) == 1
    assert "no product rated 4 or 5" in at.warning[0].value


def test_unknown_user_gets_error_not_list(model):
    with pytest.raises(KeyError):
        model.recommend_top_5("NOT_A_USER")
    at = run_app("NOT_A_USER")
    assert shown_cards(at) == [] and len(at.error) == 1


# --------------------------------------------------------------------------- #
# Part B: Tables VIII and IX == result files
# --------------------------------------------------------------------------- #
# Copied from the report (report/Office_Products_Report.pdf), rounded as printed.
TABLE_VIII = {      # per-user split, 202,548 users
    "Random":     (0.00002, 0.00005, 0.00003),
    "Popularity": (0.00242, 0.00707, 0.00423),
    "Content-based, first version (published earlier)": (0.00453, 0.01379, 0.00778),
    "Content-based (profile, half-life 180 d)":         (0.00506, 0.01514, 0.00888),
}
TABLE_IX = {        # global chronological 80/20 split, 65,898 users
    "Random":                   (0.00002, 0.00006, 0.00002),
    "Popularity":               (0.00224, 0.00554, 0.00420),
    "Content-based (180 days)": (0.00313, 0.00820, 0.00455),
}
# Text of Section V-D: paired mean difference and its 95 % interval
GLOBAL_CI = {"delta": 0.00035, "low": -0.00020, "high": 0.00090}
METRICS = ["Precision@5", "Recall@5", "MAP@5"]


def rounded_rows(csv_path):
    df = pd.read_csv(csv_path).set_index("model")
    return df, {m: tuple(round(float(df.loc[m, c]), 5) for c in METRICS) for m in df.index}


def test_table_viii_equals_per_user_csv():
    df, rows = rounded_rows(EVAL_OUT / "evaluation_results.csv")
    assert rows == TABLE_VIII
    assert (df["users_evaluated"] == 202_548).all()


def test_table_ix_equals_global_csv():
    df, rows = rounded_rows(GLOBAL_OUT / "results.csv")
    assert rows == TABLE_IX
    assert (df["users_evaluated"] == 65_898).all()


def test_global_interval_matches_summary_and_means():
    s = json.loads((GLOBAL_OUT / "summary.json").read_text(encoding="utf-8"))
    d = s["map_difference_vs_popularity"]
    assert round(d["delta"], 5) == GLOBAL_CI["delta"]
    assert round(d["low"], 5) == GLOBAL_CI["low"]
    assert round(d["high"], 5) == GLOBAL_CI["high"]
    # the interval contains zero: the global gain over Popularity is not established
    assert d["low"] < 0 < d["high"]
    assert d["low"] < d["delta"] < d["high"]
    # delta is the difference of the two published MAP@5 values
    df = pd.read_csv(GLOBAL_OUT / "results.csv").set_index("model")
    diff = df.loc["Content-based (180 days)", "MAP@5"] - df.loc["Popularity", "MAP@5"]
    assert math.isclose(d["delta"], diff, rel_tol=1e-9)
    # paired per-user counts: more users better than worse, but only slightly
    assert d["users_better"] > d["users_worse"]
    assert d["users_better"] + d["users_worse"] < s["eligible_users"]   # most users tie


def test_two_populations_and_catalogue_sizes():
    """The two tests do not use the same users or the same products."""
    per_user = json.loads((EVAL_OUT / "run_summary.json").read_text(encoding="utf-8"))
    glob = json.loads((GLOBAL_OUT / "summary.json").read_text(encoding="utf-8"))
    assert per_user["eligible_users"] == 202_548
    assert glob["eligible_users"] == 65_898
    assert glob["eligible_users"] < per_user["eligible_users"]
    # global catalogue: only products reviewed in the global training part
    assert glob["known_products"] == 65_862 == glob["tfidf_fitted_products"]
    assert per_user["tfidf_shape"][0] == 77_551          # per-user catalogue (GUI model)
    assert glob["known_products"] < per_user["tfidf_shape"][0]
    # global split: 80 / 20 of 1,800,878 interactions, one cutoff for all users
    n = glob["train_interactions"] + glob["test_interactions"]
    assert n == per_user["interactions"] == 1_800_878
    assert glob["train_interactions"] / n == pytest.approx(0.80, abs=1e-4)
    # test reviews on products the global model has never seen are not scored
    assert glob["relevant_test_interactions_on_unknown_products"] == 139_962
    assert glob["users_with_relevant_test_items"] == 88_168 > glob["eligible_users"]


def test_gui_model_catalogue_is_the_per_user_one(model):
    """The GUI serves the per-user model: 77,551 products, not the 65,862 of the global run."""
    assert len(model.item_ids) == 77_551
