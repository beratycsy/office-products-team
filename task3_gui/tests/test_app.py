"""
Automated tests for the design-trial GUI (Streamlit AppTest, no browser) and
its helper modules.

Run from the task3_gui folder (or set RECSYS_TASK2_DIR / RECSYS_TASK1_DATA_DIR):
    python -m pytest tests -v

The real Task 2 model and the Task 1 interaction file are used read-only.
The tests check the presentation AND that product IDs, order and raw scores
equal recommend_top_5(), that cards, table, CSV and comparison show the same
products, that results of a previous user ID are never shown for a new one,
and that the profile explanation equals the train_weights.npz artifact and
uses training interactions only.
"""
import csv
import html
import io
import os
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
sys.path.insert(0, str(APP.parent))
import gui_helpers as gh          # noqa: E402
import profile_explain as pe      # noqa: E402

TASK2_DIR = Path(os.environ.get("RECSYS_TASK2_DIR",
                                APP.parent.parent / "task2a_modeling")).resolve()
ARTIFACT_DIR = TASK2_DIR / "outputs" / "artifacts"
EVAL_OUT_DIR = TASK2_DIR.parent / "task2b_evaluation" / "outputs"   # evaluation results (Task 2b)
TASK1_DATA_DIR = Path(os.environ.get("RECSYS_TASK1_DATA_DIR",
                                     pe.default_data_dir(APP.parent))).resolve()

VALID_USER = "AE222KSFP7UXSULU6I34OU2A2DUQ"
NO_PROFILE_USER = "AE24YU6ZXW5QHLJCCLVYOGPRCITQ"   # no training rating >= 4

CARD_RE = re.compile(
    r'<div class="rec-card" data-rank="(\d+)" data-asin="([^"]*)" data-score="([^"]*)">'
    r'.*?<div class="rec-title">(.*?)</div>'
    r'<div class="rec-cat"><span class="sr-label">Category: </span>(.*?)</div>'
    r'.*?<span class="rec-score-value">([^<]*)</span>', re.S)
CMP_RE = re.compile(r'<dl class="cmp-box" data-asin="([^"]*)">'
                    r'<dt>Rank</dt><dd class="cmp-rank">(\d+)</dd>'
                    r'<dt>Product title</dt><dd>(.*?)</dd>'
                    r'<dt>Category</dt><dd>(.*?)</dd>'
                    r'<dt>ASIN</dt><dd>(.*?)</dd>'
                    r'<dt>Content similarity</dt><dd>(.*?)</dd></dl>', re.S)
PW_RE = re.compile(r'<div class="pw-row" data-asin="([^"]*)" data-share="([^"]*)">')


@pytest.fixture(scope="module")
def model():
    sys.modules.pop("recommender", None)
    if str(TASK2_DIR) not in sys.path:
        sys.path.insert(0, str(TASK2_DIR))
    from recommender import ContentRecommender
    return ContentRecommender(ARTIFACT_DIR)


@pytest.fixture(scope="module")
def index(model):
    path = TASK1_DATA_DIR / "interactions.csv"
    if not path.exists():
        pytest.skip(f"Task 1 interactions.csv not found in {TASK1_DATA_DIR}")
    return pe.InteractionIndex(path, model.item_ids)


def new_app():
    at = AppTest.from_file(str(APP), default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    return at


def submit(at, user_id):
    at.text_input(key="user_id").input(user_id)
    at.button(key="recommend_btn").click()
    at.run()
    assert not at.exception, at.exception
    return at


def run_with(user_id):
    return submit(new_app(), user_id)


def md(at):
    return "\n".join(m.value for m in at.markdown)


def cards(at):
    return [dict(rank=int(r), asin=html.unescape(a), score=float(s),
                 title=html.unescape(t), category=html.unescape(c), shown=v)
            for r, a, s, t, c, v in CARD_RE.findall(md(at))]


def downloads(at):
    return at.get("download_button")


# --------------------------------------------------------------------------- #
# Start screen
# --------------------------------------------------------------------------- #
def test_start_screen():
    at = new_app()
    text = md(at)
    assert "Office Products Recommender" in text
    for step in ("Liked training items", "Time-weighted profile", "Top 5 products"):
        assert step in text
    assert "No user selected yet" in text
    assert not cards(at) and len(at.table) == 0 and not downloads(at)
    assert at.button(key="recommend_btn").label == "Get recommendations"
    assert at.button(key="example_btn").label == "Try example"
    how = [e for e in at.expander if e.label == "How it works"][0]
    t = "\n".join(m.value for m in how.markdown)
    assert "180 days" in t and "most recent liked" in t and "not before today" in t


# --------------------------------------------------------------------------- #
# Cards, table and details equal the model output
# --------------------------------------------------------------------------- #
def test_cards_equal_recommender_output(model):
    expected = model.recommend_top_5(VALID_USER)
    at = run_with(VALID_USER)
    assert len(at.error) == 0 and len(at.warning) == 0
    c = cards(at)
    assert [x["rank"] for x in c] == [1, 2, 3, 4, 5]
    assert [x["asin"] for x in c] == list(expected["parent_asin"])
    assert len({x["asin"] for x in c}) == 5
    assert [x["score"] for x in c] == [float(v) for v in expected["similarity"]]
    assert [x["shown"] for x in c] == [f"{v:.3f}" for v in expected["similarity"]]
    assert [x["title"] for x in c] == list(expected["product_title"])
    assert [x["category"] for x in c] == list(expected["category"])
    assert "Top 5 recommendations" in md(at) and VALID_USER in md(at)


def test_table_view_matches_cards_without_new_model_call(model):
    expected = model.recommend_top_5(VALID_USER)
    at = run_with(VALID_USER)
    card_list = cards(at)
    calls = at.session_state["model_calls"]
    at.segmented_control(key="view").set_value("Table").run()
    assert not at.exception
    assert at.session_state["model_calls"] == calls          # no new model call
    assert not cards(at)
    t = at.table[0].value
    assert list(t.columns) == ["Rank", "Product title", "Category", "ASIN", "Content similarity"]
    assert list(t["ASIN"]) == [x["asin"] for x in card_list] == list(expected["parent_asin"])
    assert list(t["Rank"]) == ["1", "2", "3", "4", "5"]
    assert list(t["Content similarity"]) == [x["shown"] for x in card_list]
    assert list(t["Product title"]) == list(expected["product_title"])
    assert list(t["Category"]) == list(expected["category"])
    at.segmented_control(key="view").set_value("Cards").run()
    assert [x["asin"] for x in cards(at)] == list(expected["parent_asin"])
    assert at.session_state["model_calls"] == calls


def test_score_note_visible():
    at = run_with(VALID_USER)
    assert any("ranking score" in m.value and "not an accuracy" in m.value
               and "probability that the user will buy" in m.value
               for m in at.main.markdown)


def detail_table_from(expander):
    rendered = next(m.value for m in expander.markdown if 'class="detail-grid"' in m.value)
    headings = re.findall(r'<th [^>]+>(.*?)</th>', rendered, re.S)
    body = rendered.split('<tbody role="rowgroup">', 1)[1]
    rows = [re.findall(r'<span class="detail-value">(.*?)</span>', row, re.S)
            for row in re.findall(r'<tr role="row">(.*?)</tr>', body, re.S)]
    return pd.DataFrame([[html.unescape(cell) for cell in row] for row in rows],
                        columns=[html.unescape(heading) for heading in headings])


def test_details_table_full_fields(model):
    expected = model.recommend_top_5(VALID_USER)
    at = run_with(VALID_USER)
    d = detail_table_from(next(e for e in at.expander if e.label.startswith("Product details")))
    assert list(d.columns) == ["Rank", "ASIN", "Full product title", "Full category",
                               "Main category", "Content similarity"]
    assert list(d["ASIN"]) == list(expected["parent_asin"])
    assert list(d["Full product title"]) == list(expected["product_title"])
    assert list(d["Full category"]) == list(expected["category"])
    assert list(d["Main category"]) == list(expected["main_category"])
    assert list(d["Content similarity"]) == [f"{value:.3f}" for value in expected["similarity"]]


def test_cards_equal_task2_sample_file():
    sample = pd.read_csv(EVAL_OUT_DIR / "sample_recommendation.csv", dtype=str)
    c = cards(run_with(VALID_USER))
    assert [x["asin"] for x in c] == list(sample["parent_asin"])
    assert [round(x["score"], 6) for x in c] == [round(float(v), 6) for v in sample["similarity"]]


def test_recommendations_exclude_training_seen_products(model):
    seen = set(model.seen[model.user_index[VALID_USER]].indices.tolist())
    assert seen
    pos = {a: i for i, a in enumerate(model.item_ids)}
    assert not {pos[x["asin"]] for x in cards(run_with(VALID_USER))} & seen


def test_model_level_random_users(model):
    rng = np.random.default_rng(0)
    supported = np.flatnonzero(np.diff(model.W.indptr) > 0)
    pos = {a: i for i, a in enumerate(model.item_ids)}
    for u in rng.choice(supported, 300, replace=False):
        out = model.recommend_top_5(model.user_ids[u])
        rows = [pos[a] for a in out["parent_asin"]]
        assert len(set(rows)) == 5
        assert not set(rows) & set(model.seen[u].indices.tolist())
        assert list(out["similarity"]) == sorted(out["similarity"], reverse=True)


def test_gui_imports_task2_recommender():
    run_with(VALID_USER)
    assert Path(sys.modules["recommender"].__file__).resolve() == \
        (TASK2_DIR / "recommender.py").resolve()


def test_try_example_fills_input_and_shows_cards(model):
    at = new_app()
    at.button(key="example_btn").click()
    at.run()
    assert at.text_input(key="user_id").value == VALID_USER
    assert [x["asin"] for x in cards(at)] == list(model.recommend_top_5(VALID_USER)["parent_asin"])


# --------------------------------------------------------------------------- #
# CSV download
# --------------------------------------------------------------------------- #
def test_csv_content_equals_model_output(model):
    df = model.recommend_top_5(VALID_USER)
    data = gh.recommendations_csv(df)
    assert data.startswith(b"\xef\xbb\xbf")                        # UTF-8 BOM
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    assert list(rows[0]) == ["rank", "parent_asin", "product_title", "category", "similarity"]
    assert [r["rank"] for r in rows] == ["1", "2", "3", "4", "5"]
    assert [r["parent_asin"] for r in rows] == list(df["parent_asin"])
    assert [r["product_title"] for r in rows] == list(df["product_title"])
    assert [r["category"] for r in rows] == list(df["category"])
    # raw value: parsing the CSV gives back the model's float32 exactly
    assert [np.float32(r["similarity"]) for r in rows] == list(df["similarity"])


def test_csv_keeps_unicode():
    df = pd.DataFrame({"rank": [1], "parent_asin": ["B0X"], "similarity": [np.float32(0.5)],
                       "product_title": ["Çevik – Füller ✓ „Notizbuch“ 日本"],
                       "category": ["Bürobedarf, Ü"]})
    rows = list(csv.DictReader(io.StringIO(gh.recommendations_csv(df).decode("utf-8-sig"))))
    assert rows[0]["product_title"] == "Çevik – Füller ✓ „Notizbuch“ 日本"
    assert rows[0]["category"] == "Bürobedarf, Ü"


def test_download_button_only_for_current_user():
    at = run_with(VALID_USER)
    assert len(downloads(at)) == 1
    assert gh.csv_file_name(VALID_USER) == f"recommendations_{VALID_USER}.csv"


# --------------------------------------------------------------------------- #
# Changing the user ID never shows the previous user's results
# --------------------------------------------------------------------------- #
def test_user_change_hides_previous_results():
    at = run_with(VALID_USER)
    assert len(cards(at)) == 5
    at.text_input(key="user_id").input(NO_PROFILE_USER).run()     # typed, not submitted
    assert not cards(at) and len(at.table) == 0 and not downloads(at)
    assert "The user ID has changed" in md(at)
    assert VALID_USER not in md(at)
    at.button(key="recommend_btn").click().run()
    assert not cards(at) and not downloads(at)
    assert len(at.warning) == 1 and NO_PROFILE_USER in at.warning[0].value


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def test_comparison_uses_correct_fields(model):
    expected = model.recommend_top_5(VALID_USER).set_index("rank")
    at = run_with(VALID_USER)
    ms = at.multiselect(key=f"compare_{VALID_USER}")
    ms.select(3).run()
    assert not CMP_RE.findall(md(at))                            # one product: no comparison
    at.multiselect(key=f"compare_{VALID_USER}").select(1).run()
    boxes = CMP_RE.findall(md(at))
    assert [int(b[1]) for b in boxes] == [1, 3]                  # original rank order
    for asin, rank, title, cat, asin2, score in boxes:
        e = expected.loc[int(rank)]
        assert html.unescape(asin) == html.unescape(asin2) == e["parent_asin"]
        assert html.unescape(title) == e["product_title"]
        assert html.unescape(cat) == e["category"]
        assert score == f"{e['similarity']:.3f}"
    # the ranking itself is unchanged
    assert [x["asin"] for x in cards(at)] == list(expected["parent_asin"])


def test_comparison_allows_at_most_three():
    at = run_with(VALID_USER)
    assert at.multiselect(key=f"compare_{VALID_USER}").max_selections == 3


# --------------------------------------------------------------------------- #
# Profile explanation
# --------------------------------------------------------------------------- #
def artifact_shares(model, user):
    row = model.W[model.user_index[user]]
    w = dict(zip(model.item_ids[row.indices], row.data.astype(np.float64)))
    s = sum(w.values())
    return {a: v / s for a, v in w.items()}


def test_profile_weights_equal_artifact_random_users(model, index):
    rng = np.random.default_rng(3)
    supported = np.flatnonzero(np.diff(model.W.indptr) > 0)
    for u in rng.choice(supported, 500, replace=False):
        user = model.user_ids[u]
        e = pe.explain(index, model, user)
        assert e is not None and e.verified, user
        assert e.max_abs_diff == 0.0
        shares = artifact_shares(model, user)
        assert set(e.table["parent_asin"]) == set(shares)
        for a, s in zip(e.table["parent_asin"], e.table["share"]):
            assert abs(s - shares[a]) < 1e-6
        assert abs(e.table["share"].sum() - 1) < 1e-9


def test_profile_uses_training_interactions_only(model, index):
    rng = np.random.default_rng(4)
    supported = np.flatnonzero(np.diff(model.W.indptr) > 0)
    for u in rng.choice(supported, 300, replace=False):
        user = model.user_ids[u]
        sl = index.rows(user)
        n = sl.stop - sl.start
        n_train = pe.training_part(n)
        test_items = set(index.asin[sl][n_train:])
        e = pe.explain(index, model, user)
        prof = set(e.table["parent_asin"])
        assert not prof & test_items                               # no test interaction
        seen = set(model.item_ids[model.seen[u].indices])
        assert prof <= seen                                        # all from training
        assert (e.table["rating"] >= 4).all()
        # reference = most recent liked TRAINING review, not today
        assert e.table["age_days"].min() == 0


def test_profile_section_in_app(model, index):   # skipped without interactions.csv
    at = run_with(VALID_USER)
    at.toggle(key=f"profile_{VALID_USER}").set_value(True).run()
    assert not at.exception
    text = md(at)
    assert "Profile behind these recommendations" in text
    assert "liked products</strong> from" in text
    assert "add up to 100%" in text
    rows = PW_RE.findall(text)
    shares = artifact_shares(model, VALID_USER)
    assert rows and len(rows) == min(5, len(shares))
    got = [float(s) for _, s in rows]
    assert got == sorted(got, reverse=True)
    for a, s in rows:
        assert abs(float(s) - shares[html.unescape(a)]) < 1e-6
    full = detail_table_from(next(e for e in at.expander if e.label.startswith("All liked training products")))
    assert set(full["ASIN"]) == set(shares)
    assert full["Rating"].isin(["4", "5"]).all()
    assert list(full["Profile weight"]) == [f"{100 * shares[asin]:.1f}%" for asin in full["ASIN"]]
    # the ranking is unchanged by the explanation
    assert [x["asin"] for x in cards(at)] == list(model.recommend_top_5(VALID_USER)["parent_asin"])


def test_app_works_without_task1_files(tmp_path, monkeypatch, model):
    monkeypatch.setenv("RECSYS_TASK1_DATA_DIR", str(tmp_path / "no_task1"))
    at = run_with(VALID_USER)
    assert [x["asin"] for x in cards(at)] == list(model.recommend_top_5(VALID_USER)["parent_asin"])
    at.toggle(key=f"profile_{VALID_USER}").set_value(True).run()
    assert not at.exception
    assert any("profile explanation is not available" in i.value for i in at.info)
    assert len(cards(at)) == 5 and len(downloads(at)) == 1


# --------------------------------------------------------------------------- #
# Invalid and special inputs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", ["", "   "])
def test_empty_input(value):
    at = run_with(value)
    assert not cards(at) and len(at.error) == 0 and not downloads(at)
    assert len(at.info) == 1 and "enter a user ID" in at.info[0].value


def test_unknown_user():
    at = run_with("THIS_USER_DOES_NOT_EXIST")
    assert not cards(at) and not downloads(at)
    assert len(at.error) == 1 and "Unknown user ID" in at.error[0].value


def test_no_profile_user_data(model):
    assert model.W[model.user_index[NO_PROFILE_USER]].nnz == 0


def test_user_without_profile():
    at = run_with(NO_PROFILE_USER)
    assert not cards(at) and len(at.error) == 0
    assert len(at.warning) == 1 and "no product rated 4 or 5" in at.warning[0].value


# --------------------------------------------------------------------------- #
# Error cases that the delivered data do not contain (stub model)
# --------------------------------------------------------------------------- #
STUB = '''
import scipy.sparse as sp

class ContentRecommender:
    def __init__(self, artifact_dir):
        if {bad_load}:
            raise ValueError("Inconsistent artifact set: matrix shapes do not "
                             "match the index maps.")
        self.user_ids = ["NOLIKE", "ZEROVEC", "FEWCAND"]
        self.item_ids = []
        self.user_index = {{u: i for i, u in enumerate(self.user_ids)}}
        self.W = sp.csr_matrix([[0.0], [5.0], [5.0]])

    def has_profile(self, user_id):
        return user_id == "FEWCAND"

    def recommend_top_5(self, user_id):
        if user_id not in self.user_index:
            raise KeyError(user_id)
        if user_id == "FEWCAND":
            raise ValueError("Fewer than 5 unseen candidates.")
        raise ValueError("User has no usable rating >= 4 in training data.")
'''


def make_stub(tmp_path, bad_load=False):
    art = tmp_path / "outputs" / "artifacts"
    art.mkdir(parents=True)
    for f in ("tfidf_matrix.npz", "train_weights.npz", "train_seen.npz",
              "index_maps.json", "product_display.csv"):
        (art / f).write_text("")
    (tmp_path / "recommender.py").write_text(
        textwrap.dedent(STUB.format(bad_load=bad_load)), encoding="utf-8")
    return tmp_path


@pytest.fixture
def stub_env(tmp_path, monkeypatch):
    def _make(bad_load=False):
        d = make_stub(tmp_path, bad_load)
        monkeypatch.setenv("RECSYS_TASK2_DIR", str(d))
        sys.modules.pop("recommender", None)
        return d
    yield _make
    sys.modules.pop("recommender", None)
    sys.path[:] = [p for p in sys.path if p != str(tmp_path)]


def test_value_error_no_liked_item(stub_env):
    stub_env()
    at = run_with("NOLIKE")
    assert len(at.warning) == 1 and "no product rated 4 or 5" in at.warning[0].value
    assert len(at.error) == 0 and not cards(at)


def test_value_error_zero_profile(stub_env):
    stub_env()
    at = run_with("ZEROVEC")
    assert len(at.warning) == 1 and "no usable text terms" in at.warning[0].value
    assert len(at.error) == 0 and not cards(at)


def test_value_error_other_reason(stub_env):
    stub_env()
    at = run_with("FEWCAND")
    assert len(at.warning) == 0 and not cards(at)
    assert len(at.error) == 1 and "Fewer than 5 unseen candidates" in at.error[0].value


def test_inconsistent_artifacts_message(stub_env):
    stub_env(bad_load=True)
    at = new_app()
    assert len(at.error) == 1 and "could not be loaded" in at.error[0].value


def test_missing_files_message(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_TASK2_DIR", str(tmp_path / "missing"))
    at = new_app()
    assert len(at.error) == 1 and "Model files not found" in at.error[0].value
