"""
app.py -- Streamlit interface for the content-based recommender.

The GUI does NOT re-implement or re-train anything. It imports the
`ContentRecommender` class from Task 2 (task2a_modeling/recommender.py), serves
the artifacts that Task 2 exported (task2a_modeling/outputs/artifacts/) and only
changes how the result of `recommend_top_5()` is presented. The model is
called only when the user asks for recommendations; switching views,
comparing products or opening the profile explanation reuse that result.

Run (from any working directory):
    streamlit run <path>/task3_gui/app.py
The light theme in .streamlit/config.toml is applied only when Streamlit is
started from the task3_gui folder (see README).

Paths (resolved relative to THIS file, not to the working directory):
    <package root>/task2a_modeling/...          Task 2 model (RECSYS_TASK2_DIR)
    <package root>/task1_preprocessing/data/...    Task 1 CSV files, only for the
                                            optional profile explanation
                                            (RECSYS_TASK1_DATA_DIR)
"""
import html
import os
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import gui_helpers as gh          # noqa: E402  (Task 3 presentation helpers)
import profile_explain as pe      # noqa: E402  (Task 3 read-only explanation)

TASK2_DIR = Path(os.environ.get("RECSYS_TASK2_DIR",
                                APP_DIR.parent / "task2a_modeling")).resolve()
ARTIFACT_DIR = TASK2_DIR / "outputs" / "artifacts"
TASK1_DATA_DIR = Path(os.environ.get("RECSYS_TASK1_DATA_DIR",
                                     pe.default_data_dir(APP_DIR))).resolve()

# A user who has liked (rating >= 4) training items; checked in the artifacts.
EXAMPLE_USER = "AE222KSFP7UXSULU6I34OU2A2DUQ"

SCORE_NOTE = ("<b>Content similarity</b> measures how closely product text matches "
              "the user's profile on a scale of 0 to 1. It is a ranking score, "
              "not an accuracy measure or a probability that the user will buy the product.")

st.set_page_config(page_title="Office Products Recommender",
                   page_icon=":material/inventory_2:", layout="centered")

# The stylesheet is local to keep the interface usable offline.
st.markdown(f"<style>{(APP_DIR / 'ui.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Loading (once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the model files (first start only) ...")
def load_recommender(task2_dir: str, artifact_dir: str):
    """Import the Task 2 recommender and load its exported artifacts."""
    if task2_dir not in sys.path:
        sys.path.insert(0, task2_dir)
    from recommender import ContentRecommender   # Task 2 class, unchanged
    return ContentRecommender(artifact_dir)


@st.cache_resource(show_spinner="Loading the Task 1 interactions for the "
                                "profile explanation (first use only) ...")
def load_interactions(csv_path: str, _rec):
    """Index of all interactions, built once and only when first needed."""
    return pe.InteractionIndex(csv_path, _rec.item_ids)


def check_files():
    required = [TASK2_DIR / "recommender.py"] + [
        ARTIFACT_DIR / f for f in ("tfidf_matrix.npz", "train_weights.npz",
                                   "train_seen.npz", "index_maps.json",
                                   "product_display.csv")]
    return [str(p) for p in required if not p.exists()]


def use_example_user():
    st.session_state["user_id"] = EXAMPLE_USER
    st.session_state["run_example"] = True


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="app-kicker">Amazon Reviews 2023</div>'
    '<h1 class="app-title">Office Products Recommender</h1>'
    '<p class="app-lead">Find five new products based on a user’s highly rated reviews.</p>',
    unsafe_allow_html=True)

missing = check_files()
if missing:
    st.error("**Model files not found.** Expected the Task 2 folder at "
             f"`{TASK2_DIR}` (set RECSYS_TASK2_DIR to change it). Missing:\n\n"
             + "\n".join(f"- `{m}`" for m in missing), icon=":material/error:")
    st.stop()

try:
    rec = load_recommender(str(TASK2_DIR), str(ARTIFACT_DIR))
except ValueError as exc:
    # recommender.py raises ValueError when the matrix shapes do not match the
    # index maps, i.e. files from different runs were mixed.
    st.error("**The model files could not be loaded.** "
             f"{exc} Use one complete artifact set from Task 2.",
             icon=":material/error:")
    st.stop()


def value_error_outcome(user_id: str, exc: ValueError):
    """Classify a ValueError from recommend_top_5() using the artifacts.

    - no training product rated 4 or 5 (empty row in train_weights);
    - liked products, but a zero profile vector (no usable text terms);
    - any other reason (e.g. fewer than five unseen candidates).
    """
    u = rec.user_index[user_id]
    if rec.W[u].nnz == 0:
        return "no_like", None
    if not rec.has_profile(user_id):
        return "zero_profile", None
    return "other", str(exc)


def get_recommendations(uid: str) -> dict:
    """The only place where the model is called."""
    if not uid:
        return {"user": uid, "kind": "empty"}
    st.session_state["model_calls"] = st.session_state.get("model_calls", 0) + 1
    try:
        with st.spinner("Finding the five most similar products ..."):
            df = rec.recommend_top_5(uid)
    except KeyError:
        return {"user": uid, "kind": "unknown"}
    except ValueError as exc:
        kind, msg = value_error_outcome(uid, exc)
        return {"user": uid, "kind": kind, "msg": msg}
    return {"user": uid, "kind": "ok", "df": df}


# --------------------------------------------------------------------------- #
# Input row (Streamlit stacks the columns vertically on narrow screens)
# --------------------------------------------------------------------------- #
with st.container(border=True, key="search_panel"):
    col_input, col_rec, col_ex = st.columns([3.2, 1.65, 1.15],
                                            vertical_alignment="bottom")
    with col_input:
        user_id = st.text_input("User ID", key="user_id",
                                placeholder="Amazon reviewer ID",
                                help="Amazon reviewer ID (case-sensitive).")
    with col_rec:
        clicked = st.button("Get recommendations", type="primary",
                            key="recommend_btn", width="stretch",
                            icon=":material/search:",
                            help="Compute the top 5 products for this user ID.")
    with col_ex:
        st.button("Try example", on_click=use_example_user, key="example_btn",
                  width="stretch",
                  help="Fill in a sample user ID and show the recommendations.")

current = user_id.strip()
if clicked or st.session_state.pop("run_example", False):
    st.session_state["outcome"] = get_recommendations(current)
outcome = st.session_state.get("outcome")


# --------------------------------------------------------------------------- #
# Result sections
# --------------------------------------------------------------------------- #
def show_messages(o):
    uid = o["user"]
    if o["kind"] == "empty":
        st.info("**Please enter a user ID first**, or click *Try example*.",
                icon=":material/info:")
    elif o["kind"] == "unknown":
        st.error(f"**Unknown user ID:** `{uid}` does not appear in the "
                 "training data. Check the spelling (IDs are case-sensitive).",
                 icon=":material/error:")
    elif o["kind"] == "no_like":
        st.warning(f"**No recommendations for `{uid}`.** This user is known, "
                   "but has no product rated 4 or 5 in the training data, so "
                   "no content profile can be built (cold start).",
                   icon=":material/person_off:")
    elif o["kind"] == "zero_profile":
        st.warning(f"**No recommendations for `{uid}`.** This user is known "
                   "and has liked products in the training data, but these "
                   "products have no usable text terms, so no content profile "
                   "can be built.", icon=":material/person_off:")
    elif o["kind"] == "other":
        st.error(f"**No recommendation could be made for `{uid}`:** {o['msg']}",
                 icon=":material/error:")


def show_comparison(df, uid):
    st.markdown('<h3 class="section-title">Compare products</h3>',
                unsafe_allow_html=True)
    labels = {int(r["rank"]): f'{int(r["rank"])} · {str(r["product_title"])[:60]}'
              for _, r in df.iterrows()}
    chosen = st.multiselect(
        "Choose up to three products",
        options=list(labels), format_func=labels.get, max_selections=3,
        key=f"compare_{uid}", placeholder="Select products by rank")
    if len(chosen) < 2:
        st.caption("Select at least two products to compare them side by side.")
        return
    rows = gh.comparison_rows(df, chosen)
    cards = "".join(
        f'<dl class="cmp-box" data-asin="{html.escape(r["ASIN"])}">'
        f'<dt>Rank</dt><dd class="cmp-rank">{r["Rank"]}</dd>'
        f'<dt>Product title</dt><dd>{html.escape(r["Product title"])}</dd>'
        f'<dt>Category</dt><dd>{html.escape(r["Category"]) or "Not available"}</dd>'
        f'<dt>ASIN</dt><dd>{html.escape(r["ASIN"])}</dd>'
        f'<dt>Content similarity</dt><dd>{r["Content similarity"]}</dd></dl>'
        for r in rows
    )
    st.markdown(f'<div class="cmp-grid" style="--comparison-columns:{len(rows)}">{cards}</div>',
                unsafe_allow_html=True)


def show_profile(uid):
    st.markdown('<h3 class="section-title">Profile behind these recommendations</h3>',
                unsafe_allow_html=True)
    if not st.toggle("Show profile weights",
                     key=f"profile_{uid}"):
        st.caption("See how highly rated products contribute to this user’s profile.")
        return
    csv_path = TASK1_DATA_DIR / "interactions.csv"
    if not csv_path.exists():
        st.info("**The profile explanation is not available.** Load the Task 1 "
                "interaction file to show the user's review history.", icon=":material/info:")
        return
    index = load_interactions(str(csv_path), rec)
    exp = pe.explain(index, rec, uid)
    if exp is None:
        # No liked training interaction for this user in interactions.csv,
        # i.e. the file does not belong to this model.
        st.warning("**The profile explanation is not shown** because the "
                   "interaction file has no liked training products for this "
                   "user. Use the Task 1 file that belongs to this model.",
                   icon=":material/warning:")
        return
    if not exp.verified:
        st.warning("**The profile explanation is not shown** because it could "
                   "not be verified against the model file train_weights.npz. "
                   + exp.message, icon=":material/warning:")
        return
    t = exp.table
    st.markdown(
        f'<p class="profile-summary"><strong>{len(t)} liked products</strong> from '
        f'{exp.n_training} training reviews. The profile uses ratings of 4 or 5 stars.</p>',
        unsafe_allow_html=True)
    top = t.head(5)
    rows = []
    for _, r in top.iterrows():
        rows.append(
            f'<div class="pw-row" data-asin="{html.escape(r["parent_asin"])}" '
            f'data-share="{float(r["share"])!r}">'
            f'<div><div class="pw-title">{html.escape(r["product_title"])}</div>'
            f'<div class="pw-meta">{int(r["rating"])} stars · reviewed {r["review_date_utc"]}</div></div>'
            f'<div class="pw-bar" role="img" aria-label="Profile weight {100 * r["share"]:.1f}%">'
            f'<span style="width:{100 * float(r["share"]):.1f}%"></span></div>'
            f'<div class="pw-val">{100 * float(r["share"]):.1f}%</div></div>')
    rest = t.iloc[5:]
    if len(rest):
        rows.append(f'<p class="pw-rest pw-meta">Other {len(rest)} liked products together: '
                    f'{100 * float(rest["share"].sum()):.1f}%.</p>')
    st.markdown(
        '<div class="profile-weight-body">'
        '<div class="profile-weights">'
        '<div class="profile-weight-heading">Profile weight</div>'
        + "".join(rows) + '</div>'
        '<p class="profile-note"><strong>What the weights mean.</strong> More recent, '
        'highly rated reviews carry more weight. The percentages show how much each '
        'product contributes to the profile and add up to 100% across the liked products.</p></div>',
        unsafe_allow_html=True)
    with st.expander(f"All liked training products ({len(t)})"):
        history = t.assign(**{"Profile weight": (100 * t["share"]).map(lambda v: f"{v:.1f}%")})
        history = history.rename(columns={"product_title": "Product title", "rating": "Rating",
                                          "review_date_utc": "Review date (UTC)", "parent_asin": "ASIN"})
        with st.container(key="history_table"):
            st.markdown(gh.detail_grid_html(history[["Product title", "Rating", "Review date (UTC)",
                                                     "Profile weight", "ASIN"]], "Liked training products"),
                        unsafe_allow_html=True)


def show_results(o):
    df, uid = o["df"], o["user"]
    with st.container(key="results_toolbar"):
        col_title, col_view, col_dl = st.columns([3.1, 1.25, 1.3], vertical_alignment="center")
        with col_title:
            st.markdown(
                '<div class="result-head"><h2>Top 5 recommendations</h2>'
                f'<span class="uid">User ID <code>{html.escape(uid)}</code></span></div>',
                unsafe_allow_html=True)
        with col_view:
            view = st.segmented_control("Result view", ["Cards", "Table"], default="Cards", required=True,
                                        key="view", label_visibility="collapsed", width="stretch")
        with col_dl:
            st.download_button(
                "Download CSV", data=gh.recommendations_csv(df),
                file_name=gh.csv_file_name(uid), mime="text/csv",
                icon=":material/download:", key="download_btn", width="stretch",
                help="Save the five products in ranking order with their raw similarity scores.")
    if view != "Table":
        cards = "".join(gh.card_html(row) for _, row in df.iterrows())
        st.markdown(
            '<section class="rec-list" aria-label="Ranked products">'
            '<div class="rec-list-head" aria-hidden="true"><span>Rank</span>'
            '<span>Product</span><span>Content similarity</span></div>'
            f'{cards}</section>', unsafe_allow_html=True)
    else:
        with st.container(key="rank_table"):
            st.markdown('<p class="table-hint">Categories and ASINs are in Product details below.</p>',
                        unsafe_allow_html=True)
            st.table(gh.results_table(df), hide_index=True)
    with st.expander("Product details (full titles, categories and ASINs)"):
        with st.container(key="details_table"):
            st.markdown(gh.detail_grid_html(gh.details_table(df), "Recommendation details"),
                        unsafe_allow_html=True)
    st.markdown(f'<div class="score-note">{SCORE_NOTE}</div>', unsafe_allow_html=True)
    with st.container(border=True, key="comparison_panel"):
        show_comparison(df, uid)
    with st.container(border=True, key="profile_panel"):
        show_profile(uid)


def show_method():
    with st.expander("How it works"):
        st.markdown(
            "**Liked training items.** The model uses products rated 4 or 5 in "
            "the oldest 80% of each user's reviews, rounded down. Each product "
            "has a TF-IDF vector built from its title, description, features "
            "and category text.\n\n"
            "**Time-weighted profile.** The model weights those vectors by rating "
            "and recency. A review counts half as much if it is 180 days before "
            "the most recent liked training review (not before today's date).\n\n"
            "**Top 5 products.** The model sorts candidates by cosine similarity "
            "to the profile after excluding products reviewed in training. Ties "
            "follow catalogue order."
        )


if outcome is None:
    st.markdown(
        '<div class="empty-state"><b>No user selected yet.</b> Try an example '
        'to see the recommendations.</div>', unsafe_allow_html=True)
elif outcome["user"] != current:
    # The input was edited after the last request: never show (or offer to
    # download) results that belong to a different user ID.
    st.markdown(
        '<div class="stale-state"><b>The user ID has changed.</b> Click '
        '<b>Get recommendations</b> to see results for the new ID.</div>',
        unsafe_allow_html=True)
elif outcome["kind"] == "ok":
    show_results(outcome)
else:
    show_messages(outcome)

show_method()
