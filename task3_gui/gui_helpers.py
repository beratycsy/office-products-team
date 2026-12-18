"""
gui_helpers.py -- pure presentation helpers for app.py (no Streamlit calls).

All functions take the DataFrame returned by ContentRecommender.recommend_top_5()
and only reformat it. They never re-rank, filter or recompute scores.
"""
import html
import re

import pandas as pd

CSV_COLUMNS = ["rank", "parent_asin", "product_title", "category", "similarity"]


def fmt_score(v) -> str:
    """Score shown in cards, table and comparison (same rounding everywhere)."""
    return f"{float(v):.3f}"


def card_html(row) -> str:
    """One product card. Text comes unchanged from recommend_top_5().

    Title (2 lines) and category (2 lines) may be clamped visually; the full
    text is in the Table view and in "Product details". data-* attributes
    carry the ASIN, rank and raw score so tests can compare them with the model.
    """
    sim = float(row["similarity"])
    rank = int(row["rank"])
    title = html.escape(str(row["product_title"]))
    category = html.escape(str(row["category"])) or "Not available"
    width = max(0.0, min(1.0, sim)) * 100
    return (
        f'<div class="rec-card" data-rank="{rank}" '
        f'data-asin="{html.escape(str(row["parent_asin"]))}" data-score="{sim!r}">'
        f'<div class="rec-rank" aria-label="Rank {rank}">{rank}</div>'
        f'<div class="rec-body"><div class="rec-text">'
        f'<div class="rec-title">{title}</div>'
        f'<div class="rec-cat"><span class="sr-label">Category: </span>{category}</div></div>'
        f'<div class="rec-side"><div class="rec-score-label">Similarity</div>'
        f'<div class="rec-score"><span class="rec-score-value">{fmt_score(sim)}</span>'
        f'<div class="rec-bar" role="img" aria-label="Content similarity {fmt_score(sim)} of 1">'
        f'<span style="width:{width:.1f}%"></span></div></div></div>'
        f'</div></div>')


def results_table(df: pd.DataFrame) -> pd.DataFrame:
    """Table view: same five products, same order, same displayed scores."""
    return pd.DataFrame({
        "Rank": df["rank"].astype(int).astype(str),
        "Product title": df["product_title"].astype(str),
        "Category": df["category"].astype(str),
        "ASIN": df["parent_asin"].astype(str),
        "Content similarity": df["similarity"].map(fmt_score),
    }).reset_index(drop=True)


def details_table(df: pd.DataFrame) -> pd.DataFrame:
    """'Product details': full title, full category, ASIN, main category, score."""
    out = pd.DataFrame({
        "Rank": df["rank"].astype(int).astype(str),
        "ASIN": df["parent_asin"].astype(str),
        "Full product title": df["product_title"].astype(str),
        "Full category": df["category"].astype(str),
        "Main category": df["main_category"].astype(str),
        "Content similarity": df["similarity"].map(fmt_score),
    })
    if "store" in df.columns and df["store"].fillna("").astype(str).str.strip().ne("").any():
        out.insert(5, "Store", df["store"].astype(str))
    return out.reset_index(drop=True)


def detail_grid_html(frame: pd.DataFrame, label: str) -> str:
    """Render one labelled table whose rows can reflow on small screens."""
    headings = [str(column) for column in frame.columns]
    labels = [html.escape(heading) for heading in headings]
    columns = [re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-") for heading in headings]
    header = "".join(f'<th scope="col" role="columnheader" class="col-{key}">{text}</th>'
                     for key, text in zip(columns, labels))
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = "".join(
            f'<td role="cell" class="col-{key}"><span class="detail-label">{text}</span>'
            f'<span class="detail-value">{html.escape(str(value)) or "—"}</span></td>'
            for key, text, value in zip(columns, labels, row)
        )
        rows.append(f'<tr role="row">{cells}</tr>')
    return (f'<table class="detail-grid" role="table" aria-label="{html.escape(label)}">'
            f'<thead role="rowgroup"><tr role="row">{header}</tr></thead>'
            f'<tbody role="rowgroup">{"".join(rows)}</tbody></table>')


def recommendations_csv(df: pd.DataFrame) -> bytes:
    """CSV of the shown recommendations in the original order, built in memory.

    Columns: rank, parent_asin, product_title, category, similarity (raw value
    as returned by the model). UTF-8 with BOM so that spreadsheet programs keep
    non-ASCII characters.
    """
    return df[CSV_COLUMNS].to_csv(index=False).encode("utf-8-sig")


def csv_file_name(user_id: str) -> str:
    safe = "".join(c for c in user_id if c.isalnum())[:40] or "user"
    return f"recommendations_{safe}.csv"


def comparison_rows(df: pd.DataFrame, ranks) -> list:
    """Fields for the selected products, in the original rank order."""
    sel = df[df["rank"].astype(int).isin([int(r) for r in ranks])].sort_values("rank")
    return [{"Rank": int(r["rank"]), "Product title": str(r["product_title"]),
             "Category": str(r["category"]), "ASIN": str(r["parent_asin"]),
             "Content similarity": fmt_score(r["similarity"])}
            for _, r in sel.iterrows()]
