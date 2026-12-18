# Evaluation tables and the GUI: why two tests, one displayed ranking

Notes for the defence (branch `tugce/evaluation-ui`, issue 3). Nothing here changes a model setting or a published result. The checks that back the numbers are in `task3_gui/tests/test_ranking_contract.py`.

## Metrics (top 5, relevant = rated 4 or 5 in the held-out part)

For a user with relevant set R and a list of five products:

- **Precision@5** = hits / 5.
- **Recall@5** = hits / |R|.
- **AP@5** = sum of the precision values at the ranks where a hit occurs, divided by min(|R|, 5). **MAP@5** is the mean over users (`protocol.json`, `metrics`).

All three are user means. A user without a hit contributes 0, which is why the values are small (about 0.005 in Table VIII).

## Two tests, two populations

| | Table VIII: per-user split | Table IX: global 80/20 split |
|---|---|---|
| Split rule | each user's oldest 80 % of interactions train, newest 20 % test | one cutoff for everyone: oldest 1,440,702 of 1,800,878 interactions train (cutoff 2021-08-10 UTC) |
| Eligible users | 202,548 (a liked item in train, a relevant item in test) | 65,898 (additionally: the relevant test item is in the training catalogue) |
| Catalogue | 77,551 products | 65,862 products (only those with a review in the global training part) |
| Content-based MAP@5 | 0.00888 | 0.00455 |
| Popularity MAP@5 | 0.00423 | 0.00420 |
| Content / Popularity | about 2.1 | about 1.08 |

Why the numbers differ:

1. **Different users.** The global test keeps only users with a liked training item and a relevant test item inside the known catalogue. 88,168 users have a relevant test review, 65,898 stay. Table IX is therefore not a subset-comparable version of Table VIII; it describes another group.
2. **Different catalogue.** The global model has never seen products whose first review falls after the cutoff, so it can neither recommend them nor be credited for them. 139,962 positive test reviews fall on such products and are not scored. This is the 65,862-product catalogue.
3. **No look-ahead.** In the per-user split one user's training data can be newer than another user's test data. The global split removes this, so it is the harder and more realistic setting, and the TF-IDF weights and popularity counts are fitted on the global training part only. A bias remains, though: the 5-core filter of Task 1 uses the full review history before the split (a user's fifth review may fall in the test period and still decide whether the user is kept), so temporal selection bias is still possible in both tests.
4. **Popularity is relatively stronger (possible explanation).** The content model's MAP@5 relative to Popularity falls from about 2.1 times to about 1.08 times. One plausible reason is that products popular before the cutoff are a better guess for the period after it. We did not test this, and the other differences above (users, catalogue) may also contribute.

The GUI serves the per-user model (77,551 products), not the global one.

## Why the global comparison is uncertain

The paired mean MAP@5 difference to Popularity is +0.00035, with a 95 % interval from -0.00020 to +0.00090 (`global_holdout/summary.json`). The interval contains zero, so the data do not establish that the content model beats Popularity in the global test. Of the 65,898 users only 970 are better with the content model and 728 are worse; all others have the same AP@5 under both models (presumably zero hits in both lists; the summary does not break this down). Absolute recall stays low in both models. The per-user result is a clear gain over Popularity, but it does not carry over as a claim to the global setting.

## How the GUI works

`task3_gui/app.py` loads the exported artifacts of `task2a_modeling` once, and `get_recommendations()` is the only place that calls `ContentRecommender.recommend_top_5()`. `gui_helpers.py` only formats that DataFrame (cards, table, CSV, comparison) and never re-ranks or re-scores. Unknown users get an error, users without a rating of 4 or 5 in training get a warning and no list.

The new tests check this contract: cards equal `recommend_top_5()`; a ranking rebuilt from `score_users()` and `top_k()` gives the same products in the same order; no product already seen in training is shown; an unsupported profile gets no list in the model (`ValueError`, rows filled with -1 and NaN) and none in the GUI.
