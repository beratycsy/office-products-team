# Part 1 - Model and pipeline (Onur)

Files: `recommender.py`, `pipeline.py`, `requirements.txt` (all in `task2a_modeling/`).

## What the model does

1. Every product is a **TF-IDF vector** of its cleaned text (title, features, description, category path, main category). Unigrams and bigrams, 50,000 terms, minimum document frequency 3, sublinear term frequency, each vector L2-normalised. The matrix has 77,551 rows and about 10.6 million non-zero entries. The vocabulary and IDF weights are fitted only on the 77,145 products that occur in the training interactions.
2. The user **profile** is the weighted average of the vectors of the products that the user rated at least 4 in the training part of the history. The weight of a liked product is `rating x 2^(-age / 180 days)`, where the age is counted from the user's own newest liked training product (not from today).
3. All products are scored by **cosine similarity** to the profile. Because every item vector has length 1, the score is the dot product of the L2-normalised profile with the item vector.
4. Products that the user reviewed in training are removed. The five best scores are returned. Equal scores are ordered by the catalogue position, so the result is deterministic.

## Where to find it

| What | Where |
|---|---|
| Class used by the evaluation and by the GUI | `recommender.py`, `ContentRecommender` |
| Profile (weighted sum of liked item vectors) | `_raw_profiles` |
| Cosine scores, seen items set to `-inf` | `score_variants` / `score_users` |
| Top-5 with deterministic ties | `top_k` |
| What the GUI calls (`KeyError` unknown user, `ValueError` no usable profile) | `recommend_top_5` |
| Per-user chronological split (oldest `floor(0.8 n)` interactions for training) | `pipeline.py`, `chronological_split` |
| Profile weights (rating x time decay) | `pipeline.py`, `Split.weights`, `decayed_matrix` |
| TF-IDF settings | `pipeline.py`, `fit_tfidf` (values in `protocol.json`) |
| Precision@5, Recall@5, AP@5 | `pipeline.py`, `metrics_from_hits`, `evaluate_many` |
| Random and Popularity baselines | `pipeline.py`, `random_fn`, `popularity_fn` |
| Popularity blend and MMR (validation experiments only) | `pipeline.py`, `blend_popularity`, `mmr_select` |

## Why these choices

- **TF-IDF and cosine:** the course guide recommends them; TF-IDF lowers the weight of words that occur in almost every product, and cosine compares the direction of two vectors, not the length of the texts.
- **Chronological split:** a recommender predicts what a user will do later. A random split would let the model see later reviews (leakage). The 80% share is rounded down for every user, so the overall training share is 75.64%.
- **Only ratings of 4 and 5 build the profile:** low ratings mean the user did not like the content. Ratings of 1 and 2 were tested separately (Rocchio negative feedback, no measurable gain).
- **Time decay:** newer liked products describe the user's current interest better. The 180 days were chosen on a validation split inside the training data.
- **Users without a liked training item** (1,589 users) get no list; the GUI shows a cold-start warning.

## Limits of this part

- The model uses only product text. It does not use other users' ratings, prices or brands.
- Lists can be very homogeneous (many listings of nearly the same product).
- Absolute scores are low: Precision@5 is about 0.5%. The comparison with Random and Popularity is the meaningful result (Part 3).

## Three points that are often asked

- **Training vocabulary.** `fit_tfidf` learns the vocabulary and the IDF weights only from products that occur in the training interactions (77,145 of 77,551 products). All products are then transformed with this vocabulary, so a word that appears only in test-period products cannot influence the model. `test_vocabulary_is_learned_from_training_products_only` checks this.
- **Zero profile.** The profile is the weighted sum of the vectors of the liked training products. It is zero when a user has no liked training product (1,589 users) or when all liked products have empty text vectors (no such user in the data). Then no similarity can be computed, so `recommend_top_5` raises `ValueError` and the GUI shows a warning instead of an invented list. `test_zero_profile_and_unknown_user` checks this.
- **Why the popularity blend and MMR stayed exploratory.** Both were run on the validation split only, after the main selection. The popularity blend raised validation MAP@5 but lowered catalogue coverage (81.7% to 56.6%), its best weight was at the edge of the tested range, and it would no longer be a purely content-based model. MMR changes the descending order of the cosine scores that the GUI displays. Neither was evaluated on the test set, so the deployed model stays the 180-day profile.

## Check it yourself

```powershell
python -m pip install -r task2a_modeling/requirements.txt
python -m pytest task2a_modeling/test_unit.py task2a_modeling/test_profile_ranking.py -v
```

`test_unit.py` (15 checks) and `test_profile_ranking.py` (6 checks) use synthetic data, no Task 1 files needed. `test_profile_ranking.py` builds one user with a recent 4-star item and a 180-day-old 5-star item with orthogonal vectors and checks the weights 4 and 2.5, the cosine order, the exclusion of seen items and catalogue order for ties.
