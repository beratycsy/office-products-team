# Task 2 v3: experiments and result

All numbers come from `outputs/` (`experiment_results.csv`, `popularity_blend_results.csv`,
`mmr_results.csv`, `evaluation_results.csv`, `run_summary.json`).

## 1. Result in one paragraph

The reference model (180-day half-life) was kept. Nine candidates were compared with a
Bonferroni interval (m = 9, z = 2.77) in a fixed order; none had an interval entirely
above zero. Two candidates were significantly worse (half-life 30 days, weighted
maximum). Two further experiments, a popularity prior and MMR re-ranking, were run on
validation data only and are not part of the model. The model was trained again and
evaluated once on the test set; the values are identical to the earlier ones:
Precision@5 0.005059, Recall@5 0.015142, MAP@5 0.008883.

## 2. What was checked first

| Check | Result |
|---|---|
| New code reproduces the stored 180-day validation result | exact: same 197,693 users, identical per-user AP@5 against `reference/validation_ap_180d.npy` (record written to `outputs/validation/reference_gate.json` by `run_validation.py`; not shipped) |
| Random and Popularity on validation and test | identical to the earlier values |
| Artifacts of this run vs the earlier 180-day run (working copy, not part of the submission) | TF-IDF matrix, `train_weights`, `train_seen`, index maps, product table and the sample list are identical; only `model_config.json` is new |
| Tests | 15 unit checks (formulas against brute-force implementations, batch invariance, ties, artifact round trip, selection rule, MMR, popularity blend); Task 3's 30 GUI tests pass with the new `recommender.py` |
| Originals | the earlier Task 1, Task 2 and GUI working folders (not part of the submission) kept their hashes; the submitted files are listed in `outputs/MANIFEST.sha256` |

## 3. Validation (197,693 users, `experiment_results.csv`)

Delta = MAP@5 difference to the reference in units of 1e-4, with the Bonferroni interval.

| Stage | Candidate | MAP@5 | Delta [interval] | Passed |
|---|---|---|---|---|
| 0 | Reference, H = 180 d | 0.01131 | - | - |
| 1 | H = 30 d | 0.01111 | -2.0 [-3.8, -0.3] | no (worse) |
| 1 | H = 90 d | 0.01123 | -0.8 [-1.9, +0.4] | no |
| 1 | H = 365 d | 0.01124 | -0.7 [-2.0, +0.6] | no |
| 1 | H = 730 d | 0.01112 | -1.8 [-3.8, +0.1] | no |
| 2 | weighted maximum | 0.01104 | -2.7 [-4.8, -0.7] | no (worse) |
| 2 | top-3 score | 0.01132 | +0.1 [-0.4, +0.6] | no |
| 3 | Rocchio beta 0.1 / 0.25 / 0.5 | 0.01131 / 0.01128 / 0.01125 | 0.0 / -0.3 / -0.5 | no |

Rocchio: 7.2% of inner-training interactions have at most two stars; 41,325 of the
197,693 validation users have such an item.

## 4. Separate experiments (validation only, not part of the model)

Popularity prior (family m = 5, z = 2.58), `popularity_blend_results.csv`:

| alpha | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| MAP@5 | 0.01131 | 0.01192 | 0.01246 | 0.01346 | 0.01454 | 0.01630 |
| coverage | 81.7% | 81.5% | 81.0% | 79.1% | 75.4% | 56.6% |

All intervals are above zero, and the best value is the largest one tested. The gain
comes from moving the lists towards popular products (coverage falls). The result is not
an improvement of the content-based method.

MMR (top-100 pool, plain 95% intervals), `mmr_results.csv`:

| lambda | MAP@5 | diversity | categories per list | coverage |
|---|---|---|---|---|
| 1.0 (reference) | 0.01131 | 0.459 | 1.78 | 81.7% |
| 0.9 | 0.01137 | 0.505 | 1.92 | 83.8% |
| 0.7 | 0.01131 | 0.617 | 2.31 | 88.0% |
| 0.5 | 0.01002 | 0.767 | 2.73 | 94.2% |

At lambda = 0.7 the diversity rises by about a third with no measurable change in MAP@5.
Diversity is measured in the model's own TF-IDF space.

## 5. Cost (this machine, 6 cores, 16 GB)

| Item | Value |
|---|---|
| Single request (`recommend_rows`, one user) | 5.0 ms (profile), 9.9 ms (max / top-3); the earlier code needed about 92 ms because the transposed TF-IDF matrix was rebuilt for every call and is now computed once |
| Validation of one profile model, 197,693 users | 189 s; max and top-3 together 469 s; three Rocchio variants together 314 s |
| Peak process memory | 1.4 GB (profile), 3.8 GB (max / top-3 with 6 threads) |
| Whole validation / final run | 48 min / 11 min |

## 6. Limits

- The test set was inspected twice before (first model, 180-day model). The final run is a reproduction, not an unbiased estimate, and no test-set interval was computed.
- The validation split had already been used to prefer 180 days, which favours it against the new half-lives.
- Explanations for why the candidates did not help (average profile already summarises few liked items; disliked items are similar to liked ones) are plausible but were not tested.
- Only one set of grid values was run for each experiment; none was added afterwards.
- The popularity prior and MMR were not run on the test set and are not in the GUI.
