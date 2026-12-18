# Team work plan

This plan assigns the next round of work. The original implementation credits are in the [README](README.md). Each person owns one Task 2 question, one integration check and one peer review. Use one branch per change. Open a pull request from your own account with the test command, observed result and a limitation. Do not change frozen scores or the selection protocol.

| Lead and branch | Task 2 question | Integration check | Review |
|---|---|---|---|
| Berat Nur Yücesoy · `berat/data-validation` | Did the nine comparisons support a change from 180 days? | Match the Task 1 counts and file hashes to the split, protocol and selected run. Test a mismatch. | Tuğçe's evaluation |
| Azat Onur Yücesoy · `onur/profile-ranking` | How do ratings, age and cosine scores give a top five? | Add a small deterministic ranking test for the half-life, seen items and ties. Compare with a hand calculation. | Berat's validation |
| Tuğçe Çevik · `tugce/evaluation-ui` | Why does the global test differ from the per-user test? | Check both tables and the global interval. Test the GUI ranking against the scoring class and an unsupported profile. | Onur's ranking |

## Rehearsal

Allow four minutes per person. Spend two minutes on the Task 2 question, one on evidence and one on a limitation. Then rotate questions. Each person should be able to explain the split, the score, the baselines and the difference between validation and testing.

- **Berat:** Tables I–III and VII. Read `task1_preprocessing/code/task1_preprocessing.py`, `task2b_evaluation/protocol.json` and `run_validation.py`.
- **Onur:** Table IV and the two exploratory experiments in Tables XI–XII. Read [the model notes](docs/part1_model_and_pipeline.md), `pipeline.py` and `recommender.py` in `task2a_modeling/`.
- **Tuğçe:** Tables V, VIII and IX. Trace `task2a_modeling/run_final.py`, `task2b_evaluation/evaluate_global_holdout.py` and `task3_gui/app.py`.

The issue tracker records assignments. A review or planned task does not imply authorship of earlier code.
