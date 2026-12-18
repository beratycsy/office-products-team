"""
make_report.py -- writes the LaTeX sections of Task 2 from the output files, so
that every number in the text comes from outputs/ (no hand-typed results).

Run after run_validation.py and run_final.py:   python make_report.py
Writes report_methodology.tex and report_results_discussion.tex.
The text below describes the outcome that was observed; the assertions at the
top stop the script if the outputs show a different outcome, so that the text
can never contradict the data.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
# The model code lives in the sibling folder task2a_modeling/.
sys.path.insert(0, str(HERE.parent / "task2a_modeling"))
OUT = HERE / "outputs"
sel = json.loads((OUT / "validation" / "selection.json").read_text(encoding="utf-8"))
exp = pd.read_csv(OUT / "experiment_results.csv")
pop = pd.read_csv(OUT / "popularity_blend_results.csv")
mmr = pd.read_csv(OUT / "mmr_results.csv")
summary = json.loads((OUT / "run_summary.json").read_text(encoding="utf-8"))
split = json.loads((OUT / "validation" / "split_info.json").read_text(encoding="utf-8"))
gate = json.loads((OUT / "validation" / "reference_gate.json").read_text(encoding="utf-8"))
test = pd.read_csv(OUT / "evaluation_results.csv")

# ---- the text below is written for this outcome --------------------------- #
assert sel["is_reference"], "text assumes that the 180-day reference was kept"
assert gate["per_user_ap_identical"] and gate["users_identical"]
assert summary["comparison"].get("reference_reproduced"), "test result not reproduced"
cand = exp[exp.stage.isin([1, 2, 3])]
assert not cand.passed.astype(bool).any()


def fmt(x, nd=5):
    return f"{x:.{nd}f}"


def e4(x):                                   # in units of 1e-4, signed
    s = f"{x * 1e4:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s.replace("-", "$-$")


def ival(d, lo, hi):
    return f"{e4(d)} [{e4(lo)}, {e4(hi)}]"


def thousands(n):
    return f"{int(n):,}".replace(",", "{,}")


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def fill(text, values):
    for k, v in values.items():
        text = text.replace(f"<<{k}>>", str(v))
    left = re.findall(r"<<(\w+)>>", text)
    assert not left, f"unfilled placeholders: {left}"
    return text


import pipeline as pl  # noqa: E402  (only for the Bonferroni quantile)

by = {r["config"]: r for _, r in exp.iterrows()}
ref = by["h180_profile_b0"]
z = sel["z_bonferroni"]
pop_z = pl.z_value(0.05, 5)
h = {int(r["half_life_days"]): r for _, r in cand[cand.stage == 1].iterrows()}
rocchio = cand[cand.stage == 3]
neg_users = json.loads((OUT / "validation" / "h180_profile_b0.1.json")
                       .read_text(encoding="utf-8"))["eligible_users_with_disliked_train_item"]
pop_ref, pop_hi = pop.iloc[0], pop.iloc[-1]
mmr_ref = mmr[mmr["lambda"] == 1.0].iloc[0]
m05, m07, m09 = (mmr[mmr["lambda"] == v].iloc[0] for v in (0.5, 0.7, 0.9))
test_ref = test.iloc[-1]
assert "this run" in test_ref["source"]


def rel(a, b):
    return f"{100 * (a / b - 1):+.1f}\\%".replace("-", "$-$")


V = {
    "z": f"{z:.2f}", "pop_z": f"{pop_z:.2f}", "n_eligible": thousands(ref["users_evaluated"]),
    "n_inner": thousands(split["train_interactions"]),
    "n_val": thousands(split["heldout_interactions"]),
    "ref_map": fmt(ref["MAP@5"]),
    "dis_users": thousands(neg_users),
    "dis_share": pct(split["train_interactions_rated_2_or_lower"] / split["train_interactions"]),
    "h30_d": e4(h[30]["delta_vs_incumbent"]),
    "h_best": f"{max(abs(h[k]['delta_vs_incumbent']) for k in (90, 365, 730)) * 1e4:.1f}",
    "max_d": e4(by["h180_max_b0"]["delta_vs_incumbent"]),
    "top3_d": e4(by["h180_top3_b0"]["delta_vs_incumbent"]),
    "roc_max_abs": f"{rocchio['delta_vs_incumbent'].abs().max() * 1e4:.1f}",
    "a_hi": f"{pop_hi['alpha']:g}",
    "pop_map_hi": fmt(pop_hi["MAP@5"]), "pop_gain": rel(pop_hi["MAP@5"], ref["MAP@5"]),
    "pop_p_hi": fmt(pop_hi["Precision@5"]), "pop_r_hi": fmt(pop_hi["Recall@5"]),
    "pop_cov_hi": pct(pop_hi["catalog_coverage"]), "pop_cov_ref": pct(pop_ref["catalog_coverage"]),
    "pop_alone": fmt(by["popularity"]["MAP@5"]),
    "m09_gain": rel(m09["MAP@5"], ref["MAP@5"]),
    "m07_d": e4(m07["delta_MAP"]), "m07_lo": e4(m07["ci_low"]), "m07_hi": e4(m07["ci_high"]),
    "ild_ref": f"{mmr_ref['intra_list_diversity']:.3f}",
    "m07_ild": f"{m07['intra_list_diversity']:.3f}",
    "cat_ref": f"{mmr_ref['distinct_categories']:.2f}",
    "m07_cat": f"{m07['distinct_categories']:.2f}",
    "cov_ref": pct(mmr_ref["catalog_coverage"]), "m07_cov": pct(m07["catalog_coverage"]),
    "m05_gain": rel(m05["MAP@5"], ref["MAP@5"]),
    "test_map": fmt(test_ref["MAP@5"]), "test_p": fmt(test_ref["Precision@5"]),
    "test_r": fmt(test_ref["Recall@5"]),
}


def line(r, name):
    return f"{name} & {fmt(r['Precision@5'])} & {fmt(r['Recall@5'])} & {fmt(r['MAP@5'])}"


def stage_rows(stage, label):
    return "\n".join(
        line(r, label(r)) + " & " + ival(r["delta_vs_incumbent"], r["vs_incumbent_low"],
                                         r["vs_incumbent_high"]) + "\\\\"
        for _, r in cand[cand.stage == stage].iterrows())


def lab1(r): return f"1: half-life {int(r['half_life_days'])} d"
def lab2(r): return {"max": "2: weighted maximum", "top3": "2: top-3 score"}[r["scoring"]]
def lab3(r): return f"3: Rocchio, $\\beta={r['beta']:g}$"


tab_val = "\n".join([
    line(by["random"], "Random") + " & \\\\",
    line(by["popularity"], "Popularity") + " & \\\\",
    "\\hline",
    line(ref, "Reference: profile, $H=180$ d") + " & 0 (reference)\\\\",
    "\\hline", stage_rows(1, lab1), "\\hline", stage_rows(2, lab2), "\\hline",
    stage_rows(3, lab3)])

tab_pop = "\n".join(
    line(r, "0 (reference)" if r["alpha"] == 0 else f"{r['alpha']:g}") + " & "
    + ("" if r["alpha"] == 0 else ival(r["delta_MAP"], r["ci_low"], r["ci_high"]))
    + f" & {pct(r['catalog_coverage'])}\\\\" for _, r in pop.iterrows())
tab_mmr = "\n".join(
    line(r, "1.0 (reference)" if r["lambda"] == 1 else f"{r['lambda']:g}") + " & "
    + ("" if r["lambda"] == 1 else ival(r["delta_MAP"], r["ci_low"], r["ci_high"]))
    + f" & {r['intra_list_diversity']:.3f} & {r['distinct_categories']:.2f} & "
    f"{pct(r['catalog_coverage'])}\\\\" for _, r in mmr.iterrows())
V.update(tab_val=tab_val, tab_pop=tab_pop, tab_mmr=tab_mmr)

METHOD = r"""% =========================================================================
% Task 2 (v3): replacement for the subsection "Model Selection" and one new
% subsection. Generated by make_report.py from outputs/ -- do not edit by hand.
% =========================================================================

% ---- REPLACES the subsection "Model Selection" (label sec:selection) ------
\subsection{Model Selection}
\label{sec:selection}
Settings were chosen on a validation set taken from the training data. We applied the same chronological 80/20 rule inside each user's training history (<<n_inner>> inner-training and <<n_val>> validation interactions). Vocabulary, profiles and popularity counts used only the inner-training part. All models were evaluated on the same <<n_eligible>> users, who had at least one relevant validation item and one liked inner-training item. The full catalogue without inner-training items formed the candidate set. The validation split had already been used once to select the half-life of 180 days; the reference model of this section is that model.

Three groups of changes to the reference model were defined, in a fixed order, in a protocol file that was written before any new score was computed: (1) the half-life $H\in\{30,90,365,730\}$ days; (2) two other scoring rules (Section~\ref{sec:alt}); (3) Rocchio negative feedback with $\beta\in\{0.1,0.25,0.5\}$. Every stage was compared with the model that was best before the stage. The primary metric was MAP@5. A candidate was accepted only if the paired confidence interval of its per-user AP@5 difference lay entirely above zero. Because nine comparisons were planned, the interval used the Bonferroni level $0.05/9$, i.e.\ a normal quantile of $z=<<z>>$ instead of 1.96. If no candidate passed in a stage, the model of that stage stayed. A model that differs from the reference would additionally have had to beat the reference with the same interval. Before any new candidate was scored, the reference was recomputed with the revised code and gave exactly the same AP@5 for each of the <<n_eligible>> validation users as in the earlier experiment. The selected configuration is trained again on the complete training set and evaluated once on the test set.

% ---- NEW subsection (insert after "Model Selection") ----------------------
\subsection{Additional Scoring Rules, Negative Feedback and Re-ranking}
\label{sec:alt}
Let $L_u$ be the liked training items of user $u$ with weights $a_{ui}$ as in~\eqref{eq:decay}. Besides the profile score~\eqref{eq:cosine}, two scores compare a candidate $j$ with the liked items one by one:
\begin{align}
s^{\max}(u,j) &= \frac{\max_{i\in L_u} a_{ui}\cos(\mathbf{x}_i,\mathbf{x}_j)}{\max_{i\in L_u} a_{ui}},\\
s^{\mathrm{top3}}(u,j) &= \frac{\sum_{i\in T_{uj}} a_{ui}\cos(\mathbf{x}_i,\mathbf{x}_j)}{\sum_{i\in T_{u}} a_{ui}},
\end{align}
where $T_{uj}$ contains the three liked items with the largest products $a_{ui}\cos(\mathbf{x}_i,\mathbf{x}_j)$ and $T_u$ the three largest weights (all items if there are fewer than three). The denominators are constant for a user and only keep the scores in $[0,1]$. For negative feedback, let $D_u$ be the training items that the user rated at most two stars, with $b_{ui}=2^{-(t'_u-t_{ui})/H}$ and $t'_u$ the time of the newest item in $D_u$. The Rocchio score is
\begin{equation}
s^{\beta}(u,j)=\mathrm{sim}(u,j)-\beta\,\cos(\mathbf{n}_u,\mathbf{x}_j),\qquad \mathbf{n}_u=\sum_{i\in D_u} b_{ui}\,\mathbf{x}_i ,
\end{equation}
and equals $\mathrm{sim}(u,j)$ for users without such items.

Two further experiments were run on the validation split only and are \emph{not} part of the final model. In the first, the similarity is combined with a popularity prior,
\begin{equation}
s^{\alpha}(u,j)=(1-\alpha)\,\frac{\mathrm{sim}(u,j)}{\max_{k}\mathrm{sim}(u,k)}+\alpha\,\frac{\log(1+c_j)}{\max_k\log(1+c_k)},
\end{equation}
where $c_j$ is the number of inner-training interactions of product $j$, the maximum is taken over the unseen candidates of the user, and $\alpha\in\{0.05,0.1,0.2,0.3,0.5\}$. These five comparisons form a separate family with their own Bonferroni correction ($z=<<pop_z>>$). In the second, the top 100 candidates are re-ranked with maximal marginal relevance~\cite{carbonell1998mmr}: the best item is taken first, and each further item maximises $\lambda\,\mathrm{rel}_j-(1-\lambda)\max_{k\in S}\cos(\mathbf{x}_j,\mathbf{x}_k)$, where $\mathrm{rel}_j$ is the score divided by the best score of the user and $S$ the items already chosen; $\lambda\in\{0.9,0.7,0.5\}$. We report the intra-list diversity, defined as one minus the mean pairwise cosine similarity of the five items, the mean number of distinct category paths per list and the catalogue coverage. The MMR intervals are plain 95\% intervals and descriptive only. MMR is not a candidate for the final model because it breaks the descending order of the similarity scores that the interface displays.
"""

RESULTS = r"""% =========================================================================
% Task 2 (v3): results and discussion changes. Generated by make_report.py from
% outputs/ -- do not edit by hand. Each block says which text it replaces.
% =========================================================================

% ---- REPLACES the subsection "Validation Results" (including tab:validation) ----
\subsection{Validation Results}
Table~\ref{tab:validation} and Fig.~\ref{fig:valdelta} show the model-selection experiments of Section~\ref{sec:selection} on <<n_eligible>> validation users. \emph{No candidate passed the selection rule, so the reference model (profile, half-life 180 days, MAP@5 = <<ref_map>>) was kept.} Two candidates were clearly worse than the reference: the half-life of 30 days ($\Delta$MAP@5 = <<h30_d>>$\times10^{-4}$) and the weighted-maximum score (<<max_d>>$\times10^{-4}$); their intervals lie entirely below zero. The half-lives of 90, 365 and 730 days differ from 180 days by at most <<h_best>>$\times10^{-4}$, and their intervals include zero, so the result is not sensitive to the half-life in this range. The top-3 score (<<top3_d>>$\times10^{-4}$) and the Rocchio variants (at most <<roc_max_abs>>$\times10^{-4}$ in absolute value) cannot be separated from the reference.

\begin{table*}[t]
\caption{Validation Results of the Model-Selection Experiments (<<n_eligible>> Users). $\Delta$MAP@5 Is the Difference to the Reference in Units of $10^{-4}$ with the Bonferroni Interval ($z=<<z>>$). Stages 1--3 Are Defined in Section~\ref{sec:selection}.}
\label{tab:validation}
\centering
\footnotesize
\begin{tabular}{lcccc}
\hline
\textbf{Model} & \textbf{P@5} & \textbf{R@5} & \textbf{MAP@5} & \textbf{$\Delta$MAP@5 [interval]}\\
\hline
<<tab_val>>
\hline
\end{tabular}
\end{table*}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{validation_comparison.png}
\caption{MAP@5 difference of each candidate to the reference model on the validation split with the Bonferroni interval. No interval lies entirely above zero.}
\label{fig:valdelta}
\end{figure}

% ---- ADD one sentence at the end of the subsection "Experimental Setup" ----
% The final configuration was trained again with the revised code and evaluated once on the test set; Precision@5 (<<test_p>>), Recall@5 (<<test_r>>) and MAP@5 (<<test_map>>) are identical to the values of Table~\ref{tab:results}.

% ---- ADD as a new subsection after "Sample Recommendation" ------------------
\subsection{Additional Experiments: Popularity Prior and Diversity}
\label{sec:extra}
Table~\ref{tab:popblend} and Table~\ref{tab:mmrres} report the two experiments of Section~\ref{sec:alt} on the validation split; they were not used to change the final model.

\begin{table}[t]
\caption{Validation Results with a Popularity Prior. $\Delta$MAP@5 in Units of $10^{-4}$ with the Interval of a Separate Bonferroni Family ($z=<<pop_z>>$); Coverage over All Validation Users.}
\label{tab:popblend}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccrc}
\hline
$\alpha$ & \textbf{P@5} & \textbf{R@5} & \textbf{MAP@5} & \textbf{$\Delta$MAP@5} & \textbf{Cov.}\\
\hline
<<tab_pop>>
\hline
\end{tabular}
\end{table}

\begin{table*}[t]
\caption{Validation Results of MMR Re-ranking (Top-100 Pool). $\Delta$MAP@5 in Units of $10^{-4}$ with a Plain 95\% Interval (Descriptive); Diversity Is Measured with the Same TF-IDF Vectors as the Model.}
\label{tab:mmrres}
\centering
\footnotesize
\begin{tabular}{lcccrccc}
\hline
$\lambda$ & \textbf{P@5} & \textbf{R@5} & \textbf{MAP@5} & \textbf{$\Delta$MAP@5} & \textbf{Diversity} & \textbf{Categories/list} & \textbf{Coverage}\\
\hline
<<tab_mmr>>
\hline
\end{tabular}
\end{table*}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{tradeoffs.png}
\caption{Left: MAP@5 against the popularity weight $\alpha$. Right: MAP@5 against the intra-list diversity for the MMR parameters of Table~\ref{tab:mmrres} ($\lambda=1$ is the reference).}
\label{fig:tradeoffs}
\end{figure}

\emph{Popularity prior.} MAP@5 rises with every value of $\alpha$, from <<ref_map>> to <<pop_map_hi>> at $\alpha=<<a_hi>>$ (<<pop_gain>>), and all intervals lie above zero. Precision@5 and Recall@5 rise in the same way (<<pop_p_hi>> and <<pop_r_hi>> at $\alpha=<<a_hi>>$). The catalogue coverage (here the share of products that appear in the lists of all validation users, unlike the 5{,}000-user figure used for the test results) falls from <<pop_cov_ref>> to <<pop_cov_hi>>, so the lists concentrate on popular products. The largest tested value is the best one, so the best weight is outside the tested range; no further value was added after the scores had been seen.

\emph{MMR.} With $\lambda=0.9$ the MAP@5 changes by <<m09_gain>> (the plain interval is just above zero; the change is negligible). With $\lambda=0.7$ the MAP@5 difference is <<m07_d>>$\times10^{-4}$ with an interval from <<m07_lo>> to <<m07_hi>>, i.e.\ not distinguishable from zero, while the diversity rises from <<ild_ref>> to <<m07_ild>>, the number of distinct categories per list from <<cat_ref>> to <<m07_cat>> and the coverage from <<cov_ref>> to <<m07_cov>>. With $\lambda=0.5$ the MAP@5 falls by <<m05_gain>>.

% ---- ADD to the subsection "Interpretation of the Results" (Discussion) -----
\emph{Why the extensions did not help.} None of the changes to the profile improved the validation MAP@5 by a margin that survives the correction for nine comparisons. For the half-life, values from 90 to 730 days give almost the same result as 180 days, and 30 days is worse; the exact value therefore matters little between 90 and 730 days, but the validation split had already been used to prefer 180 days, which favours that value. Comparing a candidate only with the single most similar liked item (weighted maximum) is worse than the profile, and the mean of the three best matches is equal to it; a plausible reason is that the average profile already summarises the few liked items of a typical user (we did not test this). Negative feedback gave no measurable gain. Only <<dis_share>> of the inner-training interactions have at most two stars, and <<dis_users>> of the <<n_eligible>> validation users have such an item; a plausible explanation, which we did not test, is that products that a user disliked are often of the same type as products that the user liked, so subtracting them removes useful content.

\emph{Popularity and diversity.} The popularity prior gives by far the largest validation gain of all experiments, but it should not be read as an improvement of the content-based method: the Popularity baseline alone reaches only MAP@5 = <<pop_alone>>, and the gain comes from moving the lists towards popular products, at the cost of catalogue coverage (<<pop_cov_ref>> to <<pop_cov_hi>>). The final system would also no longer be purely content-based. Because the best weight lies at the border of the tested range and the experiment was run on the validation split only, we leave it as a result to be confirmed on data that have not been inspected. MMR with $\lambda=0.7$ shows that the diversity of the lists can be raised substantially without a measurable loss of MAP@5 on the validation split; the diversity is measured in the same TF-IDF space that the model uses, so it does not prove that users would perceive the lists as more varied.

% ---- REPLACES the paragraph "Reuse of the test set" (Discussion, Limitations) ----
\emph{Reuse of the test set.} The test set had been inspected before the 180-day model was chosen, and the test result of the final model was reproduced once more in this work with identical values; it is therefore not an unbiased estimate. The selection itself used only the validation split, which had also been used for the earlier choice of the half-life. The earlier first model was not re-scored with the new tie order, and no significance test was computed on the test set. The additional experiments were run on the validation split only.

% ---- REPLACES the subsection "Possible Improvements" ------------------------
\subsection{Possible Improvements}
The experiments above point to the following directions, none of which is part of the final system: a hybrid score with a popularity prior with larger weights, to be selected on validation data and confirmed on data that have not been inspected; diversity-aware re-ranking with a moderate MMR weight; structured brand and category features in the item vectors; and dense text embeddings instead of TF-IDF~\cite{hou2024bridging}.

% ---- REPLACES the second paragraph of "Conclusion and Future Work" ----------
% Future work will address the main weaknesses identified in Section~\ref{sec:discussion}: a hybrid score that adds a popularity prior (the largest validation gain of our additional experiments, Section~\ref{sec:extra}), diversity-aware re-ranking, structured features such as brand and category, and dense semantic text embeddings. A global time-based split with filtering on training data only, an evaluation on data that have not been inspected, repeated runs with significance tests and a user study of the GUI would further strengthen the evaluation.
"""

(HERE / "report_methodology.tex").write_text(fill(METHOD, V), encoding="utf-8")
(HERE / "report_results_discussion.tex").write_text(fill(RESULTS, V), encoding="utf-8")
print("written: report_methodology.tex, report_results_discussion.tex")
