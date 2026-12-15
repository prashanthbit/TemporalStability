"""LaTeX tables of the revised manuscript that come from the corrected (canonical) re-run.

Reads only code/results/revision1/canonical/*.csv|json (written by canon_analyse.py) and
writes code/results/revision1/tex/<name>.tex, which are pasted unchanged into the
manuscript. Nothing is typed by hand.

Run from code/ after canon_analyse.py:  python3 -I revision1/tex_tables_canon.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results" / "revision1"
CAN = R / "canonical"
OUT = R / "tex"
IDX = ["active_reflective", "sensing_intuitive", "sequential_global"]
T = {i: i.replace("_", r"\_") for i in IDX + ["visual_verbal"]}
ORDER = [("majority", "Majority class"), ("persistence", "Persistence (t+1 = t)"),
         ("logreg", "Logistic regression"), ("rf", "Random forest"),
         ("xgboost", "Gradient boosting (XGBoost)"), ("kmeans_svm", "k-means $\\to$ SVM"),
         ("fcm_svm", "Fuzzy c-means $\\to$ SVM"),
         ("spectral_svm", "Spectral $\\to$ SVM \\cite{kumar2024spectral}"),
         ("dpc_svm", "Density peak $\\to$ SVM \\cite{kumar2026dpc}"),
         ("lstm", "LSTM"), ("transformer", "Transformer encoder")]
PC = r">{\centering\arraybackslash}p{%s}"
PL = r">{\raggedright\arraybackslash}p{%s}"


def rows(name):
    with open(CAN / name) as f:
        return list(csv.DictReader(f))


def fl(x):
    return float(x) if x not in ("", "nan", None) else 0.0


def table(caption, label, colspec, body, red_body=True, font=None):
    b = [r"\begin{revblock}"] if red_body else []
    e = [r"\end{revblock}"] if red_body else []
    return "\n".join([r"\begin{table*}[htbp]", r"\centering", r"\caption{" + caption + "}",
                      r"\label{" + label + "}", *b, *([font] if font else []),
                      r"\begin{tabularx}{\textwidth}{" + colspec + "}", r"\hline", *body,
                      r"\end{tabularx}", *e, r"\end{table*}", ""])


def main_tables():
    t = {(r["target"], r["method"]): r for r in rows("table4_main.csv")}
    best = {i: max((m for m, _ in ORDER if (i, m) in t),
                   key=lambda m: fl(t[(i, m)]["macro_f1_mean"])) for i in IDX}
    head = (r"\textbf{Method} & " + " & ".join(
        r"\textbf{" + T[i] + f" (n = {int(fl(t[(i, 'persistence')]['n_test'])):,})" + "}"
        for i in IDX) + r" \\ \hline")
    body = [head]
    maxsd = 0.0
    for m, lab in ORDER:
        cells = []
        for i in IDX:
            r = t.get((i, m))
            if r is None:
                cells.append("--")
                continue
            sd = fl(r["macro_f1_sd"])
            maxsd = max(maxsd, sd)
            c = f"{fl(r['macro_f1_mean']):.3f} ± {sd:.3f}"
            cells.append(r"\textbf{" + c + "}" if best[i] == m else c)
        body.append(lab + " & " + " & ".join(cells) + r" \\ \hline")
    cap = (r"Forecasting the next week\textquotesingle s indicator class. Macro-F1, mean ± "
           r"standard deviation over 5 seeds; trained on 2013 presentations, tested in 2014, "
           r"six shared modules, grouped by learner. sensing\_intuitive is evaluated on modules "
           r"DDD/FFF/GGG only, where both the poles are well represented "
           r"(Section~\ref{sec:degenerate}). Best per column in bold. \rev{Recomputed after the "
           r"two corrections described in Section~\ref{sec:cohort}; every value is from "
           r"\texttt{code/results/revision1/canonical/table4\_main.csv}.}")
    main = table(cap, "tab:main", "|C|C|C|C|", body)

    body = [r"\multirow{2}{*}{\textbf{Method}} & " + " & ".join(
        r"\multicolumn{3}{c|}{\textbf{" + T[i] + "}}" for i in IDX) + r" \\ \cline{2-10}",
            " & " + " & ".join(["BAcc", r"$\kappa$", "Acc"] * 3) + r" \\ \hline"]
    msd = 0.0
    for m, lab in ORDER:
        cells = []
        for i in IDX:
            r = t.get((i, m))
            if r is None:
                cells += ["--"] * 3
                continue
            for k in ("balanced_acc", "kappa", "accuracy"):
                cells.append(f"{fl(r[k + '_mean']):.3f}")
                msd = max(msd, fl(r[k + "_sd"]))
        body.append(lab + " & " + " & ".join(cells) + r" \\ \hline")
    maj = t[("sensing_intuitive", "majority")]
    nm = {"persistence": "persistence", "lstm": "the LSTM", "transformer": "the transformer"}
    lower = [f"{nm[m]} ({fl(t[('sensing_intuitive', m)]['accuracy_mean']):.3f})"
             for m in ("persistence", "lstm", "transformer")
             if fl(t[("sensing_intuitive", m)]["accuracy_mean"]) < fl(maj["accuracy_mean"])]
    others = (", ".join(lower[:-1]) + " and " + lower[-1]) if len(lower) > 1 else "".join(lower)
    cap = (r"\rev{Balanced accuracy (BAcc), Cohen's $\kappa$ and accuracy (Acc) for the runs of "
           r"Table~\ref{tab:main}: mean over 5 seeds (largest standard deviation across seeds "
           f"{msd:.3f}). Source: \\texttt{{code/results/revision1/canonical/table4\\_main.csv}}. "
           r"Accuracy rewards the majority class: on sensing\_intuitive the majority rule (Acc "
           f"{fl(maj['accuracy_mean']):.3f}) is more accurate than "
           + (others if others else "several learned models") +
           r", while its BAcc is 0.333 and its $\kappa$ is 0.}")
    metrics = table(cap, "tab:mainmetrics",
                    "|" + PL % "3.3cm" + "|C|C|C|C|C|C|C|C|C|", body)
    return main, metrics


def vvconf():
    pc = [r for r in rows("per_class_pooled.csv") if r["target"] == "visual_verbal"]
    t = {(r["target"], r["method"]): r for r in rows("table4_main.csv")}
    by = defaultdict(dict)
    for r in pc:
        by[r["method"]][int(r["cls"])] = r
    meths = [m for m, _ in ORDER if m in by]
    lab = dict(ORDER)
    sup = [int(by[meths[0]][c]["support"]) for c in range(3)]
    body = [r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c|}{\textbf{Recall, class (number correct)}} "
            r"& \multicolumn{3}{c|}{\textbf{Precision, class}} & \multirow{2}{*}{\textbf{Acc}} & "
            r"\multirow{2}{*}{\textbf{mF1}} & \multirow{2}{*}{$\boldsymbol{\kappa}$} \\ \cline{2-7}",
            " & " + " & ".join(str(c) for c in range(3)) + " & "
            + " & ".join(str(c) for c in range(3)) + r" & & & \\ \hline"]
    for m in meths:
        rec = []
        for c in range(3):
            r = by[m][c]
            n = int(r["support"])
            rec.append(f"{fl(r['recall']):.3f}" if c == 0 else
                       f"{fl(r['recall']):.3f} ({round(fl(r['recall']) * n):,})")
        prec = [f"{fl(by[m][c]['precision']):.3f}" for c in range(3)]
        tt = t[("visual_verbal", m)]
        body.append(lab[m] + " & " + " & ".join(rec + prec) +
                    f" & {fl(tt['accuracy_mean']):.3f} & {fl(tt['macro_f1_mean']):.3f} & "
                    f"{fl(tt['kappa_mean']):.3f}" + r" \\ \hline")
    cap = (r"\rev{The degenerate visual\_verbal label on the 2014 test set: per-class recall with "
           r"the number of correctly classified instances for the two minority classes, per-class precision, and overall "
           r"scores (Acc accuracy, mF1 macro-F1; mean over 5 seeds; counts from the seed-averaged "
           r"recall). Class supports: "
           + ", ".join(f"class {c} {s:,}" for c, s in enumerate(sup)) +
           r". An always-majority rule has zero recall on both minority classes. Source: "
           r"\texttt{per\_class\_pooled.csv}, \texttt{table4\_main.csv}.}")
    return table(cap, "tab:vvconf", "|" + PL % "2.6cm" + "|" + PC % "1.0cm" + "|" + PC % "1.55cm"
                 + "|" + PC % "1.9cm" + "|C|C|C|C|C|C|", body, font=r"\small")


def ablation():
    ab = rows("ablation_table.csv")
    excl = json.loads((CAN / "ablation_excluded_columns.json").read_text())
    lab = {"full": "full", "family": "partial", "family_strict": "strict"}
    mlab = {"logreg": "Logistic regression", "xgboost": "XGBoost", "lstm": "LSTM"}
    body = [r"\textbf{Index} & \textbf{Inputs} & \textbf{Series removed} & \textbf{Model} & "
            r"\textbf{Macro-F1} & \textbf{Difference from persistence (95\% CI)} \\ \hline"]
    for i in IDX:
        first = True
        for mode in ("full", "family", "family_strict"):
            for r in [x for x in ab if x["target"] == i and x["mode"] == mode]:
                ncol = len(excl.get(f"{i}|{mode}", [])) if mode != "full" else 0
                body.append(f"{T[i] if first else ''} & {lab[mode]} & {ncol} & "
                            f"{mlab[r['method']]} & {fl(r['macro_f1_mean']):.3f} ± "
                            f"{fl(r['macro_f1_sd']):.3f} & {fl(r['diff_vs_persistence']):+.3f} "
                            f"({fl(r['ci_low']):+.3f}, {fl(r['ci_high']):+.3f})" + r" \\ \cline{2-6}")
                first = False
        body[-1] = body[-1].replace(r"\cline{2-6}", r"\hline")
    cap = (r"\rev{Feature-family ablation. Every model is retrained from scratch on the reduced "
           r"inputs with the same seeds and settings and evaluated on the same 2014 test rows as "
           r"Table~\ref{tab:main}. \emph{Partial}: the click counts of the activity types that "
           r"define the label are removed, together with the label's own lagged index and its "
           r"availability flag. \emph{Strict}: in addition, every other lagged index and flag and "
           r"every volume or breadth aggregate (which also count those clicks) are removed. "
           r"Series removed: number of weekly series dropped; each series enters the model as "
           r"several summaries (last week, 8-week mean, change, running mean), all of which are "
           r"removed (lists in \texttt{ablation\_excluded\_columns.json}). Difference from persistence: "
           r"learner-clustered paired bootstrap, 2,000 resamples. Inputs are always from weeks "
           r"up to $t$; no future observation enters any condition.}")
    return table(cap, "tab:ablation", "|" + PL % "2.6cm" + "|" + PC % "1.2cm" + "|" + PC % "1.6cm"
                 + "|" + PL % "2.9cm" + "|" + PC % "2.3cm" + "|C|", body)


def blocks():
    b = rows("block_scores_seed_avg.csv")
    cols = [("persistence", "Persist."), ("logreg", "LogReg"), ("xgboost", "XGBoost"),
            ("lstm", "LSTM"), ("transformer", "Transf.")]
    body = [r"\textbf{Index} & \textbf{Presentation} & " +
            " & ".join(r"\textbf{" + c + "}" for _, c in cols) + r" \\ \hline"]
    for i in IDX:
        rr = [r for r in b if r["target"] == i]
        for k, r in enumerate(rr):
            v = [fl(r[m]) for m, _ in cols]
            best = max(v)
            cells = [(r"\textbf{%.3f}" % x) if x == best else "%.3f" % x for x in v]
            body.append(f"{T[i] if k == 0 else ''} & {r['block']} & " + " & ".join(cells)
                        + (r" \\ \cline{2-7}" if k < len(rr) - 1 else r" \\ \hline"))
    cap = (r"\rev{Macro-F1 per test presentation (module-year-semester), mean over 5 seeds; "
           r"the units of the block-level Wilcoxon tests of Section~\ref{sec:forecast}. Best per "
           r"row in bold. Source: \texttt{block\_scores\_seed\_avg.csv}.}")
    return table(cap, "tab:blocks", "|" + PL % "2.6cm" + "|" + PC % "2.0cm" + "|C|C|C|C|C|", body)


def shap_table():
    G = [("dimension_activity_types", "Dimension's own activity types"),
         ("assessment_timing", "Assessment timing"), ("own_lagged_index", "Own lagged index"),
         ("other_activity_types", "Other activity types"), ("course_position", "Course position"),
         ("static_covariates", "Static covariates"), ("volume_breadth", "Volume and breadth"),
         ("other_lagged_indices", "Other lagged indices")]
    sh = {i: {r["group"]: fl(r["share_allclass"]) for r in rows(f"shap/shap_groups_{i}.csv")}
          for i in IDX}
    body = [r"\textbf{Feature group} & " + " & ".join(r"\textbf{" + T[i] + "}" for i in IDX)
            + r" \\ \hline"]
    for g, lab in G:
        cells = []
        for i in IDX:
            v = f"{100 * sh[i][g]:.1f}\\%"
            cells.append(r"\textbf{" + v + "}" if sh[i][g] == max(sh[i].values()) else v)
        body.append(lab + " & " + " & ".join(cells) + r" \\ \hline")
    cal = [100 * (sh[i]["assessment_timing"] + sh[i]["course_position"]) for i in IDX]
    body.append(r"\emph{Calendar (assessment timing + course position)} & " +
                " & ".join(f"{c:.1f}\\%" for c in cal) + r" \\ \hline")
    cap = (r"Share of total mean \textbar{}\(SHAP\)\textbar{} attribution by feature group, "
           r"gradient-boosted model. Theory predicts that the dimension's own activity types "
           r"should dominate if the indicators capture genuine learner preferences. \rev{Recomputed "
           r"after the corrections of Section~\ref{sec:cohort}: exact path-dependent TreeSHAP on "
           r"20,000 test instances per index, absolute values averaged over instances and all three "
           r"classes. Largest group per column in bold. Source: "
           r"\texttt{canonical/shap/shap\_groups\_*.csv}.}")
    return table(cap, "tab:shap", "|" + PL % "5.2cm" + "|C|C|C|", body, red_body=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    m, mm = main_tables()
    (OUT / "canon_main.tex").write_text(m)
    (OUT / "canon_mainmetrics.tex").write_text(mm)
    (OUT / "canon_vvconf.tex").write_text(vvconf())
    (OUT / "canon_ablation.tex").write_text(ablation())
    (OUT / "canon_blocks.tex").write_text(blocks())
    (OUT / "canon_shap.tex").write_text(shap_table())
    for n in ("canon_main", "canon_mainmetrics", "canon_vvconf", "canon_ablation", "canon_blocks", "canon_shap"):
        print("wrote", OUT / f"{n}.tex")
