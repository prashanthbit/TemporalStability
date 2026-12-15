"""Write the LaTeX tables of the revised manuscript (IJIES revision 1) from the result files.

Every number in these tables is read from code/results/revision1/*.csv; nothing is typed by
hand. Output: code/results/revision1/tex/<name>.tex, pasted unchanged into the manuscript.

Run from code/:  python3 -I revision1/tex_tables.py
"""
import csv
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results" / "revision1"
OUT = R / "tex"
IDX = ["active_reflective", "sensing_intuitive", "sequential_global"]
TEXIDX = {i: i.replace("_", r"\_") for i in IDX}


def rows(name):
    with open(R / name) as f:
        return list(csv.DictReader(f))


def f3(x):
    return f"{float(x):.3f}"


def pct(x):
    return f"{100 * float(x):.1f}"


PC = r">{\centering\arraybackslash}p{%s}"
PL = r">{\raggedright\arraybackslash}p{%s}"


def wrap(caption, label, colspec, body):
    return "\n".join([
        r"\begin{table*}[htbp]", r"\centering",
        r"\caption{\rev{" + caption + "}}", r"\label{" + label + "}",
        r"\begin{revblock}", r"\begin{tabularx}{\textwidth}{" + colspec + "}", r"\hline",
        *body, r"\end{tabularx}", r"\end{revblock}", r"\end{table*}", ""])


def stability_adjusted():
    a = {(r["index"], r["scope"], r["support_stratum"], r["series"]): r
         for r in rows("A_stability_adjusted.csv")}
    c = {(r["index"], r["scope"], r["pair_support_stratum"]): r
         for r in rows("A_change_rates.csv")}
    scope = {"active_reflective": "all_modules", "sensing_intuitive": "canonical",
             "sequential_global": "all_modules"}
    body = [r"\textbf{Index} & \textbf{Pole clicks in the week} & \textbf{Within-learner share, raw} "
            r"& \textbf{Within-learner share, schedule-adjusted} & \textbf{Class change, raw (\%)} "
            r"& \textbf{Class change, schedule-adjusted (\%)} \\ \hline"]
    for i in IDX:
        for s, lab in [("all", "all"), ("1-4", "1--4"), ("5-19", "5--19"),
                       ("20-49", "20--49"), ("50+", "$\\geq$50")]:
            x, xa = a[(i, scope[i], s, "raw")], a[(i, scope[i], s, "adjusted_mpw_fe")]
            y = c[(i, scope[i], s)]
            body.append(f"{TEXIDX[i] if s == 'all' else ''} & {lab} & "
                        f"{f3(x['share_within'])} & {f3(xa['share_within'])} & "
                        f"{pct(y['change_rate_raw'])} & "
                        f"{pct(y['change_rate_adjusted_residual_tertiles'])} \\\\ "
                        + (r"\hline" if s == "50+" else r"\cline{2-6}"))
    ref = ", ".join(f"{pct(c[(i, scope[i], 'all')]['schedule_ref_modal_class_change'])}\\%"
                    for i in IDX)
    cap = ("Weekly instability after removing the course schedule and by event support. "
           "Schedule adjustment subtracts the module $\\times$ presentation $\\times$ week mean "
           "of the index; residuals are re-cut at their training tertiles. For the change "
           "rate, a week pair is assigned to the stratum of its smaller week. A schedule-only "
           "reference, in which every learner takes the most common class of the module-week, "
           f"changes class in {ref} of week pairs. sensing\\_intuitive on DDD, FFF and GGG; the "
           "other indices on all seven modules. Source: \\texttt{A\\_stability\\_adjusted.csv}, "
           "\\texttt{A\\_change\\_rates.csv}.")
    return wrap(cap, "tab:stabadj", "|" + PL % "2.9cm" + "|C|C|C|C|C|", body)


def ladder():
    s = rows("B_design_ladder_summary.csv")
    get = {(r["target"], r["target_type"], r["split"], r["features"], r["method"]): r
           for r in s if r["eval_rows"] == "all_test"}
    cells = [("contemp", "random", "full"), ("contemp", "temporal", "full"),
             ("contemp", "random", "strict"), ("contemp", "temporal", "strict"),
             ("next", "random", "full"), ("next", "temporal", "full"),
             ("next", "random", "strict"), ("next", "temporal", "strict")]
    lab = {"contemp": "same week", "next": "next week", "random": "random",
           "temporal": "temporal", "full": "full", "strict": "strict"}
    body = [r"\multirow{2}{*}{\textbf{Label}} & \multirow{2}{*}{\textbf{Split}} & "
            r"\multirow{2}{*}{\textbf{Inputs}} & "
            + " & ".join(r"\multicolumn{2}{c|}{\textbf{" + TEXIDX[i] + "}}" for i in IDX)
            + r" \\ \cline{4-9}",
            " & & & " + " & ".join(["Acc", "Macro-F1"] * 3) + r" \\ \hline"]
    for t, sp, fe in cells:
        vals = []
        for i in IDX:
            r = get[(i, t, sp, fe, "xgboost")]
            vals += [f3(r["accuracy_mean"]), f3(r["macro_f1_mean"])]
        body.append(f"{lab[t]} & {lab[sp]} & {lab[fe]} & " + " & ".join(vals) + r" \\ \hline")
    for t, sp in [("contemp", "random"), ("contemp", "temporal"), ("next", "random"),
                  ("next", "temporal")]:
        vals = []
        for i in IDX:
            r = get[(i, t, sp, "full", "persistence")]
            vals += [f3(r["accuracy_mean"]), f3(r["macro_f1_mean"])]
        body.append(f"{lab[t]} & {lab[sp]} & persistence & " + " & ".join(vals) + r" \\ \hline")
    n = {}
    for f in ("B_design_ladder_log.json", "B_design_ladder_log_sequential_global.json"):
        import json
        p = R / f
        if p.exists():
            d = json.load(open(p))
            for k, v in (d.get("risk_set_n") or {}).items():
                n[k] = v
    cap = ("One-factor-at-a-time design ladder (XGBoost, 3 seeds; sd $\\leq$ 0.005). The data "
           "(learner-weeks in which both the week-$t$ and the week-$t+1$ class are defined) and "
           "the label rule (the training cut points) are the same in every row; one factor "
           "changes at a time. \\emph{Same week}: the label is the class of week $t$ and the "
           "inputs include week $t$; \\emph{next week}: the label is the class of week $t+1$. "
           "\\emph{Temporal}: train 2013, test 2014 (the paper's protocol). \\emph{Random}: instances drawn at random from both years (64/16/20), so a learner "
           "appears on both sides. \\emph{Strict}: the label's own activity types, all lagged "
           "indices and all aggregates that contain them are removed. Persistence repeats the "
           "previous week's class. Source: \\texttt{B\\_design\\_ladder\\_summary.csv}.")
    P = r">{\centering\arraybackslash}p{%s}"
    return wrap(cap, "tab:ladder", "|" + P % "1.2cm" + "|" + P % "1.4cm" + "|" + P % "1.9cm"
                + "|C|C|C|C|C|C|", body)


def baselines():
    s = {(r["target"], r["method"]): r for r in rows("C_baselines_summary.csv")}
    meths = [("majority", "Majority class"), ("persistence", "Persistence"),
             ("course_week", "Course-week modal class"),
             ("markov_phase", "Markov: current class $\\times$ course phase"),
             ("calendar_only", "Calendar only (position and assessment schedule)"),
             ("calendar_plus_subm", "Calendar + own submissions"),
             ("history_only", "History only (own lagged index)"),
             ("logreg_fixed", "Logistic regression (corrected features)"),
             ("xgboost_fixed", "XGBoost (corrected features)")]
    body = [r"\textbf{Reference model} & "
            + " & ".join(r"\textbf{" + TEXIDX[i] + "}" for i in IDX) + r" \\ \hline"]
    for m, lab in meths:
        body.append(lab + " & " + " & ".join(
            f"{f3(s[(i, m)]['macro_f1_mean'])} / {f3(s[(i, m)]['balanced_acc_mean'])}"
            for i in IDX) + r" \\ \hline")
    cap = ("Transparent reference models on the main protocol (train 2013, test 2014): "
           "macro-F1 / balanced accuracy. All are fitted on 2013 rows only. The course-week "
           "model predicts the most common week-$t+1$ class of the module-week; the Markov "
           "model the most likely next class given the current class (or `undefined') and the "
           "third of the course; the calendar, submission and history models are XGBoost with "
           "the paper's settings on the named inputs only (3 seeds). Source: "
           "\\texttt{C\\_baselines\\_summary.csv}.")
    return wrap(cap, "tab:baselines", "|L|C|C|C|", body)


def outcomes():
    a = rows("D_decision_point_auc.csv")
    d = rows("D_decision_point_delta_auc.csv")
    A = {(r["decision_week"], r["cohort"], r["outcome_coding"], r["model"]): r for r in a}
    body = [r"\textbf{Decision week} & \textbf{Model} & \textbf{Test AUC} & "
            r"\textbf{Test Brier} & \textbf{McFadden $R^2$ (test)} & "
            r"\textbf{$\Delta$AUC (95\% CI)} \\ \hline"]
    lab = {"base": "Base", "base_idx": "Base + indicator trajectories",
           "base_clicktraj": "Base + click trajectory",
           "base_clicktraj_idx": "Base + click trajectory + indicators"}
    ref = {"base_idx": "base", "base_clicktraj": "base", "base_clicktraj_idx": "base_clicktraj"}
    D = {}
    for r in d:
        if r["cohort"] == "decision_point" and r["outcome_coding"] == "state_withdrawn_as_fail":
            D[(r["decision_week"], r["model"], r["reference"])] = r
    for w in ("8", "16"):
        for m in ("base", "base_idx", "base_clicktraj", "base_clicktraj_idx"):
            r = A[(w, "decision_point", "state_withdrawn_as_fail", m)]
            if m in ref:
                x = D[(w, m, ref[m])]
                dl = (f"{float(x['delta_auc']):+.4f} ({float(x['boot_ci_low']):+.4f}, "
                      f"{float(x['boot_ci_high']):+.4f})").replace("-0.0000 (", "0.0000 (")
            else:
                dl = "--"
            body.append(f"{w if m == 'base' else ''} & {lab[m]} & {float(r['test_auc']):.3f} & "
                        f"{float(r['test_brier']):.4f} & {float(r['mcfadden_r2_test']):.3f} & "
                        f"{dl} \\\\ " + (r"\hline" if m == "base_clicktraj_idx" else r"\cline{2-6}"))
    cap = ("Out-of-sample value of the indicators for predicting success (pass or distinction "
           "against fail or withdrawn) at a fixed decision point. Inputs use weeks before the "
           "decision week only; models are fitted on 2013 and evaluated on 2014. Base: module and "
           "presentation dummies, log clicks, active weeks and assessment submissions to date. "
           "Indicator trajectories: mean, last value and slope of each of the three indices with a "
           "never-defined flag; click trajectory: the same three summaries of weekly log clicks. "
           "$\\Delta$AUC is against the row's reference (base, or base + click trajectory for the "
           "last row) with a learner-clustered bootstrap interval (2,000 resamples). Source: "
           "\\texttt{D\\_decision\\_point\\_auc.csv}, \\texttt{D\\_decision\\_point\\_delta\\_auc.csv}.")
    return wrap(cap, "tab:outcomes", "|" + PC % "1.3cm" + "|" + PL % "4.6cm" + "|C|C|C|"
                + PC % "3.8cm" + "|", body)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn in [("stability_adjusted", stability_adjusted), ("ladder", ladder),
                     ("baselines", baselines), ("outcomes", outcomes)]:
        (OUT / f"{name}.tex").write_text(fn())
        print("wrote", OUT / f"{name}.tex")
