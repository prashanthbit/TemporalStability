"""Second-platform replication, step 3: forecast the session-(t+1) indicator class from
sessions <= t on EPM, under the same protocol logic as the OULAD experiment.

Protocol
  * instance     = (student, t) for t = 1..5 with a defined index at t+1 and at least two
                   observed sessions <= t.
  * inputs       = sessions <= t only (last session, cumulative mean over <= t, the
                   session-to-session delta of the indices, and t itself). Nothing from
                   session t+1 enters any input.
  * labels       = 3-class discretisation of the index at t+1 at the 1/3 and 2/3
                   empirical quantiles OF THE TRAINING FOLD ONLY.
  * split        = 5-fold cross-validation GROUPED BY STUDENT (a student is never in both
                   the training and the test fold), repeated over 3 seeds.
  * methods      = majority, persistence, multinomial logistic regression, gradient
                   boosting (sklearn HistGradientBoostingClassifier).
  * uncertainty  = mean +- sd over the 3 seeds, plus a student-clustered bootstrap 95% CI
                   on the pooled out-of-fold predictions.
  * nulls        = two label permutations. "within_learner" shuffles a learner's own
                   session-(t+1) labels among their own instances: it destroys the
                   temporal ORDER but keeps each learner's marginal distribution, so a
                   model that only knows "what this learner usually does" still scores.
                   "global" shuffles labels across all learners inside each side of the
                   split: every method must fall to chance.

NO SEQUENCE MODEL IS FITTED. With 115 students, six sessions and at most 5 forecastable
transitions per student there are fewer than 600 instances; the OULAD LSTM was fitted on
143,820. A recurrent model here would have more parameters than training rows and its
score would be an artefact of the fold split, not a measurement.

Run:  python epm_forecast.py
Out:  results/epm_forecast.csv, results/epm_forecast_permutation_importance.csv,
      results/epm_forecast_summary.json
"""
import json

import numpy as np
import pandas as pd

# numpy 2.x raises spurious FP flags from the BLAS matmul kernel on this machine even when
# inputs and outputs are finite (documented in code/README.md, stage 4); silence them so
# the permutation-null runs are readable.
np.seterr(all="ignore")

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score

from config import PROC_DIR, RESULTS_DIR, SEED

DIMS = ["active_reflective", "sensing_intuitive", "sequential_global"]
KINDS = ["count", "time"]
N_FOLDS = 5
N_SEEDS = 3
N_BOOT = 2000
MIN_HISTORY = 2          # at least two observed sessions <= t


def _feature_frame():
    d = pd.read_parquet(PROC_DIR / "epm_session_indices.parquet").sort_values(
        ["student_id", "session"]).reset_index(drop=True)
    idx_cols = [f"idx_{k}_{dim}" for k in KINDS for dim in DIMS]
    fam_cols = [c for c in d.columns if c.startswith(("n_", "s_"))
                and c not in ("n_events", "n_exercises")]
    vol_cols = ["n_events", "total_s", "n_exercises", "mouse_click_left",
                "mouse_click_right", "mouse_wheel", "mouse_movement", "keystroke",
                "median_event_s", "p90_event_s"]
    for c in fam_cols + vol_cols:
        d[c] = np.log1p(d[c].astype(float))
    return d, idx_cols, fam_cols, vol_cols


def build_instances(target_col):
    d, idx_cols, fam_cols, vol_cols = _feature_frame()
    base = idx_cols + fam_cols + vol_cols
    rows = []
    for sid, g in d.groupby("student_id"):
        g = g.sort_values("session")
        for i in range(len(g)):
            t = int(g.session.iloc[i])
            nxt = g[g.session == t + 1]
            if i + 1 < MIN_HISTORY or nxt.empty or pd.isna(nxt[target_col].iloc[0]):
                continue
            hist = g.iloc[:i + 1]
            f = {f"last__{c}": float(hist[c].iloc[-1]) for c in base}
            f.update({f"cummean__{c}": float(hist[c].mean()) for c in base})
            f.update({f"delta__{c}": float(hist[c].iloc[-1] - hist[c].iloc[-2])
                      for c in idx_cols})
            f.update(student_id=sid, t=t, n_hist=i + 1,
                     y_raw=float(nxt[target_col].iloc[0]),
                     cur_raw=float(hist[target_col].iloc[-1]))
            rows.append(f)
    return pd.DataFrame(rows)


def _cut(v, cuts):
    if len(set(np.round(cuts, 10))) < 2:
        return np.where(np.isnan(v), np.nan, np.where(v < 0, 0.0,
                                                      np.where(v == 0, 1.0, 2.0)))
    return np.digitize(v, cuts).astype(float)


def _folds(students, seed):
    rng = np.random.default_rng(seed)
    s = rng.permutation(np.asarray(students))
    return {st: i % N_FOLDS for i, st in enumerate(s)}


def run_target(kind, dim, permute=None):
    col = f"idx_{kind}_{dim}"
    inst = build_instances(col)
    feats = [c for c in inst.columns
             if c.startswith(("last__", "cummean__", "delta__"))] + ["t"]
    res, oof = [], []
    for si, seed in enumerate([SEED + i for i in range(N_SEEDS)]):
        fold_of = _folds(inst.student_id.unique(), seed)
        fold = inst.student_id.map(fold_of).to_numpy()
        preds = {m: np.full(len(inst), np.nan) for m in
                 ["majority", "persistence", "logreg", "gbm"]}
        ytrue = np.full(len(inst), np.nan)
        for f in range(N_FOLDS):
            tr, te = fold != f, fold == f
            cuts = np.quantile(inst.loc[tr, "y_raw"], [1 / 3, 2 / 3]).tolist()
            y = _cut(inst.y_raw.to_numpy(), cuts)
            p_cur = _cut(inst.cur_raw.to_numpy(), cuts)
            if permute:
                rng = np.random.default_rng(seed * 1000 + f)
                y = y.copy()
                if permute == "within_learner":
                    for sid in inst.student_id.unique():
                        m = (inst.student_id == sid).to_numpy()
                        y[m] = rng.permutation(y[m])
                else:                      # "global": destroys learner identity too
                    y[tr] = rng.permutation(y[tr])
                    y[te] = rng.permutation(y[te])
            ytrue[te] = y[te]
            X = inst[feats].to_numpy(float)
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd < 1e-9] = 1.0
            Xz = np.nan_to_num((X - mu) / sd)
            maj = int(np.bincount(y[tr].astype(int), minlength=3).argmax())
            preds["majority"][te] = maj
            preds["persistence"][te] = np.where(np.isnan(p_cur[te]), maj, p_cur[te])
            preds["logreg"][te] = LogisticRegression(
                max_iter=2000, C=1.0, random_state=seed).fit(
                Xz[tr], y[tr]).predict(Xz[te])
            preds["gbm"][te] = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.08, max_depth=3,
                l2_regularization=1.0, random_state=seed).fit(
                X[tr], y[tr]).predict(X[te])
        for m, p in preds.items():
            res.append(dict(dataset="EPM", construction=kind, index=dim,
                            permute=permute or "none", method=m, seed=seed,
                            n_instances=len(inst),
                            n_students=int(inst.student_id.nunique()),
                            macro_f1=float(f1_score(ytrue, p, average="macro",
                                                    zero_division=0)),
                            accuracy=float((ytrue == p).mean()),
                            kappa=float(cohen_kappa_score(ytrue, p))))
            if si == 0:
                oof.append(pd.DataFrame(dict(student_id=inst.student_id, method=m,
                                             y=ytrue, p=p)))
    return pd.DataFrame(res), pd.concat(oof, ignore_index=True), inst, feats


def bootstrap_ci(oof, n_boot=N_BOOT, seed=SEED):
    """Student-clustered bootstrap 95% CI of macro-F1 (seed-0 out-of-fold predictions)."""
    rng = np.random.default_rng(seed)
    students = oof.student_id.unique()
    pos = {s: np.where(oof.student_id.to_numpy() == s)[0] for s in students}
    y_all = oof.y.to_numpy()
    p_all = oof.p.to_numpy()
    meth = oof.method.to_numpy()
    out = []
    picks = [np.concatenate([pos[s] for s in rng.choice(students, len(students),
                                                        replace=True)])
             for _ in range(n_boot)]
    for m in np.unique(meth):
        mm = meth == m
        keep = np.zeros(len(oof), bool)
        keep[mm] = True
        v = []
        for sel in picks:
            sel = sel[keep[sel]]
            v.append(f1_score(y_all[sel], p_all[sel], average="macro", zero_division=0))
        v = np.asarray(v)
        out.append(dict(method=m, boot_mean=float(v.mean()),
                        ci_low=float(np.quantile(v, 0.025)),
                        ci_high=float(np.quantile(v, 0.975))))
    return pd.DataFrame(out)


GROUPS = [
    ("session_position", lambda c: c == "t"),
    ("own_lagged_index", None),           # filled per target
    ("other_lagged_indices", None),
    ("activity_family_counts", lambda c: "__n_" in c),
    ("activity_family_seconds", lambda c: "__s_" in c),
    ("volume_and_input_device", lambda c: any(
        k in c for k in ["n_events", "total_s", "n_exercises", "mouse", "keystroke",
                         "median_event_s", "p90_event_s"])),
]


def permutation_importance_grouped(inst, feats, kind, dim, seed=SEED):
    """Out-of-fold permutation importance of the gradient-boosting model, aggregated into
    feature groups. Answers: is the model using dimension-specific behaviour, or session
    position and generic task structure?"""
    from sklearn.inspection import permutation_importance
    fold_of = _folds(inst.student_id.unique(), seed)
    fold = inst.student_id.map(fold_of).to_numpy()
    X = inst[feats].to_numpy(float)
    imp = np.zeros(len(feats))
    for f in range(N_FOLDS):
        tr, te = fold != f, fold == f
        cuts = np.quantile(inst.loc[tr, "y_raw"], [1 / 3, 2 / 3]).tolist()
        y = _cut(inst.y_raw.to_numpy(), cuts)
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=3,
                                           l2_regularization=1.0,
                                           random_state=seed).fit(X[tr], y[tr])
        r = permutation_importance(m, X[te], y[te], n_repeats=10, random_state=seed,
                                   scoring="f1_macro", n_jobs=-1)
        imp += r.importances_mean * te.sum()
    imp /= len(inst)
    own = f"idx_{kind}_{dim}"
    rows = []
    for name, fn in GROUPS:
        if name == "own_lagged_index":
            sel = [c.endswith(own) for c in feats]
        elif name == "other_lagged_indices":
            sel = [("idx_count_" in c or "idx_time_" in c) and not c.endswith(own)
                   for c in feats]
        else:
            sel = [fn(c) and not ("idx_count_" in c or "idx_time_" in c) for c in feats]
        rows.append(dict(construction=kind, index=dim, group=name,
                         n_features=int(sum(sel)),
                         importance=float(np.asarray(imp)[np.asarray(sel)].sum())))
    df = pd.DataFrame(rows)
    tot = df.importance.clip(lower=0).sum()
    df["share_of_positive_importance"] = df.importance.clip(lower=0) / max(tot, 1e-12)
    top = pd.DataFrame(dict(feature=feats, importance=imp)).sort_values(
        "importance", ascending=False).head(10)
    return df, top


def main():
    all_res, all_ci, all_imp, tops = [], [], [], []
    for kind in KINDS:
        for dim in DIMS:
            res, oof, inst, feats = run_target(kind, dim)
            all_res.append(res)
            ci = bootstrap_ci(oof)
            ci.insert(0, "index", dim)
            ci.insert(0, "construction", kind)
            all_ci.append(ci)
            imp, top = permutation_importance_grouped(inst, feats, kind, dim)
            all_imp.append(imp)
            top = top.assign(construction=kind, index=dim)
            tops.append(top)
            for null in ["within_learner", "global"]:
                nullres, _, _, _ = run_target(kind, dim, permute=null)
                all_res.append(nullres)
            print(f"--- {kind}/{dim}  n={len(inst)}")
            print(res.groupby("method").macro_f1.agg(["mean", "std"]).to_string())

    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(RESULTS_DIR / "epm_forecast.csv", index=False)
    ci = pd.concat(all_ci, ignore_index=True)
    ci.to_csv(RESULTS_DIR / "epm_forecast_bootstrap_ci.csv", index=False)
    imp = pd.concat(all_imp, ignore_index=True)
    imp.to_csv(RESULTS_DIR / "epm_forecast_permutation_importance.csv", index=False)
    pd.concat(tops, ignore_index=True).to_csv(
        RESULTS_DIR / "epm_forecast_top_features.csv", index=False)

    agg = (res[res.permute == "none"].groupby(["construction", "index", "method"])
           .macro_f1.agg(["mean", "std"]).reset_index())
    summary = dict(
        n_folds=N_FOLDS, n_seeds=N_SEEDS, n_bootstrap=N_BOOT, seed=SEED,
        no_sequence_model=("115 students x <= 5 forecastable transitions gives < 600 "
                           "instances; the OULAD LSTM was fitted on 143,820. A recurrent "
                           "model here would have more parameters than rows."),
        macro_f1=agg.to_dict("records"))
    with open(RESULTS_DIR / "epm_forecast_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
