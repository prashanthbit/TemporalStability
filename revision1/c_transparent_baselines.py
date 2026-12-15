"""Analysis C: transparent baselines on the MAIN protocol
(load_task(target, "full"): train 2013, test 2014, six shared modules, grouped by learner;
sensing_intuitive on DDD/FFF/GGG), per-presentation effects and a Holm-adjusted family of
model-vs-persistence tests.

New baselines (fitted on 2013 rows only = paper train + val split; never on 2014):
  course_week          modal week-(t+1) class per module x week-of-course (the target
                       week, which is known in advance); fallback module mode, then global
  course_week_term     same, per module x presentation term (B/J) x week
  markov_phase         first-order transition model P(class_t+1 | class_t, phase),
                       class_t in {0,1,2,undefined}, phase = thirds of the presentation
                       (floor(3 t / n_weeks_grid)); argmax prediction
  markov_phase_module  same, additionally conditioned on module
  calendar_only        XGBoost (paper settings) on course position (t_norm, week_norm
                       aggregates) + scheduled-assessment counts due in weeks <= t (n_due_*
                       aggregates) + module and presentation-term dummies
  calendar_only_lead   calendar_only + the assessments due in week t+1 (the published
                       schedule is known in advance; this is NOT learner behaviour)
  calendar_plus_subm   calendar_only + the learner's own submission features (n_sub_*,
                       days_early_*, submitted_this_week aggregates) = the paper's
                       "assessment timing" + "course position" SHAP groups
  history_only         XGBoost on the target's own lagged index only: idx and has-flag at
                       each of the 8 window weeks + their cumulative means (18 features)
XGBoost variants: 3 seeds (20260928-30). Paper models (majority, persistence, logreg, rf,
xgboost, 4 clustering pipelines, lstm, transformer) are scored from their saved test
predictions (5 seeds) - nothing is retrained.

Tests (family = every model vs persistence, 3 indices):
  * exact Wilcoxon signed-rank over module x presentation blocks, macro-F1 averaged over
    seeds within block (zero differences dropped, scipy zero_method="wilcox"); Holm over
    the whole family;
  * learner-clustered bootstrap (2,000 resamples of 2014 learners, paired, macro-F1
    recomputed from summed confusion counts, averaged over seeds), two-sided bootstrap p =
    2 min(share d<=0, share d>=0) floored at 1/2000; Holm over the whole family.

  xgboost_fixed        the paper's XGBoost refitted on the FIXED features (3 seeds)
  logreg_fixed         the paper's logistic regression refitted on the FIXED features
Feature fixes (version 1.1.0): delta__week_norm dropped; z-scoring in float64
with training-constant columns zeroed. Paper models scored from saved predictions used
the ORIGINAL features (GGG 2014 rows saw z-scores up to ~870 on stat__n_weeks_grid).
No model is selected as "best": every model is tested against persistence and the whole
family is Holm-adjusted, so no test-set selection enters the tests.

Run:  .venv/bin/python revision1/c_transparent_baselines.py      (about 10 min)
Out:  results/revision1/C_baselines_runs.csv        per method x seed, overall test metrics
      results/revision1/C_baselines_summary.csv     mean +- sd over seeds
      results/revision1/C_block_scores.csv          per method x seed x block
      results/revision1/C_block_diff_vs_persistence.csv  seed-averaged per-block diffs
      results/revision1/C_tests_vs_persistence_holm.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from sklearn.linear_model import LogisticRegression

from common import (INDICES3, OUT, PRED_DIR, PROC_DIR, SEED, SEEDS, SEEDS3, all_metrics,
                    block_scores, fix_task, standardise_with, xgb_fit_predict)
from dataset import load_task
from significance import learner_confusions, macro_f1_from_counts

PAPER_METHODS = ["majority", "persistence", "logreg", "rf", "xgboost", "kmeans_svm",
                 "fcm_svm", "spectral_svm", "dpc_svm", "lstm", "transformer"]
N_BOOT = 2000
PRED_OUT = OUT / "preds"
PRED_OUT.mkdir(exist_ok=True)


def cols(names, prefixes, base):
    return [i for i, n in enumerate(names) if any(n == f"{p}__{b}" for p in prefixes
                                                     for b in base)]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    runs, blocks_out, preds_all = [], [], {}
    sp = pd.read_parquet(PROC_DIR / "model_student_presentations.parquet")
    z = np.load(PROC_DIR / "model_weekly_features.npz", allow_pickle=True)
    W, wnames = z["W"], list(z["week_features"])
    for target in INDICES3:
        tk = fix_task(load_task(target, mode="full"))
        rows = tk["rows"]
        y = tk["y"]
        s = tk["split"]
        tr, va, te = s == "train", s == "val", s == "test"
        tk["Xt"] = standardise_with(tk, tr)      # fixed z-scoring (float64, constants -> 0)
        y13 = tr | va
        blk = (rows.code_module + "-" + rows.code_presentation).to_numpy()
        preds = {}

        # ---------------- paper models from saved predictions
        for m in PAPER_METHODS:
            pr = {sd: np.load(PRED_DIR / f"{target}__full__{m}__{sd}.npy") for sd in SEEDS
                  if (PRED_DIR / f"{target}__full__{m}__{sd}.npy").exists()}
            if pr:
                preds[m] = pr

        # ---------------- course-week modal class
        gmaj = np.bincount(y[tr], minlength=3).argmax()
        d = rows.assign(y=y, wk=rows.t + 1,
                        term=rows.code_presentation.str[-1])
        def modal(keys):
            tab = (d[y13].groupby(keys).y
                   .agg(lambda v: np.bincount(v, minlength=3).argmax())
                   .rename("p_modal").reset_index())
            return d[keys].merge(tab, on=keys, how="left").p_modal.to_numpy()
        mod_mode = d.code_module.map(
            d[y13].groupby("code_module").y.agg(lambda v: np.bincount(v, minlength=3).argmax()))
        for name, keys in [("course_week", ["code_module", "wk"]),
                           ("course_week_term", ["code_module", "term", "wk"])]:
            p = pd.Series(np.asarray(modal(keys), float), index=d.index)
            p = p.fillna(mod_mode).fillna(gmaj).to_numpy().astype(int)
            preds[name] = {0: p[te]}

        # ---------------- Markov: class_t x phase (x module)
        nweeks = sp.set_index("sp_index").n_weeks_grid.reindex(rows.sp_index).to_numpy()
        phase = np.minimum(2, np.floor(3 * rows.t.to_numpy() / nweeks)).astype(int)
        cur = np.where(np.isnan(tk["persist"]), 3, tk["persist"]).astype(int)
        for name, extra in [("markov_phase", None), ("markov_phase_module", "code_module")]:
            key = pd.Series(cur.astype(str)) + "|" + pd.Series(phase.astype(str))
            if extra:
                key = key + "|" + rows[extra].astype(str)
            tab = pd.DataFrame({"k": key[y13].to_numpy(), "y": y[y13]}).groupby("k").y.agg(
                lambda v: np.bincount(v, minlength=3).argmax())
            p = key.map(tab).fillna(gmaj).to_numpy().astype(int)
            preds[name] = {0: p[te]}

        # ---------------- XGBoost feature-subset baselines
        names = tk["tab_names"]
        agg = ["last", "mean8", "delta", "cummean"]
        cal = (cols(names, agg, ["week_norm", "n_due_TMA", "n_due_CMA", "n_due_Exam"]) +
               [names.index("t_norm")] +
               [i for i, n in enumerate(names)
                if n.startswith("stat__code_module_") or n.startswith("stat__presentation_term_")])
        subm = cols(names, agg, ["n_sub_TMA", "n_sub_CMA", "n_sub_Exam", "days_early_TMA",
                                 "days_early_CMA", "submitted_this_week"])
        i_due = [wnames.index(c) for c in ["n_due_TMA", "n_due_CMA", "n_due_Exam"]]
        nxt_wk = np.minimum(rows.t.to_numpy() + 1, W.shape[1] - 1)
        lead = W[rows.sp_index.to_numpy(), nxt_wk][:, i_due]
        seqn = tk["seq_names"]
        own = [seqn.index(f"idx_{target}"), seqn.index(f"has_{target}")]
        hist = np.hstack([tk["Xs"][:, :, own].reshape(len(y), -1),   # raw, not z-scored
                          tk["Xt"][:, cols(names, ["cummean"], [f"idx_{target}",
                                                                f"has_{target}"])]])
        X = tk["Xt"]
        feats = {"xgboost_fixed": X,
                 "calendar_only": X[:, cal],
                 "calendar_only_lead": np.hstack([X[:, cal], lead]),
                 "calendar_plus_subm": X[:, cal + subm],
                 "history_only": hist}
        for name, F in feats.items():
            preds[name] = {}
            for sd in SEEDS3:
                p, it = xgb_fit_predict(F[tr], y[tr], F[va], y[va], F[te], sd)
                preds[name][sd] = p
                if name == "xgboost_fixed":
                    np.save(PRED_OUT / f"{target}__full_fixed__xgboost__{sd}.npy",
                            p.astype(np.int8))
                print(f"{target} {name} seed={sd} n_feat={F.shape[1]} it={it} "
                      f"macroF1={all_metrics(y[te], p)['macro_f1']:.4f}", flush=True)

        # ---------------- logistic regression on the fixed features (paper settings)
        lr = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1, random_state=SEED).fit(X[tr], y[tr])
        preds["logreg_fixed"] = {SEED: lr.predict(X[te]).astype(int)}
        print(f"{target} logreg_fixed macroF1={all_metrics(y[te], preds['logreg_fixed'][SEED])['macro_f1']:.4f}", flush=True)

        # ---------------- score everything
        yt, bt = y[te], blk[te]
        for m, pr in preds.items():
            for sd, p in pr.items():
                runs.append(dict(target=target, method=m, seed=sd, n_test=int(te.sum()),
                                 source="saved_paper_preds" if m in PAPER_METHODS else
                                 "revision1", **all_metrics(yt, p)))
                for b in block_scores(yt, p, bt):
                    blocks_out.append(dict(target=target, method=m, seed=sd, **b))
        preds_all[target] = (preds, yt, bt, rows[te].id_student.to_numpy())

    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "C_baselines_runs.csv", index=False)
    met = ["accuracy", "balanced_acc", "macro_f1", "kappa"]
    summ = runs.groupby(["target", "method"])[met].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.join(runs.groupby(["target", "method"]).size().rename("n_seeds")).reset_index()
    summ.to_csv(OUT / "C_baselines_summary.csv", index=False)
    bl = pd.DataFrame(blocks_out)
    bl.to_csv(OUT / "C_block_scores.csv", index=False)

    # ---------------- per-block differences vs persistence (seed-averaged)
    bm = bl.groupby(["target", "method", "block"]).macro_f1.mean().unstack("method")
    diff = bm.sub(bm["persistence"], axis=0).drop(columns="persistence")
    diff.columns = [f"diff_{c}" for c in diff.columns]
    out = bm.join(diff).reset_index()
    out.to_csv(OUT / "C_block_diff_vs_persistence.csv", index=False)

    # ---------------- test family: every model vs persistence
    rng = np.random.default_rng(SEED)
    tests = []
    for target, (preds, yt, bt, ids) in preds_all.items():
        learners, gidx = np.unique(ids, return_inverse=True)
        n_g = len(learners)
        Wb = rng.multinomial(n_g, np.full(n_g, 1 / n_g), size=N_BOOT).astype(np.float64)
        boot = {}
        for m, pr in preds.items():
            per = []
            for p in pr.values():
                C = learner_confusions(yt, p, gidx, n_g).astype(np.float64)
                per.append(macro_f1_from_counts((Wb @ C).reshape(N_BOOT, 3, 3)))
            boot[m] = np.mean(per, axis=0)
        sub = bm.loc[target]
        for m in preds:
            if m in ("persistence", "majority"):
                continue
            a, b = sub[m].to_numpy(), sub["persistence"].to_numpy()
            dd = a - b
            nz = int((np.abs(dd) > 1e-12).sum())
            pw = float(wilcoxon(a, b, method="exact").pvalue) if nz >= 1 else np.nan
            dbs = boot[m] - boot["persistence"]
            pb = max(2 * min((dbs <= 0).mean(), (dbs >= 0).mean()), 1 / N_BOOT)
            pooled = runs[(runs.target == target) & (runs.method == m)].macro_f1.mean() - \
                runs[(runs.target == target) & (runs.method == "persistence")].macro_f1.mean()
            tests.append(dict(target=target, model=m, comparator="persistence",
                              source="saved_paper_preds" if m in PAPER_METHODS else "revision1",
                              n_blocks=len(a), n_nonzero_block_diffs=nz,
                              n_blocks_model_better=int((dd > 0).sum()),
                              block_weighted_mean_diff=float(dd.mean()),
                              pooled_diff_macro_f1=float(pooled),
                              wilcoxon_exact_p=pw, min_attainable_p=2 / 2 ** max(nz, 1),
                              bootstrap_mean_diff=float(dbs.mean()),
                              bootstrap_ci_low=float(np.percentile(dbs, 2.5)),
                              bootstrap_ci_high=float(np.percentile(dbs, 97.5)),
                              bootstrap_p_two_sided=float(pb), n_learners=int(n_g)))
    tests = pd.DataFrame(tests)
    tests["wilcoxon_p_holm"] = np.nan
    ok = tests.wilcoxon_exact_p.notna()
    tests.loc[ok, "wilcoxon_p_holm"] = holm(tests.loc[ok, "wilcoxon_exact_p"])
    tests["bootstrap_p_holm"] = holm(tests.bootstrap_p_two_sided)
    tests["family_size"] = len(tests)
    tests.to_csv(OUT / "C_tests_vs_persistence_holm.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ[["target", "method", "n_seeds", "macro_f1_mean", "macro_f1_std",
                "balanced_acc_mean", "kappa_mean", "accuracy_mean"]].to_string(index=False))
    print(tests[["target", "model", "block_weighted_mean_diff", "pooled_diff_macro_f1",
                 "wilcoxon_exact_p", "wilcoxon_p_holm", "bootstrap_ci_low",
                 "bootstrap_ci_high", "bootstrap_p_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()
