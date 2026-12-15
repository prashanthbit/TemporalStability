"""Analysis B: one-factor-at-a-time design ladder, data and label rule fixed.

Factors (2 x 2 x 2 = 8 cells per index, all run):
  target   next      label = class of week t+1 (paper protocol), inputs weeks <= t
           contemp   label = class of week t   (contemporaneous proxy recovery), inputs
                     weeks <= t, i.e. INCLUDING the week that defines the label
  split    temporal  paper split: train 2013 (val = 20% of 2013 learners, paper's), test
                     2014, grouped by learner
           random    instance-level random split over both years: 20% test, then 20% of
                     the remainder as the early-stopping validation set (64/16/20);
                     learners and years appear on both sides; split re-drawn per seed
  features full      dataset mode "full"
           strict    dataset mode "family_strict" (target's pole types, every lagged index
                     and every family-mixing aggregate removed)

Data held fixed: the common risk set = instances of load_task(target, "full") where BOTH
the week-t+1 class and the week-t class are defined (so every cell sees the same rows and
next-week persistence is always defined). Label rule held fixed: the paper's quantile cut
points (fitted on 2013 training rows) for every cell, also under the random split.

Comparators per cell: XGBoost (paper settings, 3 seeds), majority (training majority),
persistence (next: class(t) -> t+1; contemp: class(t-1) -> t, majority where class(t-1)
is undefined; the undefined share is reported).

Also reported: random-split test scores restricted to the 2014 rows of the random test
set (separates the split effect from the change in test population), and the paper's
saved XGBoost predictions (5 seeds) restricted to the common risk set, as an anchor.

Feature fixes (version 1.1.0): delta__week_norm dropped; z-scoring in float64
with training-constant columns zeroed (common.fix_task / common.standardise_with).

Run:  .venv/bin/python revision1/b_design_ladder.py            (about 1 h on 10 cores)
Smoke: .venv/bin/python revision1/b_design_ladder.py --smoke   (20k-row train cap, 1 seed)
Out:  results/revision1/B_design_ladder_runs.csv, B_design_ladder_summary.csv,
      B_design_ladder_log.json
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from common import (INDICES3, OUT, PRED_DIR, PROC_DIR, SEEDS, SEEDS3, all_metrics,
                    cut3, fix_task, load_cuts, standardise_with, xgb_fit_predict)
from dataset import load_task


def prev_week_class(rows, target, cuts):
    z = np.load(PROC_DIR / "model_weekly_features.npz", allow_pickle=True)
    W, names = z["W"], list(z["week_features"])
    i_idx, i_has = names.index(f"idx_{target}"), names.index(f"has_{target}")
    sp, t = rows.sp_index.to_numpy(), rows.t.to_numpy()
    def cls_at(week):
        v = W[sp, week, i_idx].astype(float)
        h = W[sp, week, i_has]
        return cut3(np.where(h == 1, v, np.nan), cuts[target])
    return cls_at(t), cls_at(t - 1)


def run(smoke=False, targets=None, tag=""):
    cuts = load_cuts()
    seeds = SEEDS3[:1] if smoke else SEEDS3
    runs, log = [], {"seeds": seeds, "smoke": smoke}
    for target in (targets or INDICES3):
        tf = fix_task(load_task(target, mode="full"))
        ts = fix_task(load_task(target, mode="family_strict"))
        assert (tf["rows"][["sp_index", "t"]].values == ts["rows"][["sp_index", "t"]].values).all()
        rows = tf["rows"]
        y_next = tf["y"]
        y_cur = tf["persist"]
        cls_t, cls_tm1 = prev_week_class(rows, target, cuts)
        # sanity: the dataset's persistence column is the same label rule applied to week t
        agree = np.nanmean(np.where(np.isnan(y_cur), np.nan, cls_t == y_cur))
        assert agree > 0.9999, agree
        common = ~np.isnan(y_cur)
        log[target] = dict(n_rows_paper_risk_set=int(len(rows)),
                           n_rows_common=int(common.sum()),
                           share_rows_dropped_week_t_undefined=float(1 - common.mean()),
                           n_features_full=int(tf["Xt"].shape[1]),
                           n_features_strict=int(ts["Xt"].shape[1]),
                           n_test_temporal_common=int((common & (tf["split"] == "test")).sum()))
        idx = np.where(common)[0]
        Y = {"next": y_next[idx].astype(int), "contemp": y_cur[idx].astype(int)}
        P = {"next": y_cur[idx], "contemp": cls_tm1[idx]}
        split_paper = tf["split"][idx]
        year = rows.presentation_year.to_numpy()[idx]
        Xraw = {"full": tf, "strict": ts}

        # anchor: paper's saved XGBoost predictions restricted to the common risk set
        te_full = tf["split"] == "test"
        common_in_test = common[te_full]
        for s in SEEDS:
            f = PRED_DIR / f"{target}__full__xgboost__{s}.npy"
            if f.exists():
                p = np.load(f)
                runs.append(dict(target=target, target_type="next", split="temporal",
                                 features="full", method="xgboost_paper_saved_preds",
                                 seed=s, eval_rows="common_test",
                                 n_test=int(common_in_test.sum()),
                                 **all_metrics(tf["y"][te_full][common_in_test],
                                               p[common_in_test])))

        for seed in seeds:
            for split in ["temporal", "random"]:
                if split == "temporal":
                    tr, va, te = (split_paper == "train"), (split_paper == "val"), \
                                 (split_paper == "test")
                else:
                    rng = np.random.default_rng(seed)
                    perm = rng.permutation(len(idx))
                    n_te = int(round(0.2 * len(idx)))
                    n_va = int(round(0.2 * (len(idx) - n_te)))
                    te = np.zeros(len(idx), bool); te[perm[:n_te]] = True
                    va = np.zeros(len(idx), bool); va[perm[n_te:n_te + n_va]] = True
                    tr = ~(te | va)
                if smoke:
                    keep = np.where(tr)[0]
                    keep = np.random.default_rng(seed).choice(keep, min(20000, len(keep)),
                                                              replace=False)
                    tr = np.zeros_like(tr); tr[keep] = True
                for feats in ["full", "strict"]:
                    tk = Xraw[feats]
                    sub = {"Xt": tk["Xt"][idx],
                           "rows": tk["rows"].iloc[idx].reset_index(drop=True)}
                    X = standardise_with(sub, tr)
                    for tt in ["next", "contemp"]:
                        y = Y[tt]
                        maj = np.bincount(y[tr], minlength=3).argmax()
                        evals = {"all_test": te}
                        if split == "random":
                            evals["test_2014_only"] = te & (year == 2014)
                        t0 = time.time()
                        p_x, best_it = xgb_fit_predict(X[tr], y[tr], X[va], y[va], X, seed)
                        dt = time.time() - t0
                        pers = P[tt]
                        p_pers = np.where(np.isnan(pers), maj, pers).astype(int)
                        for ename, emask in evals.items():
                            base = dict(target=target, target_type=tt, split=split,
                                        features=feats, seed=seed, eval_rows=ename,
                                        n_train=int(tr.sum()), n_val=int(va.sum()),
                                        n_test=int(emask.sum()))
                            runs.append(dict(base, method="xgboost", fit_seconds=round(dt, 1),
                                             best_iteration=best_it,
                                             **all_metrics(y[emask], p_x[emask])))
                            if feats == "full":   # feature-independent comparators once
                                runs.append(dict(base, method="majority",
                                                 **all_metrics(y[emask],
                                                               np.full(emask.sum(), maj))))
                                runs.append(dict(base, method="persistence",
                                                 persistence_undefined_share=float(
                                                     np.isnan(pers[emask]).mean()),
                                                 **all_metrics(y[emask], p_pers[emask])))
                        mx = all_metrics(y[te], p_x[te])["macro_f1"]
                        print(f"{target:18s} {tt:7s} {split:8s} {feats:6s} seed={seed} "
                              f"xgb macroF1={mx:.4f} ({dt:.0f}s, it={best_it})", flush=True)
                    pd.DataFrame(runs).to_csv(OUT / f"B_design_ladder_runs{'_smoke' if smoke else ''}{tag}.csv",
                                              index=False)

    df = pd.DataFrame(runs)
    sfx = ("_smoke" if smoke else "") + tag
    with open(OUT / f"B_design_ladder_log{sfx}.json", "w") as f:
        json.dump(log, f, indent=2)
    if tag:                       # per-target shard: summarise later with --summarise
        df.to_csv(OUT / f"B_design_ladder_runs{sfx}.csv", index=False)
        return
    df.to_csv(OUT / f"B_design_ladder_runs{sfx}.csv", index=False)
    keys = ["target", "target_type", "split", "features", "method", "eval_rows"]
    met = ["accuracy", "balanced_acc", "macro_f1", "kappa"]
    agg = df.groupby(keys)[met].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.join(df.groupby(keys).size().rename("n_seeds")).join(
        df.groupby(keys).n_test.first()).reset_index()
    agg.to_csv(OUT / f"B_design_ladder_summary{sfx}.csv", index=False)
    with open(OUT / f"B_design_ladder_log{sfx}.json", "w") as f:
        json.dump(log, f, indent=2)
    print(agg[agg.eval_rows == "all_test"][keys + ["macro_f1_mean", "accuracy_mean",
                                                   "kappa_mean"]].to_string(index=False))


def summarise():
    """Merge per-target shards (B_design_ladder_runs_<target>.csv) with the untagged run
    file (which may hold only the targets it finished before being stopped) and write the
    summary + merged log. A target is taken from its shard if one exists."""
    frames, logs = [], {}
    shards = {t: OUT / f"B_design_ladder_runs_{t}.csv" for t in INDICES3}
    base = OUT / "B_design_ladder_runs_untagged_partial.csv"
    if not base.exists() and (OUT / "B_design_ladder_runs.csv").exists():
        (OUT / "B_design_ladder_runs.csv").rename(base)
    b = pd.read_csv(base) if base.exists() else pd.DataFrame(columns=["target"])
    for t, f in shards.items():
        if f.exists():
            frames.append(pd.read_csv(f))
            lf = OUT / f"B_design_ladder_log_{t}.json"
            if lf.exists():
                logs[t] = json.load(open(lf))[t]
        else:
            frames.append(b[b.target == t])
    for t in INDICES3:
        if t not in logs:             # recompute the risk-set counts (cheap)
            tf = fix_task(load_task(t, mode="full"))
            ts = fix_task(load_task(t, mode="family_strict"))
            common = ~np.isnan(tf["persist"])
            logs[t] = dict(n_rows_paper_risk_set=int(len(tf["rows"])),
                           n_rows_common=int(common.sum()),
                           share_rows_dropped_week_t_undefined=float(1 - common.mean()),
                           n_features_full=int(tf["Xt"].shape[1]),
                           n_features_strict=int(ts["Xt"].shape[1]),
                           n_test_temporal_common=int((common & (tf["split"] == "test")).sum()))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "B_design_ladder_runs.csv", index=False)
    keys = ["target", "target_type", "split", "features", "method", "eval_rows"]
    met = ["accuracy", "balanced_acc", "macro_f1", "kappa"]
    agg = df.groupby(keys)[met].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.join(df.groupby(keys).size().rename("n_seeds")).join(
        df.groupby(keys).n_test.first()).reset_index()
    agg.to_csv(OUT / "B_design_ladder_summary.csv", index=False)
    with open(OUT / "B_design_ladder_log.json", "w") as f:
        json.dump(dict(seeds=SEEDS3, smoke=False, **logs), f, indent=2)
    print(agg[agg.eval_rows == "all_test"][keys + ["n_seeds", "macro_f1_mean", "accuracy_mean",
                                                   "kappa_mean"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--targets", default="")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        summarise()
    else:
        tg = a.targets.split(",") if a.targets else None
        run(a.smoke, tg, tag=f"_{tg[0]}" if tg and len(tg) == 1 else "")
