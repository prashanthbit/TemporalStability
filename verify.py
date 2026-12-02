#!/usr/bin/env python3
"""Independently check the paper's numbers against the committed result tables.

This needs no dataset download and no model training: it reads the CSV and JSON
files in ``results/`` -- the raw output of the pipeline -- and re-derives the
values that ``results/paper_numbers.json`` reports, which is the only file the
manuscript quotes from.

    python verify.py            # full check
    python verify.py --quiet    # one line per section

Exit status is 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TOL = 5e-4          # the manuscript quotes three decimals
checks: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, ok, detail))


def close(a: float, b: float, tol: float = TOL) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------- 1. provenance
def check_sources(pn: dict) -> None:
    """Every file paper_numbers.json claims to come from must be present."""
    missing: list[str] = []
    named = 0
    for section, body in pn.items():
        if not isinstance(body, dict):
            continue
        src = body.get("_source")
        if src is None:
            continue
        for s in [src] if isinstance(src, str) else src:
            s = s.replace("results/", "").strip()
            if s.startswith("python") or " -" in s:      # a command, not a path
                s = s.split()[-1] if s.startswith("python") else s.split()[0]
                if not s.endswith((".py", ".sh", ".csv", ".json", ".png", ".md")):
                    s = s.replace(".", "/") + ".py"        # a dotted module path
            named += 1
            roots = (RESULTS, ROOT)          # a source is a result file or the script that wrote it
            if "*" in s or "<" in s:                     # a glob or a placeholder
                pattern = s.replace("<index>", "*").replace("<target>", "*")
                if not any(list(r.glob(pattern)) for r in roots):
                    missing.append(f"{section}: {s}")
            elif not any((r / s).exists() for r in roots):
                missing.append(f"{section}: {s}")
    record(f"every declared source file exists ({named} named)", not missing,
           "; ".join(missing[:5]))


# ------------------------------------------------- 2. Table 4 (main results)
def check_main_results(pn: dict) -> None:
    df = pd.read_csv(RESULTS / "table_main.csv")
    df = df[df["mode"] == "full"]        # Table 4 reports the full-feature models
    cells, bad = 0, []
    for target, methods in pn["main_results"]["by_target"].items():
        for method, vals in methods.items():
            row = df[(df.target == target) & (df.method == method)]
            if row.empty:
                bad.append(f"{target}/{method}: absent from table_main.csv")
                continue
            row = row.iloc[0]
            for key, mean_col, std_col in (("macro_f1", "macro_f1_mean", "macro_f1_std"),
                                           ("balanced_acc", "bacc_mean", "bacc_std"),
                                           ("kappa", "kappa_mean", "kappa_std"),
                                           ("accuracy", "acc_mean", "acc_std")):
                if key not in vals:
                    continue
                cells += 1
                quoted = f"{row[mean_col]:.3f} ± {row[std_col]:.3f}"
                if vals[key] != quoted:
                    bad.append(f"{target}/{method}/{key}: json {vals[key]!r} vs csv {quoted!r}")
            if "macro_f1_mean" in vals and not close(vals["macro_f1_mean"], row.macro_f1_mean, 1e-9):
                bad.append(f"{target}/{method}: macro_f1_mean differs from the csv")
    record(f"Table 4 cells match results/table_main.csv ({cells} cells)", not bad,
           "; ".join(bad[:5]))


# ----------------------------------------------------- 3. Table 3 (instability)
def check_instability(pn: dict) -> None:
    df = pd.read_csv(RESULTS / "label_change_rates.csv").set_index("index")
    bad = []
    for row in pn["instability"]["week_to_week_class_change"]:
        idx = row["index"]
        if idx not in df.index:
            bad.append(f"{idx}: absent from label_change_rates.csv")
            continue
        csv = df.loc[idx]
        for key, col in (("n_pairs", "n_pairs"),
                         ("share_pairs_class_changed", "share_pairs_class_changed"),
                         ("share_students_with_any_change", "share_students_with_any_change"),
                         ("median_student_change_rate", "median_student_change_rate")):
            if not close(row[key], csv[col], 1e-9):
                bad.append(f"{idx}/{key}: json {row[key]} vs csv {csv[col]}")
    record("Table 3 class-change rates match results/label_change_rates.csv", not bad,
           "; ".join(bad[:5]))


# -------------------------------------------------------- 4. Table 5 (SHAP)
def check_shap(pn: dict) -> None:
    bad, groups = [], 0
    for index, body in pn["shap_rq3"]["by_index"].items():
        shares = body.get("group_shares") or body.get("groups")
        if not shares:
            continue
        path = RESULTS / f"shap_groups_{index}.csv"
        if not path.exists():
            bad.append(f"{index}: shap_groups_{index}.csv missing")
            continue
        df = pd.read_csv(path).set_index("group")
        for group, share in (shares.items() if isinstance(shares, dict) else []):
            if group not in df.index:
                bad.append(f"{index}/{group}: not a group in the csv")
                continue
            groups += 1
            if not close(share, df.loc[group, "share_of_total"], 1e-6):
                bad.append(f"{index}/{group}: json {share} vs csv {df.loc[group,'share_of_total']}")
        total = df["share_of_total"].sum()
        if not close(total, 1.0, 2e-3):
            bad.append(f"{index}: group shares sum to {total:.4f}, not 1")
    record(f"Table 5 SHAP group shares match results/shap_groups_*.csv ({groups} shares)",
           not bad, "; ".join(bad[:5]))


# ------------------------------------------- 5. the degenerate-label worked example
def check_pathology(pn: dict) -> None:
    body = pn.get("visual_verbal_pathology")
    if not isinstance(body, dict):
        record("visual_verbal worked example present", False, "section missing")
        return
    txt = json.dumps(body)
    record("visual_verbal worked example keeps accuracy, macro-F1 and kappa together",
           all(k in txt for k in ("accuracy", "macro_f1", "kappa")),
           "accuracy is never reported without macro-F1 and kappa beside it")


# ------------------------------------------------------------ 6. seeds declared
def check_seeds(pn: dict) -> None:
    seeds = pn.get("_provenance", {}).get("seeds", [])
    record(f"five fixed seeds recorded in the provenance block ({len(seeds)})",
           len(seeds) == 5 and all(isinstance(s, int) for s in seeds),
           str(seeds))


# --------------------------------------------------------------- 7. manifest
def manifest() -> str:
    h = hashlib.sha256()
    files = sorted(p for p in RESULTS.rglob("*") if p.is_file())
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return f"{len(files)} files, sha256 {h.hexdigest()[:16]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    pn_path = RESULTS / "paper_numbers.json"
    if not pn_path.exists():
        print(f"error: {pn_path} not found -- run from the repository root", file=sys.stderr)
        return 2
    pn = json.loads(pn_path.read_text())

    for fn in (check_sources, check_main_results, check_instability,
               check_shap, check_pathology, check_seeds):
        try:
            fn(pn)
        except Exception as exc:                        # a broken check is a failed check
            record(fn.__name__, False, f"{type(exc).__name__}: {exc}")

    width = max(len(n) for n, _, _ in checks)
    print("\nVerifying the manuscript's numbers against results/\n" + "-" * (width + 10))
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}")
        if detail and (not ok or not args.quiet):
            print(f"      {detail}")
    failed = sum(1 for _, ok, _ in checks if not ok)
    print("-" * (width + 10))
    print(f"results/ manifest: {manifest()}")
    print(f"{len(checks) - failed} of {len(checks)} checks passed\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
