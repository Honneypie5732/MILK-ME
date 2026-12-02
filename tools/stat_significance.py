# -*- coding: utf-8 -*-
"""
stat_significance.py
================================================================================
Compute subject-level (154-fold LOSO) statistics and paired significance tests
for the milk hedonic prediction, from ALREADY-SAVED per-subject predictions.
No training is required.

For each method it reports:
  * per-subject mean +/- SD and 95% CI (subject-cluster bootstrap) for
    accuracy / macro-F1 / UAR / MAE;
  * pooled (all 1031 samples) accuracy / macro-F1 / UAR / MAE / quadratic
    weighted kappa (QWK), plus a confusion matrix.
When a second method is supplied, it runs a paired two-sided Wilcoxon
signed-rank test over the 154 subject scores and applies Holm correction
across the metrics tested.

INPUT FORMATS (auto-detected)
-----------------------------
1) A CSV of per-sample predictions. Any of these columns resolve:
       subject : subject id (or derived from sample_id/sample_data before "_")
       true    : also accepts truth / label / hedonicLabel / gt
       pred    : also accepts y_pred / prediction
   (This matches sensitivity_eval.py output: subject,sample_id,true,pred.)
2) A directory of per-subject files from MWACT/main_256layer2.py:
       logs/<subject>_test.txt   (lines "pred: [...]" and "truth:[...]")
   The LAST (final-epoch) block is used for each subject.

USAGE
-----
    # single method -> mean +/- SD / 95% CI + pooled MAE/QWK (no training)
    python stat_significance.py --a sensitivity_results/pred_MILK_select_npz_features.csv

    # paired comparison (e.g. full vs without-ME)
    python stat_significance.py \
        --a sensitivity_results/pred_MILK_select_npz_features.csv \
        --b sensitivity_results/pred_MILK_select_npz_features_l015.csv \
        --name_a "MILK-ME (full)" --name_b "without ME"

    # directory of main_256layer2.py logs
    python stat_significance.py --a logs --b logs_noME --from_txt
"""

import argparse
import ast
import glob
import os
import re
import warnings

warnings.filterwarnings("ignore")  # suppress sklearn per-epoch warnings during best-epoch search

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             mean_absolute_error, cohen_kappa_score,
                             confusion_matrix)
from scipy import stats

PER_SUBJECT_METRICS = ["accuracy", "macro_f1", "uar", "mae"]
POOLED_METRICS = ["accuracy", "macro_f1", "uar", "mae", "qwk"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _derive_subject(df):
    for col in ["subject", "sub", "sample_subject"]:
        if col in df.columns:
            return df[col].astype(str)
    for col in ["sample_id", "sample_data", "sample", "video_id"]:
        if col in df.columns:
            return df[col].astype(str).str.split("_").str[0]
    raise ValueError("cannot locate subject column")


def _derive_true(df):
    for col in ["true", "truth", "label", "hedonicLabel", "gt", "y_true"]:
        if col in df.columns:
            return df[col].astype(int)
    raise ValueError("cannot locate true-label column")


def _derive_pred(df):
    for col in ["pred", "y_pred", "prediction", "pred_label"]:
        if col in df.columns:
            return df[col].astype(int)
    raise ValueError("cannot locate pred-label column")


def load_csv(path):
    df = pd.read_csv(path)
    return pd.DataFrame({
        "subject": _derive_subject(df).values,
        "true": _derive_true(df).values,
        "pred": _derive_pred(df).values,
    })


def _best_epoch_idx(truths, preds):
    """Replicate main_256layer2.py's best-epoch selection: max of (acc + macro_f1)/2."""
    best_i, best_score = 0, -1.0
    for i, (t, p) in enumerate(zip(truths, preds)):
        t = np.asarray(t, dtype=int)
        p = np.asarray(p, dtype=int)
        if len(t) == 0:
            continue
        acc = accuracy_score(t, p)
        f1 = f1_score(t, p, average="macro", zero_division=0)
        score = (acc + f1) / 2.0
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def load_txt_dir(d, epoch_mode="best"):
    """Parse *_test.txt files. epoch_mode: 'best' (match reported best-epoch) or 'last' (final-epoch)."""
    files = sorted(glob.glob(os.path.join(d, "*_test.txt")))
    print(f"[txt] found {len(files)} *_test.txt files under {d}")
    rows = []
    for p in files:
        subject = os.path.basename(p).replace("_test.txt", "")
        txt = open(p, encoding="utf-8", errors="ignore").read()
        pred_strs = re.findall(r"pred:\s*(\[[^\]]*\])", txt)
        truth_strs = re.findall(r"truth:\s*(\[[^\]]*\])", txt)
        if not pred_strs or not truth_strs:
            continue
        preds = [ast.literal_eval(s) for s in pred_strs]
        truths = [ast.literal_eval(s) for s in truth_strs]
        n = min(len(preds), len(truths))
        preds, truths = preds[:n], truths[:n]
        idx = n - 1 if epoch_mode == "last" else _best_epoch_idx(truths, preds)
        for t, pr in zip(truths[idx], preds[idx]):
            rows.append({"subject": subject, "true": int(t), "pred": int(pr)})
    if not rows:
        raise ValueError(f"no *_test.txt parsed under {d}")
    return pd.DataFrame(rows)


def load_input(path, from_txt=False, epoch_mode="best"):
    if os.path.isdir(path) or from_txt:
        return load_txt_dir(path, epoch_mode)
    return load_csv(path)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _per_subject_metrics(df):
    recs = []
    for sub, g in df.groupby("subject"):
        y = g["true"].values
        p = g["pred"].values
        recs.append({
            "subject": sub,
            "n": len(y),
            "accuracy": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "uar": balanced_accuracy_score(y, p),
            "mae": mean_absolute_error(y, p),
        })
    return pd.DataFrame(recs)


def _pooled_metrics(df):
    y = df["true"].values
    p = df["pred"].values
    return {
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
        "uar": balanced_accuracy_score(y, p),
        "mae": mean_absolute_error(y, p),
        "qwk": cohen_kappa_score(y, p, weights="quadratic"),
        "confusion": confusion_matrix(y, p),
    }


def mean_sd_ci(x, seed=0, n_boot=5000):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    m = float(x.mean())
    sd = float(x.std(ddof=1))
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return m, sd, lo, hi


def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    n = len(pvals)
    corr = np.empty(n)
    for rank, idx in enumerate(order):
        corr[idx] = min(1.0, pvals[idx] * (n - rank))
    for i in range(1, n):
        corr[order[i]] = max(corr[order[i]], corr[order[i - 1]])
    return corr.tolist()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="method A: CSV or directory")
    ap.add_argument("--b", default=None, help="method B (optional) for paired test")
    ap.add_argument("--name_a", default="A")
    ap.add_argument("--name_b", default="B")
    ap.add_argument("--n_classes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".", help="output dir for results CSV")
    ap.add_argument("--from_txt", action="store_true",
                    help="treat --a/--b as directories of *_test.txt logs")
    ap.add_argument("--epoch_mode", choices=["best", "last"], default="best",
                    help="for *_test.txt logs: 'best' = best-epoch (matches reported Table 8), "
                         "'last' = final-epoch (default: best)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    da = load_input(args.a, args.from_txt, args.epoch_mode)
    n_classes = args.n_classes or int(max(da["true"].max(), da["pred"].max()) + 1)
    ma = _per_subject_metrics(da)
    pa = _pooled_metrics(da)
    print(f"[A] {args.name_a}: {len(da)} samples, {da['subject'].nunique()} subjects, "
          f"{n_classes} classes")

    print(f"\n=== {args.name_a}: per-subject mean +/- SD, 95% CI (n={len(ma)}) ===")
    for m in PER_SUBJECT_METRICS:
        mean, sd, lo, hi = mean_sd_ci(ma[m], args.seed)
        print(f"  {m:10s}  {mean:.4f} +/- {sd:.4f}   [{lo:.4f}, {hi:.4f}]")

    print(f"\n=== {args.name_a}: pooled over all samples ===")
    for m in POOLED_METRICS:
        if m == "confusion":
            continue
        print(f"  {m:10s}  {pa[m]:.4f}")
    print("  confusion matrix (rows=true, cols=pred):")
    print(pa["confusion"])

    pd.DataFrame(pa["confusion"]).to_csv(
        os.path.join(args.out, f"confusion_{args.name_a}.csv"), index=True)
    summary_rows = []
    for m in PER_SUBJECT_METRICS:
        mean, sd, lo, hi = mean_sd_ci(ma[m], args.seed)
        summary_rows.append({"metric": m, "mean": mean, "sd": sd, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(args.out, f"summary_{args.name_a}.csv"), index=False)

    if args.b is None:
        return

    db = load_input(args.b, args.from_txt, args.epoch_mode)
    mb = _per_subject_metrics(db)
    pb = _pooled_metrics(db)
    print(f"\n[B] {args.name_b}: {len(db)} samples, {db['subject'].nunique()} subjects, "
          f"{n_classes} classes")

    print(f"\n=== {args.name_b}: per-subject mean +/- SD, 95% CI (n={len(mb)}) ===")
    for m in PER_SUBJECT_METRICS:
        mean, sd, lo, hi = mean_sd_ci(mb[m], args.seed)
        print(f"  {m:10s}  {mean:.4f} +/- {sd:.4f}   [{lo:.4f}, {hi:.4f}]")

    print(f"\n=== {args.name_b}: pooled over all samples ===")
    for m in POOLED_METRICS:
        if m == "confusion":
            continue
        print(f"  {m:10s}  {pb[m]:.4f}")
    print("  confusion matrix (rows=true, cols=pred):")
    print(pb["confusion"])

    pd.DataFrame(pb["confusion"]).to_csv(
        os.path.join(args.out, f"confusion_{args.name_b}.csv"), index=True)
    summary_rows_b = []
    for m in PER_SUBJECT_METRICS:
        mean, sd, lo, hi = mean_sd_ci(mb[m], args.seed)
        summary_rows_b.append({"metric": m, "mean": mean, "sd": sd, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(summary_rows_b).to_csv(
        os.path.join(args.out, f"summary_{args.name_b}.csv"), index=False)

    merged = ma.merge(mb, on="subject", suffixes=("_a", "_b")).dropna()
    print(f"\n=== paired Wilcoxon signed-rank over {len(merged)} subjects "
          f"(Holm-corrected across {len(PER_SUBJECT_METRICS)} metrics) ===")
    print(f"{'metric':10s} {'mean_diff(A-B)':>15s} {'W-stat':>8s} {'p_raw':>10s} {'p_holm':>10s}")
    rows, pvals = [], []
    for m in PER_SUBJECT_METRICS:
        diff = merged[f"{m}_a"].values - merged[f"{m}_b"].values
        diff = diff[~np.isnan(diff)]
        w, p = stats.wilcoxon(diff, zero_method="wilcox")
        pvals.append(float(p))
        rows.append({"metric": m, "mean_diff": float(np.mean(diff)), "W": float(w), "p_raw": float(p)})
    p_holm = holm(pvals)
    for r, ph in zip(rows, p_holm):
        r["p_holm"] = ph
        print(f"  {r['metric']:10s} {r['mean_diff']:15.4f} {r['W']:8.1f} "
              f"{r['p_raw']:10.4g} {r['p_holm']:10.4g}")
    pd.DataFrame(rows).to_csv(
        os.path.join(args.out, f"paired_{args.name_a}_vs_{args.name_b}.csv"), index=False)


if __name__ == "__main__":
    main()
