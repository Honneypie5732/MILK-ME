# -*- coding: utf-8 -*-
"""Subject-cluster bootstrap for pooled QWK (fills the gap in Table S1).

Why: stat_significance.py deliberately puts QWK in POOLED_METRICS only
(PER_SUBJECT_METRICS = accuracy / macro_f1 / uar / mae), because a participant
contributes only 6-7 clips and per-participant QWK is not estimable.  Table S1
therefore shows a pooled QWK inside a "mean +/- SD" table, which reads as an
inconsistency.  This script produces the missing uncertainty statement: a
participant-cluster bootstrap CI for the pooled QWK, plus the paired bootstrap
difference between two methods.

Input: per-sample prediction CSV (subject, true, pred) - the same files that
stat_significance.py accepts.

    python qwk_bootstrap.py --a pred_ME.csv --b pred_noME.csv --c pred_MaE.csv \
        --boot 2000 --out qwk_bootstrap.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def find_col(df, names):
    for c in names:
        if c in df.columns:
            return c
    for c in df.columns:                      # case-insensitive fallback
        if c.strip().lower() in names:
            return c
    raise KeyError(f"none of {names} in {list(df.columns)}")


def _macro_f1(y, p):
    f1s = []
    for c in sorted(set(y) | set(p)):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        d = 2 * tp + fp + fn
        if d:
            f1s.append(2 * tp / d)
    return float(np.mean(f1s)) if f1s else 0.0


def load_txt_dir(d, epoch_mode="last"):
    """Read a directory of {subject}_test.txt produced by main_256layer2.py."""
    import glob
    import re

    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*_test.txt"))):
        sub = os.path.basename(f).replace("_test.txt", "")
        txt = open(f, encoding="utf-8", errors="ignore").read()
        ps = re.findall(r"pred:\s*\[([^\]]*)\]", txt)
        ts = re.findall(r"truth:\s*\[([^\]]*)\]", txt)
        pairs = []
        for pt, tt in zip(ps, ts):
            try:
                p = [int(float(x)) for x in pt.split(",") if x.strip()]
                t = [int(float(x)) for x in tt.split(",") if x.strip()]
            except ValueError:
                continue
            if p and len(p) == len(t):
                pairs.append((t, p))
        if not pairs:
            continue
        if epoch_mode == "best" and len(pairs) > 1:
            t, p = max(pairs, key=lambda tp: 0.5 * (np.mean(np.array(tp[0]) == np.array(tp[1]))
                                                    + _macro_f1(tp[0], tp[1])))
        else:
            t, p = pairs[-1]
        rows += [{"subject": sub, "true": a, "pred": b} for a, b in zip(t, p)]
    if not rows:
        raise RuntimeError(f"no usable *_test.txt in {d}")
    return pd.DataFrame(rows)


def load(path, epoch_mode="last"):
    if os.path.isdir(path):
        return load_txt_dir(path, epoch_mode)
    df = pd.read_csv(path)
    if "subject" in df.columns:
        sub = df["subject"].astype(str)
    elif "sample_id" in df.columns:
        sub = df["sample_id"].astype(str).str.split("_").str[0]
    elif "sample_data" in df.columns:
        sub = df["sample_data"].astype(str).str.split("_").str[0]
    else:
        raise KeyError(f"no subject/sample_id in {list(df.columns)}")
    t = df[find_col(df, {"true", "truth", "label", "gt", "y_true"})].astype(int).values
    p = df[find_col(df, {"pred", "y_pred", "prediction", "pred_label"})].astype(int).values
    return pd.DataFrame({"subject": sub.values, "true": t, "pred": p})


def qwk(y, p):
    y = np.asarray(y, int); p = np.asarray(p, int)
    lo = min(y.min(), p.min())
    y, p = y - lo, p - lo
    k = int(max(y.max(), p.max())) + 1
    if k < 2:
        return np.nan
    n = len(y)
    O = np.zeros((k, k))
    for a, b in zip(y, p):
        O[a, b] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    hy = np.bincount(y, minlength=k) / n
    hp = np.bincount(p, minlength=k) / n
    E = np.outer(hy, hp) * n
    den = (w * E).sum()
    return float(1 - (w * O).sum() / den) if den else np.nan


def boot_qwk(df, n_boot, rng):
    subs = df["subject"].unique()
    idx_by_sub = {s: np.where(df["subject"].values == s)[0] for s in subs}
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(subs, size=len(subs), replace=True)
        idx = np.concatenate([idx_by_sub[s] for s in pick])
        d = df.iloc[idx]
        out[b] = qwk(d["true"].values, d["pred"].values)
    return out[~np.isnan(out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b")
    ap.add_argument("--c")
    ap.add_argument("--name_a", default="With ME")
    ap.add_argument("--name_b", default="Without ME")
    ap.add_argument("--name_c", default="With MaE")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epoch_mode", choices=["best", "last"], default="best",
                    help="for a directory of *_test.txt logs: best-epoch (as in Table 8) or last")
    ap.add_argument("--out", default="qwk_bootstrap.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    for path, name in ((args.a, args.name_a), (args.b, args.name_b), (args.c, args.name_c)):
        if not path:
            continue
        d = load(path, args.epoch_mode)
        point = qwk(d["true"].values, d["pred"].values)
        bs = boot_qwk(d, args.boot, rng)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(method=name, n_clips=len(d), n_subjects=d.subject.nunique(),
                         qwk=point, ci_lo=lo, ci_hi=hi, n_boot=len(bs)))
        print(f"{name:12s} QWK = {point:.4f}  [{lo:.4f}, {hi:.4f}]  "
              f"(n={len(d)} clips, {d.subject.nunique()} subjects, B={len(bs)})")

    # paired difference, participant-level resampling of the same subjects
    if args.b:
        da, db = load(args.a, args.epoch_mode), load(args.b, args.epoch_mode)
        if len(da) != len(db):
            print("warning: A and B differ in length; paired bootstrap skipped")
        else:
            bg = np.random.default_rng(args.seed + 1)
            subs = da["subject"].unique()
            idx_by_sub = {s: np.where(da["subject"].values == s)[0] for s in subs}
            diffs = []
            for _ in range(args.boot):
                pick = bg.choice(subs, size=len(subs), replace=True)
                idx = np.concatenate([idx_by_sub[s] for s in pick])
                diffs.append(qwk(da.iloc[idx]["true"].values, da.iloc[idx]["pred"].values)
                             - qwk(db.iloc[idx]["true"].values, db.iloc[idx]["pred"].values))
            diffs = np.array([d for d in diffs if not np.isnan(d)])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
            print(f"\npaired QWK difference ({args.name_a} - {args.name_b}) = "
                  f"{diffs.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  p(boot) = {p:.4f}")
            rows.append(dict(method=f"diff {args.name_a}-{args.name_b}", n_clips=len(da),
                             n_subjects=da.subject.nunique(), qwk=diffs.mean(),
                             ci_lo=lo, ci_hi=hi, n_boot=len(diffs)))

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
