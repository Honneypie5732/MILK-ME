# -*- coding: utf-8 -*-
"""Check that every annotated clip has its feature files before releasing data.

    python tools/check_release.py \\
        --annotation annotations/milk_annotation.csv \\
        --flow data/MILK_select_npz_features \\
        --me   data/ME_opep90feature_mamba_extractMILK_select

Reports duplicate clips in the annotation, clips without a feature file, and
feature files that do not correspond to any annotated clip (which should not be
archived, otherwise the file count will not match the sample count).
"""
from __future__ import annotations

import argparse
import os


def list_npz(d: str) -> set[str]:
    if not os.path.isdir(d):
        raise SystemExit(f"not a directory: {d}")
    return {f[:-4] for f in os.listdir(d) if f.endswith(".npz")}


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", required=True)
    ap.add_argument("--flow", default=None)
    ap.add_argument("--me", default=None)
    ap.add_argument("--sep", default=";")
    a = ap.parse_args()

    df = pd.read_csv(a.annotation, sep=a.sep)
    df["sid"] = df["subject"].astype(str) + "_" + df["video"].astype(str)

    print(f"annotated rows : {len(df)}")
    print(f"unique clips   : {df['sid'].nunique()}")
    dup = df[df["sid"].duplicated(keep=False)]
    if len(dup):
        print(f"DUPLICATED clips ({len(dup)} rows):")
        print(dup[["sid", "label"]].to_string(index=False))

    need = set(df["sid"])
    for tag, d in (("flow", a.flow), ("me", a.me)):
        if not d:
            continue
        have = list_npz(d)
        missing = sorted(need - have)
        extra = sorted(have - need)
        print(f"\n[{tag}] {d}")
        print(f"  files          : {len(have)}")
        print(f"  missing for {len(missing):3d} clips", missing[:5])
        print(f"  extra   for {len(extra):3d} files", extra[:5])
        if not missing and not extra:
            print("  OK: file set matches the annotation exactly")


if __name__ == "__main__":
    main()
