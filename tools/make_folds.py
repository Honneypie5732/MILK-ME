# -*- coding: utf-8 -*-
"""Build explicit leave-one-subject-out folds from a subject list.

    python tools/make_folds.py \\
        --annotation annotations/milk_annotation.csv \\
        --subjects splits/milk_subjects.txt \\
        --out splits/folds.json

The output lists, for every fold, the single held-out subject and the remaining
subjects, so no fold order has to be inferred from the code.
"""
from __future__ import annotations

import argparse
import json
import os


def read_subjects(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", default=None,
                    help="optional annotation csv (semicolon separated) used to "
                         "check that the subject list matches the data")
    ap.add_argument("--subjects", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sep", default=";")
    a = ap.parse_args()

    subjects = read_subjects(a.subjects)
    if len(set(subjects)) != len(subjects):
        raise SystemExit("duplicate entries in the subject list")

    if a.annotation:
        import pandas as pd
        df = pd.read_csv(a.annotation, sep=a.sep)
        in_csv = sorted(df["subject"].unique())
        missing = sorted(set(in_csv) - set(subjects))
        extra = sorted(set(subjects) - set(in_csv))
        print(f"annotation : {len(df)} clips, {len(in_csv)} subjects")
        print(f"subject list: {len(subjects)} subjects")
        if missing:
            print(f"WARNING subjects in the annotation but not in the list: {missing}")
        if extra:
            print(f"WARNING subjects in the list but not in the annotation: {extra}")
        print(f"clips per subject: min={df.groupby('subject').size().min()} "
              f"max={df.groupby('subject').size().max()}")

    folds = []
    for i, sub in enumerate(subjects, start=1):
        folds.append(dict(fold=i, test=[sub],
                          train=[s for s in subjects if s != sub]))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(dict(n_folds=len(folds), subjects=subjects, folds=folds), fh, indent=2)

    print(f"wrote {a.out}: {len(folds)} folds")


if __name__ == "__main__":
    main()
