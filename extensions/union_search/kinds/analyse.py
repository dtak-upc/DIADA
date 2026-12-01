"""
Can each system tell the five kinds apart? All on the same candidates.

Five kinds: same (T1), region (T2, with or without overlap), variation (T3), relationship (T4), none (T5).

  ours       labels from the frozen rules, no fitting
  NTS, DUST  they return a score, not a kind, and were not designed to name kinds. Two fair readings:
             1. pairs: within one table, does the score order two kinds (AUC; 0.5 = no separation)?
             2. best case classifier: a decision tree on their scores (z-scored within each table and seed, which already
                gives them knowledge of the whole candidate set), fitted on the labels of the other tables and tested on the
                left-out table; and also fitted and tested on the same data, which is an upper bound

Run with:  python extensions/union_search/kinds/analyse.py
Writes extensions/union_search/kinds/results/{separation_pairs.csv, kind_accuracy.csv}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier

RES = Path(__file__).parent / "results"
HOLDOUT = ["drive_diagnosis", "jannis", "mice_protein", "miniboone", "students"]
FIVE = {"same": "same", "region": "region", "region_unverifiable": "region", "variation": "variation",
        "relationship": "relationship", "none": "none"}
PAIRS = [("T1", "T5", "fresh sample vs shuffled"), ("T1", "T3_flip", "fresh sample vs reversed relations"),
         ("T1", "T3_weak", "fresh sample vs weakened relations"), ("T1", "T4_blend", "fresh sample vs new relation"),
         ("T5", "T4_blend", "shuffled vs new relation"), ("T5", "T3_flip", "shuffled vs reversed relations"),
         ("T1", "T2", "fresh sample vs new region"), ("T2", "T3_level", "new region vs higher level"),
         ("T3_level", "T4_add", "higher level vs added relation")]


def load(split):
    ours = pd.read_csv(RES / f"ours_{split}.csv")
    ours = ours[~ours.hard].copy()
    bases = sorted(ours.base.unique())
    nts = pd.read_csv(RES / "nts_strict.csv")
    nts = nts[(~nts.hard) & nts.base.isin(bases) & nts.seed.isin(ours.seed.unique())]
    files = [f for b in bases for f in RES.glob(f"dust/{b}_*.csv")]
    dust = pd.DataFrame()
    if files:
        d = pd.concat([pd.read_csv(f) for f in files])
        dust = d.pivot_table(index=["base", "seed", "candidate", "truth"], columns="k", values="enrichment").reset_index()
        dust = dust.rename(columns={100: "enrich_100", 500: "enrich_500"}).merge(
            d[["base", "seed", "candidate", "distance"]].drop_duplicates(), on=["base", "seed", "candidate"])
    return ours, nts, dust


def auc(a, b):
    """P(a > b), ties count a half, on the tables where both exist."""
    return np.mean([(x > y) + 0.5 * (x == y) for x, y in zip(a, b)])


def pair_table(nts, dust, ours):
    rows = []
    for a, b, what in PAIRS:
        row = {"pair": what}
        n = nts.pivot_table(index=["base", "seed"], columns="candidate", values="score_b4")
        row["NTS: higher score for 1st"] = auc(n[a], n[b])
        row["NTS: gap / table spread"] = ((n[a] - n[b]).abs() / n.std(axis=1)).median()
        if len(dust):
            for col, name in (("enrich_500", "DUST picks"), ("distance", "DUST distance")):
                d = dust.pivot_table(index=["base", "seed"], columns="candidate", values=col)
                row[f"{name}: higher for 1st"] = auc(d[a], d[b])
        o = ours.pivot_table(index=["base", "seed"], columns="candidate", values="label", aggfunc="first")
        ok = ours.pivot_table(index=["base", "seed"], columns="candidate", values="five_ok", aggfunc="first")
        row["ours: both right"] = float((ok[a].astype(bool) & ok[b].astype(bool)).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def score_classifier(df, features):
    df = df.copy()
    df["five"] = df.truth.map(FIVE)
    z = df.groupby(["base", "seed"])[features].transform(lambda c: (c - c.mean()) / (c.std() or 1)).fillna(0)
    make = lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=0)
    pred = pd.Series(index=df.index, dtype=object)
    for b in df.base.unique():
        tr, te = df.base != b, df.base == b
        pred[te] = make().fit(z[tr], df.five[tr]).predict(z[te])
    fit = make().fit(z, df.five).predict(z)
    return dict(leave_table_out=float((pred == df.five).mean()), leave_table_out_balanced=balanced_accuracy_score(df.five, pred.astype(str)),
                same_data_bound=float((fit == df.five).mean()), same_data_bound_balanced=balanced_accuracy_score(df.five, fit))


def report(split, title):
    ours, nts, dust = load(split)
    ours["five_truth"], ours["five_label"] = ours.truth.map(FIVE), ours.label.map(FIVE)
    ours["five_ok"] = ours.five_truth == ours.five_label
    print(f"\n========== {title}: {ours.base.nunique()} tables, {len(ours)} candidates")
    print("ours, by kind (rows: truth):")
    print(pd.crosstab(ours.five_truth, ours.five_label).to_string())
    print(ours.groupby("base").five_ok.mean().round(2).to_string())
    acc = [dict(split=split, system="ours (frozen rules, nothing fitted)", tables=ours.base.nunique(), candidates=len(ours),
                accuracy=ours.five_ok.mean(), balanced=balanced_accuracy_score(ours.five_truth, ours.five_label))]
    n = score_classifier(nts, ["score_b1", "score_b4", "score_b5"])
    acc.append(dict(split=split, system="NTS, tree on its scores, left-out table", tables=nts.base.nunique(), candidates=len(nts),
                    accuracy=n["leave_table_out"], balanced=n["leave_table_out_balanced"]))
    acc.append(dict(split=split, system="NTS, tree, fitted on the answers", tables=nts.base.nunique(), candidates=len(nts),
                    accuracy=n["same_data_bound"], balanced=n["same_data_bound_balanced"]))
    if len(dust) and dust.base.nunique() > 1:
        d = score_classifier(dust, ["enrich_100", "enrich_500", "distance"])
        acc.append(dict(split=split, system="DUST, tree on its signals, left-out table", tables=dust.base.nunique(), candidates=len(dust),
                        accuracy=d["leave_table_out"], balanced=d["leave_table_out_balanced"]))
        acc.append(dict(split=split, system="DUST, tree, fitted on the answers", tables=dust.base.nunique(), candidates=len(dust),
                        accuracy=d["same_data_bound"], balanced=d["same_data_bound_balanced"]))
    acc = pd.DataFrame(acc)
    print(acc.round(3).to_string(index=False))
    p = pair_table(nts, dust, ours).assign(split=split)
    print(p.round(2).to_string(index=False))
    if len(dust):
        print("DUST enrichment k=500, mean per candidate:")
        print(dust.pivot_table(index="candidate", columns="base", values="enrich_500").round(2).to_string())
        print("DUST distance, mean per candidate:")
        print(dust.pivot_table(index="candidate", columns="base", values="distance").round(5).to_string())
    print("NTS score (b=4), share of T1's score:")
    t = nts.pivot_table(index="candidate", columns="base", values="score_b4")
    print((t / t.loc["T1"].replace(0, np.nan)).round(2).to_string())
    return acc, p


def main():
    a1, p1 = report("holdout", "HOLD-OUT (v2 frozen, tables never used before)")
    a2, p2 = report("dev2", "TABLES USED TO BUILD v2 (optimistic for ours)")
    pd.concat([a1, a2]).to_csv(RES / "kind_accuracy.csv", index=False)
    pd.concat([p1, p2]).to_csv(RES / "separation_pairs.csv", index=False)


if __name__ == "__main__":
    main()
