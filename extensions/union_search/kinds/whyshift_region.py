"""
Algorithm 1 of On the Need for a Language Describing Distribution Shifts (Liu et al.), written from the paper for a numeric target.
Classifier for Q vs T, weights towards the shared distribution, one model per table, then a shallow tree on |f_Q - f_T| on both tables.
The output is the leaf with the largest discrepancy. The paper uses a threshold b; here the top leaf is shown instead. Binary targets in the paper.

Run with:  python whyshift_region.py <data_dir> <out_csv>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
from sklearn.tree import DecisionTreeRegressor as Tree

CANDS = ["T1", "T2", "T3_level", "T3_flip", "T4_blend", "T5"]


def region(q, t, target, depth=3):
    u = pd.concat([q, t], ignore_index=True)
    u = pd.DataFrame({c: (u[c] if pd.api.types.is_numeric_dtype(u[c]) else pd.factorize(u[c])[0]) for c in u.columns}).astype(float).fillna(0)
    cols = [c for c in u.columns if c != target]
    s = np.r_[np.zeros(len(q)), np.ones(len(t))]
    a = s.mean()
    pi = C(max_iter=60, random_state=0).fit(u[cols], s).predict_proba(u[cols])[:, 1].clip(0.01, 0.99)
    d = (1 - a) * pi + a * (1 - pi)
    w = np.where(s == 0, pi / d, (1 - pi) / d)
    fq = R(max_iter=60, random_state=0).fit(u.loc[s == 0, cols], u.loc[s == 0, target], sample_weight=w[s == 0])
    ft = R(max_iter=60, random_state=0).fit(u.loc[s == 1, cols], u.loc[s == 1, target], sample_weight=w[s == 1])
    gap = np.abs(fq.predict(u[cols]) - ft.predict(u[cols]))
    h = Tree(max_depth=depth, min_samples_leaf=max(20, len(u) // 50), random_state=0).fit(u[cols], gap, sample_weight=w)
    leaf = h.apply(u[cols])
    best = max(np.unique(leaf), key=lambda l: h.tree_.value[l][0][0])
    node, rules = 0, []
    path = h.decision_path(u[cols])[np.where(leaf == best)[0][0]].indices
    for n in path[:-1]:
        f, th = h.tree_.feature[n], h.tree_.threshold[n]
        rules.append(f"{cols[f]} {'<=' if h.tree_.children_left[n] in path else '>'} {th:.2f}")
    sd = u[target].std()
    return dict(region=" and ".join(rules), share=round(float((leaf == best).mean()), 2), gap_in_sd=round(float(gap[leaf == best].mean() / sd), 2), overall_in_sd=round(float(np.average(gap, weights=w) / sd), 2))


def main(data, out_csv):
    rows = []
    for table in ("students", "jannis"):
        d = Path(data) / f"{table}_0"
        meta = json.load(open(d / "meta.json"))
        others = [c for c in pd.read_csv(d / "q.csv").columns if c not in (meta["x"], meta["y"], meta["w"])]
        for name in CANDS:
            q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            for label, target in (("y", meta["y"]), ("other", others[0])):
                rows.append(dict(table=table, candidate=name, truth=meta["candidates"][name], target=label, target_column=target, **region(q, t, target)))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
