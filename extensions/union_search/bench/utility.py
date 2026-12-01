"""
Downstream utility of each candidate: does adding its rows help a model that predicts the target?

Per base table and candidate, HistGradientBoosting (sklearn defaults, random_state 0) trained on
  Q          the query table alone (reference)
  Q+T        query and candidate rows stacked
  Q+T+S      the same plus the source column S (0 = Q, 1 = T); evaluated with S = 0 (predicting for Q)
and evaluated on
  Q_test     held-out rows of the Q population
  full_test  held-out clean rows of the whole base table (all regions / ages / sizes / groups)
Score: RMSE for regression, ROC AUC for bank (11% positives, so accuracy says little). Reported as the
change relative to Q alone, signed so that positive = the candidate helps.

Run with:  python extensions/union_search/bench/utility.py
Writes extensions/union_search/bench/results/utility.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, root_mean_squared_error

BENCH = Path(__file__).parent
DATA, RES = BENCH / "data", BENCH / "results"


def prepare(frames, target):
    allf = pd.concat(frames, keys=range(len(frames)))
    for c in allf.columns:
        if allf[c].dtype == object:
            allf[c] = pd.Categorical(allf[c])
    return [allf.xs(i) for i in range(len(frames))]


def score(train, tests, target, task):
    X, y = train.drop(columns=[target]), train[target]
    if task == "regression":
        m = HistGradientBoostingRegressor(random_state=0, categorical_features="from_dtype").fit(X, y)
        return [root_mean_squared_error(t[target], m.predict(t.drop(columns=[target]))) for t in tests]
    m = HistGradientBoostingClassifier(random_state=0, categorical_features="from_dtype").fit(X, y)
    return [roc_auc_score(t[target], m.predict_proba(t.drop(columns=[target]))[:, 1]) for t in tests]


def gain(new, ref, task):
    return (ref - new) / ref if task == "regression" else (new - ref) / ref


def main():
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        meta = json.loads((d / "truth.json").read_text())
        target, task = meta["target"], meta["task"]
        q, qt, ft = (pd.read_csv(d / f) for f in ("Q.csv", "Q_test.csv", "full_test.csv"))
        cands = {c: pd.read_csv(d / "cand" / f"{c}.csv") for c in meta["candidates"]}
        frames = prepare([q, qt, ft] + list(cands.values()), target)
        q, qt, ft, cands = frames[0], frames[1], frames[2], dict(zip(cands, frames[3:]))
        ref_q, ref_f = score(q, [qt, ft], target, task)
        print(f"\n{d.name} ({'RMSE' if task == 'regression' else 'AUC'}): Q alone  Q_test {ref_q:.4g}  full_test {ref_f:.4g}")
        for c, t in cands.items():
            u = pd.concat([q, t], ignore_index=True)
            s_q, s_f = score(u, [qt, ft], target, task)
            us = pd.concat([q.assign(S=0), t.assign(S=1)], ignore_index=True)
            (s_qs,) = score(us, [qt.assign(S=0)], target, task)
            row = {"base": d.name, "candidate": c, "metric": "RMSE" if task == "regression" else "AUC",
                   "Q_only_Qtest": ref_q, "Q_only_fulltest": ref_f, "QT_Qtest": s_q, "QT_fulltest": s_f, "QTS_Qtest": s_qs,
                   "gain_Qtest": gain(s_q, ref_q, task), "gain_fulltest": gain(s_f, ref_f, task),
                   "gain_Qtest_withS": gain(s_qs, ref_q, task)}
            rows.append(row)
            print(f"  {c:10s} gain on Q_test {row['gain_Qtest']:+.1%}  on full_test {row['gain_fulltest']:+.1%}  "
                  f"with S on Q_test {row['gain_Qtest_withS']:+.1%}")
    pd.DataFrame(rows).to_csv(RES / "utility.csv", index=False)


if __name__ == "__main__":
    main()
