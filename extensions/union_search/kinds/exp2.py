"""
Experiment 2 (case study) and the downstream test, on house sales (data/base_datasets/house_sales.csv; price is the
log of the sale price).

Q: houses sold in 2014, in the southern half of the area (latitude below the median), with at most 2,500 sqft of
living space. Candidates, each from a population that differs from Q's in a known way:
  same      more houses of Q's population (disjoint from Q)
  2015      the same kind of houses, sold in 2015
  north     2014, the northern half: no latitude in common with Q
  big       2014, south, more than 2,500 sqft: no living area in common with Q
  shuffled  houses of Q's population with every column shuffled on its own
  copy      Q itself, rows shuffled

Case study: union_kinds.characterise on each candidate (seed 0), with a summary per candidate.
Downstream: predict price from the other columns with gradient boosting (sklearn's HistGradientBoostingRegressor),
trained on Q alone, on Q + T, and on Q + T with a column saying which table a row came from ("provenance"); RMSE of
log price on held-out houses of Q's population and of T's. 5 seeds (a seed draws new samples of every population).

Run with:  python exp2.py <out_dir>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import union_kinds as U

DATA = Path(__file__).resolve().parents[3] / "data" / "base_datasets" / "house_sales.csv"
N_TRAIN, N_TEST, SEEDS = 2000, 1000, 5


def populations(d):
    south, small, y14 = d.lat < d.lat.median(), d.sqft_living <= 2500, d.date_year == 0
    return {"Q": y14 & south & small, "2015": ~y14 & south & small, "north": y14 & ~south & small, "big": y14 & south & ~small}


def draw(d, seed):
    """Q's train and test, and per candidate its train and test (None if it has no population of its own)."""
    rng = np.random.default_rng(seed)
    pops = {k: d[m].sample(frac=1, random_state=int(rng.integers(1e6))).reset_index(drop=True) for k, m in populations(d).items()}
    p = pops["Q"]
    q, q_test = p.iloc[:N_TRAIN], p.iloc[N_TRAIN:N_TRAIN + N_TEST]
    rest = p.iloc[N_TRAIN + N_TEST:].reset_index(drop=True)
    cands = {"same": (rest.iloc[:N_TRAIN], q_test)}
    for k in ("2015", "north", "big"):
        x = pops[k]
        n_test = min(N_TEST, len(x) // 3)  # "big" has 1,704 houses: 1,136 to add and 568 to test
        n = min(N_TRAIN, len(x) - n_test)
        cands[k] = (x.iloc[:n], x.iloc[n:n + n_test])
    sh = rest.sample(N_TRAIN, random_state=int(rng.integers(1e6))).apply(lambda c: c.sample(frac=1, random_state=int(rng.integers(1e6))).values)
    cands["shuffled"] = (sh, None)
    cands["copy"] = (q.sample(frac=1, random_state=seed), q_test)
    return q.reset_index(drop=True), q_test, {k: (a.reset_index(drop=True), None if b is None else b.reset_index(drop=True)) for k, (a, b) in cands.items()}


def rmse(model, x, y):
    return float(np.sqrt(np.mean((model.predict(x) - y) ** 2)))


def downstream(q, q_test, t, t_test, seed):
    feats = [c for c in q.columns if c != "price"]
    fit = lambda x, y: HistGradientBoostingRegressor(random_state=seed).fit(x, y)
    out = {}
    m = fit(q[feats], q.price)
    out["Q only"] = (rmse(m, q_test[feats], q_test.price), None if t_test is None else rmse(m, t_test[feats], t_test.price))
    u = pd.concat([q, t], ignore_index=True)
    m = fit(u[feats], u.price)
    out["Q + T"] = (rmse(m, q_test[feats], q_test.price), None if t_test is None else rmse(m, t_test[feats], t_test.price))
    up = u.assign(from_t=np.r_[np.zeros(len(q)), np.ones(len(t))])
    m = fit(up[feats + ["from_t"]], up.price)
    out["Q + T, provenance"] = (rmse(m, q_test[feats].assign(from_t=0.0), q_test.price),
                                None if t_test is None else rmse(m, t_test[feats].assign(from_t=1.0), t_test.price))
    return out


def summary(res):
    labels = pd.Series([l["label"] for l in res["links"]]).value_counts().to_dict()
    return dict(table=res["table"], links=len(res["links"]), **labels)


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA)
    print({k: int(m.sum()) for k, m in populations(d).items()}, flush=True)

    q, q_test, cands = draw(d, 0)
    q_scores = U.scores(q)
    rows, links = [], []
    for k, (t, _) in cands.items():
        t0 = time.time()
        res = U.characterise(q, t, q_scores=q_scores)
        rows.append(dict(candidate=k, rows=len(t), seconds=round(time.time() - t0, 1), **summary(res)))
        for l in res["links"]:
            links.append(dict(candidate=k, **{c: (json.dumps(v) if isinstance(v, dict) else v) for c, v in l.items()}))
        print(k, rows[-1], flush=True)
    pd.DataFrame(rows).fillna(0).to_csv(out / "case_study.csv", index=False)
    pd.DataFrame(links).to_csv(out / "case_study_links.csv", index=False)

    ds = []
    for seed in range(SEEDS):
        q, q_test, cands = draw(d, seed)
        for k, (t, t_test) in cands.items():
            for setup, (on_q, on_t) in downstream(q, q_test, t, t_test, seed).items():
                ds.append(dict(seed=seed, candidate=k, setup=setup, rmse_q_test=on_q, rmse_t_test=on_t))
        print("downstream seed", seed, flush=True)
    pd.DataFrame(ds).to_csv(out / "downstream.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
