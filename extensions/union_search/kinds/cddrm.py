"""
CDDRM (Yang et al., Detecting and rationalizing concept drift), Algorithms 1 and 2, written from the paper. Their repository only generates data.

NOTEARS is the linear version of Zheng et al., from memory of the original, not gCastle, the package the paper names: l1 0.1, centred data.
The paper is silent on three settings, chosen here by checking against its STAGGER results in cddrm_check.py: no edge threshold, since its tables
show coefficients of 0.02; the outcome cannot have children, since it reads coefficients from features to the outcome; columns divided by their
standard deviation over both batches. lambda 20, beta 0.05.
Features are shuffled by rows jointly, keeping the outcome. Answers follow Algorithm 2.

Run with:  python cddrm.py check
           python cddrm.py run <data_dir> <out_csv>      one process, one thread
           python cddrm.py full <data_dir> <out_csv> <right|holdout|other>   all candidates of the hold-out tables or CaDrift streams
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
import scipy.linalg as sl
from scipy.optimize import minimize
from scipy.stats import chi2_contingency

LAMBDA, BETA = 20, 0.05
CANDS = ["T1", "T2", "T_saturate", "T3_level", "T3_slope", "T3_flip", "T3_weak", "T4_blend", "T4_swap", "T5"]
TABLES = ["students", "jannis", "miniboone"]


def notears(X, l1=0.1, thresh=0.0, max_iter=30, h_tol=1e-8, rho_max=1e16, sink=True):
    """Zheng et al. 2018, linear with squared loss. sink: the last column, the outcome, has no children."""
    n, d = X.shape
    X = X - X.mean(0)
    cov = X.T @ X / n

    def h_of(W):
        E = sl.expm(W * W)
        return np.trace(E) - d, E.T * W * 2

    def fun(w, rho, alpha):
        W = w.reshape(d, d)
        R = cov @ (np.eye(d) - W)
        loss = 0.5 * np.trace((np.eye(d) - W).T @ R)
        h, gh = h_of(W)
        return loss + 0.5 * rho * h * h + alpha * h + l1 * np.abs(w).sum(), (-R + (rho * h + alpha) * gh).ravel() + l1 * np.sign(w)

    w, rho, alpha, h = np.zeros(d * d), 1.0, 0.0, np.inf
    bounds = [(0, 0) if i == j or (sink and i == d - 1) else (None, None) for i in range(d) for j in range(d)]
    for _ in range(max_iter):
        while rho < rho_max:
            sol = minimize(fun, w, args=(rho, alpha), jac=True, method="L-BFGS-B", bounds=bounds)
            h_new = h_of(sol.x.reshape(d, d))[0]
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        w, h = sol.x, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    W = w.reshape(d, d)
    W[np.abs(W) < thresh] = 0
    return W


def causal_vector(coe, base):
    m = len(coe)
    w = [LAMBDA + 1] + [2 + (m - k) * (LAMBDA - 1) / (m - 1) for k in range(2, m + 1)]
    d = np.abs(coe) - np.abs(base)
    rank = np.empty(m, dtype=int)
    rank[np.argsort(-d, kind="stable")] = np.arange(m)
    return np.array([w[rank[j]] if d[j] > 0 and ((coe[j] >= 0 and base[j] >= 0) or (coe[j] <= 0 and base[j] <= 0)) else 1.0 for j in range(m)])


def rationalise(v0, v1, names):
    p = chi2_contingency(np.vstack([v0, v1]))[1] if not np.array_equal(v0, v1) else 1.0
    drift = p < BETA
    t1 = [names[j] for j in range(len(names)) if v0[j] != 1 and v1[j] == 1]
    t2 = [names[j] for j in range(len(names)) if v0[j] == 1 and v1[j] != 1]
    t3 = [names[j] for j in range(len(names)) if np.argsort(v0)[j] != np.argsort(v1)[j]]
    t4 = not t1 and not t2
    return dict(p=round(float(p), 4), drift=bool(drift), type1="+".join(t1), type2="+".join(t2), type3=len(t3), type4=t4)


def cddrm(q, t, y, seed=0, scale=True):
    u = pd.concat([q, t], ignore_index=True)
    u = pd.DataFrame({c: (u[c] if pd.api.types.is_numeric_dtype(u[c]) else pd.factorize(u[c])[0]) for c in u.columns}).astype(float).fillna(0)
    u = u.loc[:, u.nunique() > 1]
    u = u / u.std() if scale else u
    a, b = u.iloc[: len(q)].reset_index(drop=True), u.iloc[len(q):].reset_index(drop=True)
    names = [c for c in u.columns if c != y]
    order = names + [y]
    rng = np.random.default_rng(seed)
    vectors = []
    for part in (a, b):
        coe = notears(part[order].values)[:-1, -1]
        shuffled = part[order].values.copy()
        shuffled[:, :-1] = shuffled[rng.permutation(len(part)), :-1]
        base = notears(shuffled)[:-1, -1]
        vectors.append(causal_vector(coe, base))
    return rationalise(vectors[0], vectors[1], names)


def check():
    v0, v1 = causal_vector(np.array([.23, .49, .02]), np.array([.05, .03, .04])), causal_vector(np.array([.89, .47, .08]), np.array([.06, .02, .03]))
    print("paper's example:", v0, v1, "p =", round(chi2_contingency(np.vstack([v0, v1]))[1], 3), rationalise(v0, v1, list("abc")))
    # every slope doubled: the same causes in the same order
    coe, base = np.array([.3, .6, .9, 0.]), np.zeros(4)
    print("all slopes doubled:", causal_vector(coe, base), causal_vector(2 * coe, base), rationalise(causal_vector(coe, base), causal_vector(2 * coe, base), list("abcd")))


def run(data, out_csv):
    from support_tests import CASES, make
    rows = []
    for table in TABLES:
        d = Path(data) / f"{table}_0"
        meta = json.load(open(d / "meta.json"))
        for name in CANDS:
            q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            own = d / f"q_{name}.csv"
            q = pd.read_csv(own) if own.exists() else q
            t0 = time.time()
            res = cddrm(q, t, meta["y"])
            rows.append(dict(group=table, case=name, truth=meta["candidates"][name], changed=meta["y"], x=meta["x"], seconds=round(time.time() - t0, 2), **res))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(table, name, res, flush=True)
    for k, (name, (same, qs, ts)) in enumerate(CASES.items()):
        rng = np.random.default_rng(k)
        q, t = make(rng, *qs), make(rng, *ts)
        t0 = time.time()
        res = cddrm(q, t, "y")
        rows.append(dict(group="support", case=name, truth="same mechanism" if same else "changed", changed="y", x="x", seconds=round(time.time() - t0, 2), **res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(name, res, flush=True)


def full(data, out_csv, which):
    rows = []
    for d in sorted(p for p in Path(data).iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.load(open(d / "meta.json"))
        if meta["base"] not in ("drive_diagnosis", "jannis", "mice_protein", "miniboone", "students") and (which in ("other", "holdout") or not meta["base"].startswith("cadrift_")):
            continue
        for name, truth in meta["candidates"].items():
            if truth == "unit":
                continue
            own = d / f"q_{name}.csv"
            q, t = pd.read_csv(own if own.exists() else d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            target = meta["y"]
            if which == "other":  # the column closest to y that is neither of the changed columns
                num = q.apply(lambda c: c if pd.api.types.is_numeric_dtype(c) else pd.factorize(c)[0]).astype(float)
                corr = num.corr(method="spearman")[meta["y"]].abs().drop([c for c in (meta["y"], meta["x"], meta.get("w", "")) if c in num.columns]).dropna()
                target = corr.idxmax()
            t0 = time.time()
            try:
                res = cddrm(q, t, target)
            except Exception as e:
                res = dict(p=None, drift=None, type1="", type2="", type3=None, type4=None, error=repr(e)[:120])
            rows.append(dict(base=meta["base"], seed=meta["seed"], candidate=name, truth=truth, target=target, y=meta["y"], x=meta["x"], w=meta.get("w", ""), nodes="+".join(meta.get("nodes", [])), seconds=round(time.time() - t0, 2), **res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(d.name, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "full":
        full(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run(sys.argv[2], sys.argv[3])
