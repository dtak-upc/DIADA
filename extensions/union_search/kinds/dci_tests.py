"""
How much do DCI's linear assumption and its settings matter? Synthetic tables where the changed pair is known, 6 columns, 2000 rows each.
Columns: a -> x, a -> w, x -> y unless the case says otherwise, plus two unrelated columns.

  settings: default (alpha_ug 1.0, what others.py ran), weak (alpha_ug 0.1), stability (the authors' stability selection, 10 bootstraps).
  ours: others.m_ours, for reference.

Run with:  python dci_tests.py <out_csv> <seed>
           python dci_tests.py table <data_dir> <out_csv> <setting> [table]   hold-out or CaDrift directories, read as in others.m_dci
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

import others
from generate import edges

N = 2000


def base(rng, n, ashift=0.0, ascale=1.0):
    a = rng.normal(size=n) * ascale + ashift
    return a, 0.7 * a + rng.normal(size=n), 0.7 * a + rng.normal(size=n)


def table(rng, f, n=N, **root):
    a, x, w = base(rng, n, **root)
    return pd.DataFrame(dict(a=a, x=x, w=w, y=f(x, w, rng.normal(size=n)), u1=rng.normal(size=n), u2=rng.normal(size=n)))


LINE = lambda x, w, e: 0.8 * x + e
CASES = {  # name: family, truth, Q's y, T's y, change in the root a
    "same": ("control", "same", LINE, LINE, {}),
    "slope_doubled": ("linear", "relation", LINE, lambda x, w, e: 1.6 * x + e, {}),
    "slope_flipped": ("linear", "relation", LINE, lambda x, w, e: -0.8 * x + e, {}),
    "slope_halved": ("linear", "relation", LINE, lambda x, w, e: 0.4 * x + e, {}),
    "link_added": ("linear", "relation", LINE, lambda x, w, e: 0.8 * x + 0.8 * w + e, {}),
    "link_removed": ("linear", "relation", LINE, lambda x, w, e: e, {}),
    "level_shift": ("mean", "relation", LINE, lambda x, w, e: 0.8 * x + 1.0 + e, {}),
    "root_shift": ("values", "values", LINE, LINE, dict(ashift=1.5)),
    "root_spread": ("values", "values", LINE, LINE, dict(ascale=2.0)),
    "square_flipped": ("nonlinear", "relation", lambda x, w, e: 0.6 * x ** 2 + e, lambda x, w, e: -0.6 * x ** 2 + e, {}),
    "line_to_square": ("nonlinear", "relation", LINE, lambda x, w, e: 0.6 * x ** 2 + e, {}),
    "line_to_steps": ("nonlinear", "relation", LINE, lambda x, w, e: 1.5 * np.sin(2.5 * x) + e, {}),
    "product_flipped": ("nonlinear", "relation", lambda x, w, e: 0.6 * x * w + e, lambda x, w, e: -0.6 * x * w + e, {}),
}


def scaled(q, t):
    s = pd.concat([q, t]).std()
    return (q / s).values, (t / s).values


def run_dci(q, t, **kw):
    dci = others.load_dci()
    x, y = scaled(q, t)
    return np.array(dci(x, y, verbose=0, max_set_size=3, **kw))


def run_stable(q, t):
    others.load_dci()
    from causaldag.structure_learning.difference import difference_dag as dd
    x, y = scaled(q, t)
    out = dd.dci_stability_selection(x, y, max_set_size=3, n_bootstrap_iterations=10, verbose=0, random_state=0)
    return np.array(out[0] if isinstance(out, tuple) else out)


def read(adj, cols):
    pairs = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i + 1, len(cols)) if adj[i, j] != 0 or adj[j, i] != 0]
    return "+".join(f"{a}|{b}" for a, b in pairs)


def main(out_csv, seed):
    rows = []
    for name, (family, truth, fq, ft, xkw) in CASES.items():
        rng = np.random.default_rng(1000 * seed + list(CASES).index(name))
        q, t = table(rng, fq), table(rng, ft, **xkw)
        cols = list(q.columns)
        runs = dict(default=lambda: read(run_dci(q, t, alpha_ug=1.0), cols), weak=lambda: read(run_dci(q, t, alpha_ug=0.1), cols))
        if seed == 0:
            runs["stability"] = lambda: read(run_stable(q, t), cols)
        for setting, f in runs.items():
            t0 = time.time()
            try:
                found = f()
            except Exception as e:
                found = "error " + repr(e)[:120]
            rows.append(dict(case=name, family=family, truth=truth, seed=seed, method="dci_" + setting, found=found, seconds=round(time.time() - t0, 2)))
        t0 = time.time()
        res = others.m_ours(q, t, dict(rng=np.random.default_rng(seed), q_edges=lambda z: edges(z)))
        rows.append(dict(case=name, family=family, truth=truth, seed=seed, method="ours", found=res["answer"] + ": " + "+".join(res["columns"]), seconds=round(time.time() - t0, 2)))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(name, flush=True)


def answer(adj, q, t):
    """The reading of others.m_dci."""
    a, b = others.usable(q, t)
    x, y = scaled(a, b)
    pairs = [(i, j) for i in range(adj.shape[0]) for j in range(i + 1, adj.shape[0]) if adj[i, j] != 0 or adj[j, i] != 0]
    if not pairs:
        return "no_relation_change", ""
    sig = [(others.pcorr_sig(x, i, j), others.pcorr_sig(y, i, j)) for i, j in pairs]
    names = "+".join(sorted({a.columns[k] for p in pairs for k in p}))
    if any(st and not sq for sq, st in sig):
        return "relationship", names
    return ("none" if all(sq and not st for sq, st in sig) else "variation"), names


def tables(data, out_csv, setting, only=None):
    rows = []
    for d in sorted(p for p in Path(data).iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.load(open(d / "meta.json"))
        if only and meta["base"] != only:
            continue
        for name, truth in meta["candidates"].items():
            own = d / f"q_{name}.csv"
            q, t = pd.read_csv(own if own.exists() else d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            a, b = others.usable(q, t)
            t0 = time.time()
            try:
                adj = run_stable(a, b) if setting == "stability" else run_dci(a, b, alpha_ug=float(setting))
                res, cols = answer(adj, q, t)
            except Exception as e:
                res, cols = "error", repr(e)[:150]
            rows.append(dict(base=meta["base"], seed=meta["seed"], candidate=name, truth=truth, y=meta["y"], nodes="+".join(meta.get("nodes", [])), setting=setting, answer=res, columns=cols, seconds=round(time.time() - t0, 2)))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(d.name, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        tables(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
    else:
        main(sys.argv[1], int(sys.argv[2]))
