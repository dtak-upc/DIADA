"""
Causal Explanation of Concept Drift (Komnick et al.), Algorithm 1, on our candidates and on CaDrift.

  G = causal discovery with time as a causeless node. C = children of time. P = other parents of C. A = ancestors of C.

The paper uses PC from causal-learn with the G-test. Their repository is a general framework and was not run. Here PC comes through causal-learn's
CD-NOD with S as the time node, which keeps S causeless, at PC's default alpha of 0.05. Any neighbour of S counts as a child, since S has no causes.
Parents and ancestors follow directed edges only, and undirected edges are counted apart.

Run with:  python komnick.py <data_dir> <out_csv> [tables]
"""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent / "external" / "pydeps"))
sys.modules.setdefault("momentchi2", types.SimpleNamespace(hbe=None, lpb4=None, sw=None, wf=None))
from causallearn.search.ConstraintBased.CDNOD import cdnod


def explain(q, t):
    u = pd.concat([q, t], ignore_index=True)
    u = pd.DataFrame({c: (u[c] if pd.api.types.is_numeric_dtype(u[c]) else pd.factorize(u[c])[0]) for c in u.columns}).astype(float)
    keep = [c for c in u.columns if u[c].nunique() > 1]
    data = np.column_stack([pd.qcut(u[c], 5, labels=False, duplicates="drop") if u[c].nunique() > 5 else pd.factorize(u[c])[0] for c in keep])
    s = np.r_[np.zeros(len(q)), np.ones(len(t))].astype(int).reshape(-1, 1)
    g = cdnod(np.nan_to_num(data).astype(int), s, alpha=0.05, indep_test="gsq", show_progress=False).G.graph
    n = len(keep)
    parents = {j: {i for i in range(n) if g[j, i] == 1 and g[i, j] == -1} for j in range(n)}
    children = {j for j in range(n) if g[j, n] != 0}
    other = set().union(*[parents[j] for j in children]) - children if children else set()
    ancestors, todo = set(), list(children)
    while todo:
        for i in parents[todo.pop()]:
            if i not in ancestors:
                ancestors.add(i)
                todo.append(i)
    undirected = sum(1 for j in children for i in range(n) if g[j, i] == -1 and g[i, j] == -1)
    names = lambda ids: "+".join(keep[i] for i in sorted(ids))
    return dict(C=names(children), P=names(other), A=names(ancestors - children), undirected_at_C=undirected)


def main(data, out_csv, tables):
    rows = []
    for d in sorted(p for p in Path(data).iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.load(open(d / "meta.json"))
        if tables and meta["base"] not in tables:
            continue
        for name, truth in meta["candidates"].items():
            own = d / f"q_{name}.csv"
            q, t = pd.read_csv(own if own.exists() else d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            t0 = time.time()
            res = explain(q, t)
            rows.append(dict(base=meta["base"], seed=meta["seed"], candidate=name, truth=truth, y=meta["y"], x=meta["x"], nodes="+".join(meta.get("nodes", [])), seconds=round(time.time() - t0, 2), **res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(d.name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)
