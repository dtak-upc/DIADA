"""
DoWhy for E1, in the union_ext environment: its mechanism change test (dowhy.gcm.distribution_change.mechanism_change_test,
kernel tests, as distribution_change uses) on every node of the graph PC learned on Q and T pooled (meta.json, from e1.py).
No target is needed this way, which is the joint form of Budhathoki et al.; DoWhy's per-target attribution is not used.
Rows: up to 1,000 per table, for the kernel tests' cost. p-values corrected by Benjamini-Hochberg at 0.05, as DoWhy does.

Reading: no changed mechanism = same; only nodes without parents changed = values; any other = relation.

Run with:  python e1_dowhy.py <data_dir> <out_csv> [source,source|-] [part/parts|-] [seed,seed]
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROWS = 1000


def bh(p, alpha=0.05):
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    passed = np.zeros(len(p), dtype=bool)
    below = np.where(ranked <= alpha)[0]
    if len(below):
        passed[order[: below.max() + 1]] = True
    return passed


def changed_mechanisms(q, t, edges, seed):
    from dowhy.gcm.distribution_change import mechanism_change_test
    np.random.seed(seed)
    cols = [c for c in q.columns if pd.concat([q[c], t[c]]).nunique() > 1]
    u = pd.concat([q[cols], t[cols]], ignore_index=True)
    u = pd.DataFrame({c: (u[c] if pd.api.types.is_numeric_dtype(u[c]) else pd.Series(pd.factorize(u[c])[0])) for c in cols}).astype(float)
    u = (u - u.mean()) / u.std().replace(0, 1)
    a, b = u.iloc[: len(q)], u.iloc[len(q):]
    a, b = a.sample(min(ROWS, len(a)), random_state=seed), b.sample(min(ROWS, len(b)), random_state=seed)
    parents = {c: [p for p, ch in edges if ch == c and p in cols] for c in cols}
    pv = []
    for c in cols:
        par = parents[c]
        pv.append(mechanism_change_test(a[c].values, b[c].values, a[par].values if par else None, b[par].values if par else None))
    hit = [c for c, ok in zip(cols, bh(pv)) if ok]
    roots = {c for c in cols if not parents[c]}
    answer = "same" if not hit else "values" if all(c in roots for c in hit) else "relation"
    return answer, "+".join(hit)


def main(data, out_csv, sources=None, part=None, seeds=None):
    rows = []
    dirs = sorted(p for p in Path(data).iterdir() if (p / "meta.json").exists())
    if part:
        k, n = map(int, part.split("/"))
        dirs = dirs[k::n]
    for d in dirs:
        meta = json.load(open(d / "meta.json"))
        if sources and meta["source"] not in sources or seeds and str(meta["seed"]) not in seeds:
            continue
        for name, truth in meta["candidates"].items():
            own = d / f"q_{name}.csv"
            q, t = pd.read_csv(own if own.exists() else d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            t0 = time.time()
            try:
                answer, cols = changed_mechanisms(q, t, meta["graphs"][name], int(meta["seed"]))
            except Exception as e:
                answer, cols = "error", repr(e)[:150]
            rows.append(dict(method="dowhy", setting="learned graph", source=meta["source"], case=d.name, base=meta["base"], seed=meta["seed"],
                             candidate=name, truth=truth, y=meta["y"], nodes="+".join(meta.get("nodes", [])), seconds=round(time.time() - t0, 2),
                             answer=answer, columns=cols))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(d.name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] != "-" else None,
         sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None, sys.argv[5].split(",") if len(sys.argv) > 5 else None)
