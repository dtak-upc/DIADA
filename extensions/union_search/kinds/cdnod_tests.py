"""
CD-NOD under each of its independence tests. The comparison in others.py runs it with the G-test on 5 buckets, which is not the
kernel test (KCI) the method recommends and whose cost grows with the cube of the rows. Two questions:

  python cdnod_tests.py scale <data_dir> <out_csv>    seconds as rows grow, per test
  python cdnod_tests.py quality <data_dir> <out_csv> <table> [rows]   the answers per test on the same rows, same reading as others.py

Answers: no neighbour of S: same. A neighbour of S with a parent of its own: relation. Otherwise: values.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import types
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
EXT = HERE.parent / "external"
LIMIT = 300
TESTS = ("gsq", "fisherz", "kci")
HARD = ["T1", "T2", "T3_level", "T3_flip", "T3_weak", "T4_blend", "T4_swap", "T5"]


def prepare(q, t, test, rows, seed=0):
    """The same rows for every test: buckets for the G-test, standardised values for the others."""
    q, t = q.sample(min(rows // 2, len(q)), random_state=seed), t.sample(min(rows // 2, len(t)), random_state=seed)
    u = pd.concat([q, t], ignore_index=True)
    u = pd.DataFrame({c: (u[c] if pd.api.types.is_numeric_dtype(u[c]) else pd.factorize(u[c])[0]) for c in u.columns}).astype(float)
    keep = [c for c in u.columns if u[c].nunique() > 1]
    s = np.r_[np.zeros(len(q)), np.ones(len(t))].astype(int).reshape(-1, 1)
    if test == "gsq":
        data = np.column_stack([pd.qcut(u[c], 5, labels=False, duplicates="drop") if u[c].nunique() > 5 else pd.factorize(u[c])[0] for c in keep])
        return np.nan_to_num(data).astype(int), s, keep
    x = u[keep].fillna(u[keep].mean())
    return ((x - x.mean()) / x.std()).values, s, keep


def discover(data, s, test, conn):
    sys.path.append(str(EXT / "pydeps"))
    sys.modules.setdefault("momentchi2", types.SimpleNamespace(hbe=None, lpb4=None, sw=None, wf=None))  # only for approx=False
    from causallearn.search.ConstraintBased.CDNOD import cdnod
    t0 = time.time()
    g = cdnod(data, s, alpha=0.01, indep_test=test, show_progress=False).G.graph
    conn.send((g, time.time() - t0))


def limited(data, s, test, limit=LIMIT):
    a, b = mp.Pipe(False)
    p = mp.Process(target=discover, args=(data, s, test, b))
    p.start()
    b.close()
    try:
        if a.poll(limit):
            return a.recv()
        return None, limit
    except EOFError:
        return "error", 0.0
    finally:
        p.terminate()
        p.join()


def read(g, keep):
    if g is None or isinstance(g, str):
        return "timeout" if g is None else "error", ""
    n = len(keep)
    near = [i for i in range(n) if g[i, n] != 0]
    has_parent = [j for j in near if any(g[j, i] == 1 and g[i, j] == -1 for i in range(n))]
    return ("same" if not near else "relation" if has_parent else "values"), "+".join(keep[j] for j in near)


def scale(data, out_csv):
    d = Path(data) / "students_0"
    q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / "T3_level.csv")
    rows, stopped = [], set()
    for n in (250, 500, 1000, 2000, 4000, 6000):
        for test in TESTS:
            if test in stopped:
                continue
            x, s, keep = prepare(q, t, test, n)
            g, sec = limited(x, s, test)
            rows.append(dict(test=test, rows=len(x), seconds=round(sec, 2), answer=read(g, keep)[0]))
            if g is None:
                stopped.add(test)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(rows[-1], flush=True)


def quality(data, out_csv, table, n=500):
    d = Path(data) / f"{table}_0"
    meta = json.load(open(d / "meta.json"))
    rows = []
    for name in HARD:
        q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / f"{name}.csv")
        for test in TESTS:
            x, s, keep = prepare(q, t, test, n)
            g, sec = limited(x, s, test)
            answer, cols = read(g, keep)
            rows.append(dict(base=table, candidate=name, truth=meta["candidates"][name], y=meta["y"], test=test, rows=len(x), answer=answer, columns=cols, seconds=round(sec, 2)))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(table, name, test, answer, round(sec, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "scale":
        scale(sys.argv[2], sys.argv[3])
    else:
        quality(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 500)
