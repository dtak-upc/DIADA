"""
Run the method over base tables and seeds, one process per (base, seed).

Run with:  python extensions/union_search/kinds/run_ours.py dev2      (v2 tuning: all tables seen so far; seeds 0-2)
           python extensions/union_search/kinds/run_ours.py holdout   (v2 frozen: tables never used; seeds 0-4)
Writes extensions/union_search/kinds/results/ours_<split>.csv and ours_<split>_pairs.csv
(ours_dev and ours_test are the runs of the first version, kept: results/method_frozen_v1.py, results/FROZEN_v1.txt)
"""

from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from generate import DEV, HARD, HOLDOUT, KINDS, TEST, build, edges  # noqa: E402
from method import characterise  # noqa: E402

RES = HERE / "results"


def job(args):
    base, seed = args
    r = build(base, seed, strict=True)
    if r is None:
        return [], []
    q, rng = r["q"], np.random.default_rng(5000 + seed)
    qe = edges(q)
    xy = tuple(sorted((r["x"], r["y"])))
    rows, pairs = [], []
    for name, t in r["cands"].items():
        p = characterise(q, t, rng, q_edges=qe)
        truth = {**KINDS, **HARD}[name]
        rows.append(dict(base=base, seed=seed, candidate=name, truth=truth, hard=name in HARD, label=p["label"],
                         labels="+".join(p["labels"]), ok=p["label"] == truth, roots="+".join(p["roots"]),
                         separators="+".join(p["separators"]), shifted=len(p["shifted"]), q_edges=p["q_edges"],
                         t_edges=p["t_edges"], t_alive=p["t_alive"], xy_in_q=xy in qe, x=r["x"], y=r["y"], w=r["w"],
                         seconds=round(p["seconds"], 2)))
        pairs += [dict(base=base, seed=seed, candidate=name, **x) for x in p["pairs"]]
    print(f"{base} seed {seed}: " + " ".join(f"{x['candidate']}={x['label']}" for x in rows if not x["ok"]), flush=True)
    return rows, pairs


def main():
    split = sys.argv[1]
    bases, seeds = (DEV + TEST, range(3)) if split == "dev2" else (HOLDOUT, range(5))
    with Pool(5) as pool:
        res = pool.map(job, [(b, s) for b in bases for s in seeds], chunksize=1)
    RES.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame([x for r, _ in res for x in r])
    rows.to_csv(RES / f"ours_{split}.csv", index=False)
    pd.DataFrame([x for _, p in res for x in p]).to_csv(RES / f"ours_{split}_pairs.csv", index=False)
    main_set = rows[~rows.hard]
    print(pd.crosstab(main_set.candidate, main_set.label))
    print(pd.crosstab(rows[rows.hard].candidate, rows[rows.hard].label))
    print("main accuracy", main_set.ok.mean(), "hard accuracy", rows[rows.hard].ok.mean(), "median s", rows.seconds.median())


if __name__ == "__main__":
    main()
