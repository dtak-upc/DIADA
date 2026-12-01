"""
Scaling: how DIADA and standard methods behave as the number of rows and of columns grows.

  rows      alarm (37 columns) with 20,000 / 200,000 / 2,000,000 rows
  columns   20,000 rows of child (20), insurance (27), alarm (37), hailfinder (56), win95pts (76),
            andes (223), pigs (441)
  andes     andes (223 columns) with 200,000 and 2,000,000 rows: many columns and many rows together
Data: pgmpy forward sampling of the bnlearn networks (data/benchmarks/bnlearn), seed 0 (2,000,000
rows: four chunks of 500,000, seeds 0-3), stored once as integer codes in --cache.

Methods (each in its own process, one at a time, single-threaded, TIMEOUT seconds; the time is the
algorithm alone: libraries imported and data in memory as integer codes before the clock starts --
for DIADA this leaves out the CSV round trip its pipeline does):
  DIADA V0         LIMA (= the jar), edges with soundness > 4
  DIADA V2 fixed   V1 (two-sided) + V2 triangle splits on one sample of 2^20 pairs
  DIADA V2 exact   V1 + V2 with full counts and row-level uncertainty (explorations/v2_exact.py)
  G-test pairs     G-test on every pair, Bonferroni alpha 0.01 / #pairs
  G-test level 1   + drop A-C if independent given a single neighbour (alpha 0.01)
  PC-stable        causal-learn, chi-square, alpha 0.01

Scores against the network: links (precision / recall / F1 against the arcs, direction ignored)
and dependence precision (found pairs that are d-connected).

Run with:  python explorations/scaling_bnlearn.py [--part rows columns] [--cache DIR]
Writes results/ground_truth/scaling/runs.csv
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from diada import paths

HERE = Path(__file__).parent
OUT = paths.RESULTS_DIR / "ground_truth" / "scaling"
TIMEOUT = 900
METHODS = ["DIADA V0", "DIADA V2 fixed", "DIADA V2 exact", "DIADA V3 exact", "G-test pairs", "G-test level 1", "PC-stable"]
ROWS_SERIES = [("alarm", 20_000), ("alarm", 200_000), ("alarm", 2_000_000)]
COLUMNS_SERIES = [(n, 20_000) for n in ("child", "insurance", "alarm", "hailfinder", "win95pts", "andes", "pigs")]
ANDES_SERIES = [("andes", 200_000), ("andes", 2_000_000)]  # many columns and many rows together
NOT_RUN = {("andes", 2_000_000, "PC-stable"): "not run: ~3 h expected (107 s at 20k rows, linear in rows)"}


def cache_file(cache: Path, name: str, rows: int) -> Path:
    return cache / f"{name}_{rows}.npz"


def prepare(cache: Path, name: str, rows: int) -> None:
    path = cache_file(cache, name, rows)
    if path.exists():
        return
    sys.path.insert(0, str(HERE))
    from ground_truth_bnlearn import load
    from pgmpy.sampling import BayesianModelSampling
    model, _ = load(name)
    nodes = sorted(model.nodes())
    sampler = BayesianModelSampling(model)
    states = {v: [str(x) for x in model.get_cpds(v).state_names[v]] for v in nodes}
    chunk = min(rows, 250_000)
    parts = []
    for i in range(rows // chunk):  # each chunk turned into small integer codes at once, to keep memory low
        df = sampler.forward_sample(size=chunk, seed=i, show_progress=False)[nodes]
        parts.append(np.column_stack([pd.Categorical(df[c].astype(str), categories=states[c]).codes for c in nodes]).astype(np.int16))
        del df
    codes = np.concatenate(parts)
    np.savez(path, codes=codes, nodes=np.array(nodes))


def worker(path: str, method: str) -> None:
    sys.path.insert(0, str(HERE))
    z = np.load(path)
    nodes, codes = [str(n) for n in z["nodes"]], z["codes"]
    cols = {c: np.ascontiguousarray(codes[:, i], dtype=np.int32) for i, c in enumerate(nodes)}
    # every import before the clock starts (importing scipy / causal-learn / DIADA takes ~0.7 s)
    from causallearn.search.ConstraintBased.PC import pc
    from compare_bnlearn import g_level1, g_pairs
    from diada.core.LIMA import Dataset, LIMA
    import v2_exact
    import v2_split
    from v1_two_sided import TwoSidedLIMA
    start = time.perf_counter()
    if method.startswith("DIADA"):
        ds = Dataset(nodes, [cols[c] for c in nodes])
        lima = (LIMA if method == "DIADA V0" else TwoSidedLIMA)(ds, seed=42)
        m = lima.run()
        s = np.maximum(m, m.T)
        g = nx.Graph()
        g.add_nodes_from(nodes)
        g.add_edges_from((nodes[i], nodes[j]) for i, j in zip(*np.nonzero(np.triu(s > 4, 1))))
        if method == "DIADA V2 fixed":
            g = v2_split.run_v2(lima, g)["graph"]
        elif method == "DIADA V2 exact":
            g = v2_exact.run_v2(lima, g)["graph"]
        elif method == "DIADA V3 exact":
            g = v2_exact.run_v2_v3(lima, g)["v2"]["graph"]  # V3 removes no edge: the graph is V2's, the time includes V3
        edges = [sorted(e) for e in g.edges]
    elif method in ("G-test pairs", "G-test level 1"):
        found = g_pairs(cols, 0.01) if method == "G-test pairs" else g_level1(cols)
        edges = [sorted(e) for e in found]
    else:
        gr = pc(codes.astype(np.int64), alpha=0.01, indep_test="chisq", stable=True, show_progress=False).G.graph
        edges = [[nodes[i], nodes[j]] for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if gr[i, j] or gr[j, i]]
    print(json.dumps(dict(seconds=time.perf_counter() - start, edges=edges)))


def scores(name: str, edges: list) -> dict:
    sys.path.insert(0, str(HERE))
    from ground_truth_bnlearn import load
    model, _ = load(name)
    dag = nx.DiGraph(model.edges())
    dag.add_nodes_from(model.nodes())
    arcs = {frozenset(a) for a in model.edges()}
    found = {frozenset(e) for e in edges}
    tp = len(found & arcs)
    p, r = tp / max(1, len(found)), tp / max(1, len(arcs))
    dep = sum(not nx.is_d_separator(dag, {a}, {b}, set()) for a, b in (tuple(e) for e in found))
    return dict(edges=len(found), dep_precision=round(dep / max(1, len(found)), 3), link_precision=round(p, 3),
                link_recall=round(r, 3), link_f1=round(2 * p * r / (p + r), 3) if p + r else 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", nargs="+", default=["rows", "columns"], help="rows, columns, andes")
    parser.add_argument("--methods", nargs="*", default=METHODS)
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_scaling_cache"))
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = (ROWS_SERIES if "rows" in args.part else []) + [j for j in COLUMNS_SERIES if "columns" in args.part and j not in ROWS_SERIES] +         (ANDES_SERIES if "andes" in args.part else [])
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("CAUSAL_LEARN_PATH", ""), os.environ.get("PYTHONPATH", "")])))
    out_path = OUT / "runs.csv"
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {(r["network"], r["rows"], r["method"]) for r in rows}
    for name, n in jobs:
        t0 = time.perf_counter()
        prepare(cache, name, n)
        print(f"{name} {n}: data ready in {time.perf_counter() - t0:.0f}s", flush=True)
        for method in args.methods:
            if (name, n, method) in done:
                continue
            row = dict(network=name, rows=n, method=method)
            if (name, n, method) in NOT_RUN:
                rows.append(dict(row, seconds=NOT_RUN[(name, n, method)]))
                pd.DataFrame(rows).to_csv(out_path, index=False)
                print(rows[-1], flush=True)
                continue
            try:
                res = subprocess.run([sys.executable, __file__, "--worker", str(cache_file(cache, name, n)), method],
                                     capture_output=True, text=True, timeout=TIMEOUT, env=env)
                out = json.loads(res.stdout.strip().splitlines()[-1])
                row.update(seconds=round(out["seconds"], 3), **scores(name, out["edges"]))
            except subprocess.TimeoutExpired:
                row.update(seconds=f">{TIMEOUT}")
            except Exception as e:
                row.update(seconds="error", error=str(e)[-200:])
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_path, index=False)
            print(row, flush=True)


if __name__ == "__main__":
    main()
