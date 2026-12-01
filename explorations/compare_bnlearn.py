"""
DIADA vs. other dependency / causal-structure methods on small bnlearn networks, for effectiveness
and efficiency, on the same data and machine.

Data: asia, sachs, child, insurance, alarm (data/benchmarks/bnlearn), 20,000 rows each (pgmpy
forward sampling, seed 0; the same samples as explorations/ground_truth_bnlearn.py).

Methods (each in its own process, one at a time, single-threaded, TIMEOUT seconds; the time is the
method's own call, with its libraries imported and the data in memory before the clock starts):
  DIADA V0           published DIADA: diada.core.LIMA (= the jar), edges with soundness > 4
  DIADA V2 fixed     V1 (two-sided test) + V2 triangle splits, one sample of 2^20 pairs
  DIADA V2 seq       V1 + V2 with sequential tests (no give-up)
  DIADA V2 exact     V1 + V2 with full counts and row-level uncertainty (explorations/v2_exact.py)
  G-test pairs       G-test of independence on every pair, Bonferroni alpha 0.01 / #pairs
  G-test level 1     G-test pairs, then drop A-C if A and C are independent (G-test, alpha 0.01)
                     given some single current neighbour of A or C (PC-stable limited to depth 1)
  PC-stable          causal-learn, chi-square tests, alpha 0.01
  MMPC               pgmpy, max-min parents and children, alpha 0.01 (the skeleton)
  Chow-Liu           pgmpy TreeSearch, maximum mutual-information spanning tree
  FD exact / AFD 5% / AFD 10%   one-column (approximate) functional dependencies X -> Y with
                     g3 error <= 0 / 0.05 / 0.10, where Y is not itself near-constant (g3 of the
                     empty left side > the threshold); an edge if either direction holds

Scores against the network (explorations/ground_truth_bnlearn.py computes the truths):
  dependence   precision = found pairs that are dependent in the network; recall = clearly
               dependent pairs (exact link >= 0.05) found
  direct links precision / recall / F1 against the network's arcs (direction ignored)

Run with:  python explorations/compare_bnlearn.py [--networks asia ...]
Writes results/ground_truth/compare/{runs.csv, runs.json}
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from diada import paths

OUT = paths.RESULTS_DIR / "ground_truth" / "compare"
TIMEOUT = 600
NETWORKS = ["asia", "sachs", "child", "insurance", "alarm"]
METHODS = ["DIADA V0", "DIADA V2 fixed", "DIADA V2 seq", "DIADA V2 exact", "DIADA V3 exact", "G-test pairs", "G-test level 1", "PC-stable", "MMPC", "Chow-Liu",
           "FD exact", "AFD 5%", "AFD 10%"]
HERE = Path(__file__).parent


def sample(name: str, rows: int = 20000):
    sys.path.insert(0, str(HERE))
    from ground_truth_bnlearn import load
    from pgmpy.sampling import BayesianModelSampling
    model, _ = load(name)
    nodes = sorted(model.nodes())
    return BayesianModelSampling(model).forward_sample(size=rows, seed=0, show_progress=False)[nodes].astype(str), nodes


# ---------------------------------------------------------------- plain statistical baselines

def g_test(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> float:
    """p-value of the G-test of independence of x and y (given z: summed over the strata of z)"""
    if z is None:
        z = np.zeros(len(x), dtype=np.int64)
    nx, ny, nz = x.max() + 1, y.max() + 1, z.max() + 1
    t = np.bincount((z * nx + x) * ny + y, minlength=nz * nx * ny).reshape(nz, nx, ny).astype(float)
    g, dof = 0.0, 0
    for s in t:
        if s.sum() == 0:
            continue
        r, c = s.sum(1), s.sum(0)
        e = np.outer(r, c) / s.sum()
        m = s > 0
        g += 2 * (s[m] * np.log(s[m] / e[m])).sum()
        dof += max(0, ((r > 0).sum() - 1) * ((c > 0).sum() - 1))
    return 1.0 if dof == 0 else float(chi2.sf(g, dof))


def g_pairs(codes: dict, alpha: float) -> set:
    cols = list(codes)
    pairs = list(itertools.combinations(cols, 2))
    return {frozenset(p) for p in pairs if g_test(codes[p[0]], codes[p[1]]) < alpha / len(pairs)}


def g_level1(codes: dict, alpha: float = 0.01) -> set:
    edges = g_pairs(codes, alpha)
    adj = {c: {d for e in edges if c in e for d in e if d != c} for c in codes}  # neighbours before the level (stable)
    keep = set()
    for e in edges:
        a, c = sorted(e)
        if not any(g_test(codes[a], codes[c], codes[b]) >= alpha for b in (adj[a] | adj[c]) - {a, c}):
            keep.add(e)
    return keep


def g3(x: np.ndarray, y: np.ndarray) -> float:
    """g3 error of x -> y: the share of rows to remove so that x determines y"""
    t = np.bincount(x * (y.max() + 1) + y, minlength=(x.max() + 1) * (y.max() + 1)).reshape(x.max() + 1, -1)
    return 1 - t.max(1).sum() / len(x)


def fds(codes: dict, eps: float) -> set:
    zero = {c: np.zeros(len(v), dtype=np.int64) for c, v in codes.items()}
    out = set()
    for x, y in itertools.permutations(codes, 2):
        if g3(zero[y], codes[y]) > eps and g3(codes[x], codes[y]) <= eps:
            out.add(frozenset((x, y)))
    return out


# ---------------------------------------------------------------- one method, in its own process

def worker(name: str, method: str) -> None:
    df, nodes = sample(name)
    codes = {c: pd.factorize(df[c])[0].astype(np.int64) for c in nodes}
    # every import before the clock starts (importing scipy / causal-learn / pgmpy estimators / DIADA takes ~0.7 s)
    from causallearn.search.ConstraintBased.PC import pc
    from pgmpy.estimators import MmhcEstimator, TreeSearch
    import sequential_split
    import v2_exact
    import v2_split
    from diada.core.dataset_builder import build_soundness_graph
    from v1_two_sided import run
    start = time.perf_counter()
    if method.startswith("DIADA"):
        r = run(df, two_sided=method != "DIADA V0", seed=42)
        g = build_soundness_graph(r["soundness"], threshold=4)
        if method != "DIADA V0":
            if method == "DIADA V2 fixed":
                v = v2_split.run_v2(r["lima"], g)
            elif method == "DIADA V2 exact":
                v = v2_exact.run_v2(r["lima"], g)
            elif method == "DIADA V3 exact":
                v = v2_exact.run_v2_v3(r["lima"], g)["v2"]  # V3 removes no edge: the graph is V2's, the time includes V3
            else:
                v = sequential_split.run_v2_v3(r["lima"], g)["v2"]
            g = v["graph"]
        edges = {frozenset(e) for e in g.edges}
    elif method == "G-test pairs":
        edges = g_pairs(codes, 0.01)
    elif method == "G-test level 1":
        edges = g_level1(codes)
    elif method == "PC-stable":
        data = np.column_stack([codes[c] for c in nodes])
        gr = pc(data, alpha=0.01, indep_test="chisq", stable=True, show_progress=False).G.graph
        edges = {frozenset((nodes[i], nodes[j])) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if gr[i, j] or gr[j, i]}
    elif method == "MMPC":
        skel = MmhcEstimator(df).mmpc(significance_level=0.01)
        edges = {frozenset(e) for e in skel.edges()}
    elif method == "Chow-Liu":
        edges = {frozenset(e) for e in TreeSearch(df, n_jobs=1).estimate(estimator_type="chow-liu", show_progress=False).edges()}
    else:
        edges = fds(codes, {"FD exact": 0.0, "AFD 5%": 0.05, "AFD 10%": 0.10}[method])
    seconds = time.perf_counter() - start
    print(json.dumps(dict(seconds=seconds, edges=[sorted(e) for e in edges])))


def scores(name: str, edges: list) -> dict:
    pairs = pd.read_csv(paths.RESULTS_DIR / "ground_truth" / "bnlearn" / "pairs.csv")
    pairs = pairs[pairs.network == name]
    key = lambda a, c: frozenset((a, c))
    dep = {key(r.a, r.c) for r in pairs.itertuples() if r.dependent}
    strong = {key(r.a, r.c) for r in pairs.itertuples() if r.dependent and r.link >= 0.05}
    adj = {key(r.a, r.c) for r in pairs.itertuples() if r.adjacent}
    found = {frozenset(e) for e in edges}
    p, r = len(found & adj) / max(1, len(found)), len(found & adj) / max(1, len(adj))
    return dict(edges=len(found), dep_precision=round(len(found & dep) / max(1, len(found)), 3),
                dep_recall_strong=round(len(found & strong) / max(1, len(strong)), 3),
                link_precision=round(p, 3), link_recall=round(r, 3), link_f1=round(2 * p * r / (p + r), 3) if p + r else 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", nargs="*", default=NETWORKS)
    parser.add_argument("--methods", nargs="*", default=METHODS)
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(HERE))
        worker(*args.worker)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("CAUSAL_LEARN_PATH", ""), os.environ.get("PYTHONPATH", "")])))
    rows = []
    for name in args.networks:
        for method in args.methods:
            row = dict(network=name, method=method)
            try:
                res = subprocess.run([sys.executable, __file__, "--worker", name, method], capture_output=True, text=True,
                                     timeout=TIMEOUT, env=env)
                out = json.loads(res.stdout.strip().splitlines()[-1])
                row.update(seconds=round(out["seconds"], 3), **scores(name, out["edges"]))
            except subprocess.TimeoutExpired:
                row.update(seconds=f">{TIMEOUT}")
            except Exception as e:
                row.update(seconds="error", error=(res.stderr if "res" in dir() else str(e))[-300:])
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
            print(row, flush=True)


if __name__ == "__main__":
    main()
