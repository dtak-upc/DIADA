"""
PC-stable on top of a dependence screen, and PC-stable on row samples.

Experiment 1  PC-stable restricted to DIADA's graph: the edges DIADA finds are the only candidates;
              PC-stable then runs as usual from level 0 (a chi-square check of each candidate edge,
              which removes DIADA's false dependencies) through its higher levels.
Experiment 2  the same with a plain statistical screen instead of DIADA: G-test on every pair,
              Bonferroni alpha 0.01 / #pairs, on min(rows, SCREEN_ROWS) random rows.
A method "<screen> maxK" stops PC-stable after level K (causal-learn's max_k): "complete max1" tests
every pair, then every pair given one neighbour.
Experiment 3  PC-stable (all candidates) on random row samples of a large table (alarm and andes,
              2,000,000 rows): 20,000 and 200,000 rows.

PC-stable here is causal-learn's skeleton discovery (stable, chi-square, alpha 0.01), copied step by
step so it can start from a given graph instead of the complete one (`pc_from`); from the complete
graph it gives causal-learn's skeleton (checked with --check). Each run in its own process, one at a
time, single-threaded, TIMEOUT seconds; time = screen + PC, data in memory, libraries imported.

Data: bnlearn at 20,000 rows (the samples of explorations/scaling_bnlearn.py) and the students MN
benchmark (explorations/pc_mn_benchmark.py, DIADA's labelling with 10 buckets).

Run with:  python explorations/pc_screened.py [--part screens students samples] [--check]
Writes results/pc_screened/runs.csv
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

from diada import paths

HERE = Path(__file__).parent
OUT = paths.RESULTS_DIR / "pc_screened"
SCRATCH = Path(os.environ.get("DIADA_SCRATCH", "."))
TIMEOUT = 1800
ALPHA = 0.01
SCREEN_ROWS = 20_000
NETWORKS = ["asia", "sachs", "child", "insurance", "alarm", "hailfinder", "win95pts", "andes", "pigs"]
SCREENS = ["complete", "DIADA V0", "DIADA V1", "G-test screen"]
SKIP = {("pigs", "complete"): "causal-learn PC-stable: >900 s (results/ground_truth/scaling)",
        ("students", "complete"): "causal-learn PC-stable: 1,057 s (results/mn_benchmark)"}


def pc_from(data: np.ndarray, start: set, alpha: float = ALPHA, max_depth: int | None = None) -> set:
    """causal-learn's stable skeleton discovery (chi-square), starting from the undirected edges in
    `start` (pairs of column indices) instead of the complete graph. Returns the skeleton's edges."""
    from causallearn.graph.GraphClass import CausalGraph
    from causallearn.utils.cit import CIT
    p = data.shape[1]
    cg = CausalGraph(p)
    cg.set_ind_test(CIT(data, "chisq"))
    for i, j in itertools.combinations(range(p), 2):
        if (i, j) not in start and (j, i) not in start:
            for a, b in ((i, j), (j, i)):
                e = cg.G.get_edge(cg.G.nodes[a], cg.G.nodes[b])
                if e is not None:
                    cg.G.remove_edge(e)
    depth = -1
    while cg.max_degree() - 1 > depth:
        depth += 1
        if max_depth is not None and depth > max_depth:
            break  # causal-learn's max_k
        removal = []
        for x in range(p):
            nx_ = cg.neighbors(x)
            if len(nx_) < depth - 1:
                continue
            for y in nx_:
                rest = np.delete(nx_, np.where(nx_ == y))
                for s in itertools.combinations(rest, depth):
                    if cg.ci_test(x, y, s) > alpha:
                        removal += [(x, y), (y, x)]  # causal-learn keeps testing the other sets (for its sepsets)
        for x, y in set(removal):
            e = cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y])
            if e is not None:
                cg.G.remove_edge(e)
    g = cg.G.graph
    return {(i, j) for i in range(p) for j in range(i + 1, p) if g[i, j] or g[j, i]}


def node_names(name: str, rows: int = 20_000) -> list:
    path = SCRATCH / "mn_cache" / "students_mn.npz" if name == "students" else SCRATCH / "scaling_cache" / f"{name}_{rows}.npz"
    return [str(n) for n in np.load(path)["nodes"]]


def load(name: str, rows: int = 20_000):
    if name == "students":
        z = np.load(SCRATCH / "mn_cache" / "students_mn.npz")
    else:
        z = np.load(SCRATCH / "scaling_cache" / f"{name}_{rows}.npz")
    return [str(n) for n in z["nodes"]], z["codes"]


def screen(method: str, nodes: list, codes: np.ndarray) -> set:
    sys.path.insert(0, str(HERE))
    if method == "complete":
        return set(itertools.combinations(range(len(nodes)), 2))
    if method.startswith("DIADA"):
        from diada.core.LIMA import Dataset, LIMA
        from v1_two_sided import TwoSidedLIMA
        cols = [np.ascontiguousarray(codes[:, i], dtype=np.int32) for i in range(len(nodes))]
        m = (LIMA if method == "DIADA V0" else TwoSidedLIMA)(Dataset(nodes, cols), seed=42).run()
        s = np.maximum(m, m.T)
        return {(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(s > 4, 1)))}
    from compare_bnlearn import g_pairs
    rows = np.random.default_rng(0).choice(len(codes), min(len(codes), SCREEN_ROWS), replace=False)
    sub = {c: codes[rows, i].astype(np.int64) for i, c in enumerate(nodes)}
    index = {c: i for i, c in enumerate(nodes)}
    return {tuple(sorted((index[a], index[b]))) for a, b in (sorted(e) for e in g_pairs(sub, 0.01))}


def worker(name: str, method: str, rows: int) -> None:
    sys.path.insert(0, str(HERE))
    nodes, codes = load(name, rows)
    if method.startswith("sample "):  # experiment 3: PC-stable on a random sample of the rows
        k = int(method.split()[1])
        codes = codes[np.sort(np.random.default_rng(0).choice(len(codes), k, replace=False))]
    data = codes.astype(np.int64)
    import causallearn.utils.cit  # noqa: F401  (imported before the clock)
    import compare_bnlearn  # noqa: F401
    t0 = time.perf_counter()
    max_depth = int(method.split(" max")[1]) if " max" in method else None  # e.g. "complete max1": levels 0 and 1 only
    base = method.split(" max")[0]
    cand = screen("complete" if base.startswith("sample ") else base, nodes, codes)
    t1 = time.perf_counter()
    edges = pc_from(data, cand, max_depth=max_depth)
    t2 = time.perf_counter()
    print(json.dumps(dict(screen_seconds=t1 - t0, pc_seconds=t2 - t1, candidates=len(cand),
                          edges=[[nodes[i], nodes[j]] for i, j in sorted(edges)])))


def scores(name: str, nodes: list, edges: list) -> dict:
    sys.path.insert(0, str(HERE))
    if name == "students":
        from pc_mn_benchmark import scores as s
        return s(nodes, "Target", edges)
    from scaling_bnlearn import scores as s
    return s(name, edges)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", nargs="+", default=["screens", "students", "samples"])
    parser.add_argument("--methods", nargs="*", help="only these methods (e.g. 'complete max1': PC-stable up to level 1)")
    parser.add_argument("--check", action="store_true", help="pc_from on the complete graph == causal-learn's pc")
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], args.worker[1], int(args.worker[2]))
        return
    if args.check:
        from causallearn.search.ConstraintBased.PC import pc
        for name in ("asia", "child", "insurance"):
            nodes, codes = load(name)
            data = codes.astype(np.int64)
            g = pc(data, alpha=ALPHA, indep_test="chisq", stable=True, show_progress=False).G.graph
            ref = {(i, j) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if g[i, j] or g[j, i]}
            mine = pc_from(data, set(itertools.combinations(range(len(nodes)), 2)))
            print(name, "same skeleton:", ref == mine, len(ref), len(mine), flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("CAUSAL_LEARN_PATH", ""), os.environ.get("PYTHONPATH", "")])))
    jobs = []
    if "screens" in args.part:
        jobs += [(n, m, 20_000) for n in NETWORKS for m in SCREENS]
    if "students" in args.part:
        jobs += [("students", m, 0) for m in (args.methods or SCREENS)]
    if "samples" in args.part:
        jobs += [(n, f"sample {k}", 2_000_000) for n in ("alarm", "andes") for k in (20_000, 200_000)]
    out_path = OUT / "runs.csv"
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {(r["dataset"], r["method"], r["rows"]) for r in rows}
    for name, method, n in jobs:
        if (name, method, n) in done:
            continue
        row = dict(dataset=name, method=method, rows=n)
        if (name, method) in SKIP:
            rows.append(dict(row, seconds=SKIP[(name, method)]))
            pd.DataFrame(rows).to_csv(out_path, index=False)
            continue
        try:
            res = subprocess.run([sys.executable, __file__, "--worker", name, method, str(n)], capture_output=True, text=True,
                                 timeout=TIMEOUT, env=env)
            out = json.loads(res.stdout.strip().splitlines()[-1])
            nodes = node_names(name, n or 20_000)
            row.update(seconds=round(out["screen_seconds"] + out["pc_seconds"], 3), screen_seconds=round(out["screen_seconds"], 3),
                       pc_seconds=round(out["pc_seconds"], 3), candidates=out["candidates"], **scores(name, nodes, out["edges"]))
            (OUT / f"edges_{name}_{n}_{method.replace(' ', '_')}.json").write_text(json.dumps(out["edges"]))
        except subprocess.TimeoutExpired:
            row.update(seconds=f">{TIMEOUT}")
        except Exception as e:
            row.update(seconds="error", error=(res.stderr if "res" in dir() else str(e))[-300:])
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print({k: row.get(k) for k in ("dataset", "method", "rows", "seconds", "screen_seconds", "pc_seconds", "candidates",
                                       "link_f1", "real_kept_pct", "injected_kept")}, flush=True)


if __name__ == "__main__":
    main()
