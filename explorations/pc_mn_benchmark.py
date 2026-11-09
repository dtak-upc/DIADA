"""
PC-stable on the MN noise benchmarks (data/noise_mn, Experiment 3): a more realistic setting than
bnlearn, next to DIADA V0 and a plain statistical baseline.

Each benchmark is a real dataset (data/base_datasets) plus injected columns whose role is known:
  real       the original columns (with the target)
  noise      noise_numeric_* / noise_categorical_*: independent random columns
  shuffled   <col>_shuffled_*: a permutation of an original column, independent of everything
  spurious   spurious_num_* / spurious_cat_*: a cluster correlated within itself (a shared latent
             "join" variable), independent of the real columns
DIADA's MN cleaning keeps the connected component of the dependence graph that contains the target:
it should hold the real columns and none of the injected ones, and the spurious cluster should be a
component of its own.

Methods (each in its own process, one at a time, single-threaded, TIMEOUT seconds), all on the same
input: DIADA's labelling with 10 buckets for numeric columns (diada.core.diada_tool._label_columns),
as integer codes; the time is the algorithm alone (data in memory, libraries imported):
  DIADA V0         diada.core.LIMA (= the jar), edges with soundness > 4
  DIADA V1 (two-sided)          LIMA with the two-sided test (explorations/v1_two_sided.py), soundness > 4
  DIADA V1.cmi_exact / _sample  V1 + the splits of explorations/v1_cmi.py (PC-stable-style, level 2);
                   "... m0.1": margin 0.1 (split if B explains 90% of A-C) instead of 0.2
  G-test level 1   G-test on every pair (Bonferroni 0.01), then drop A-C if independent given one
                   current neighbour (explorations/compare_bnlearn.py)
  PC-stable        causal-learn, chi-square tests, alpha 0.01
  DIADA V0 + PC-stable max1   DIADA V0's edges as the only candidates, then PC-stable levels 0 and 1
  PC-stable skeleton / max1   the same skeleton step only (explorations/pc_screened.py's replica of
                   causal-learn's, without the orientation phase); max1: levels 0 and 1 only

Scores, per dataset:
  real kept           real columns in the target's component / real columns
  injected kept       noise + shuffled + spurious columns in the target's component
  spurious together   share of the spurious columns in their largest component, and whether that
                      component is not the target's
  false edges         edges touching a noise or shuffled column, or joining a real and a spurious
                      column (none of these exist by construction)

Run with:  python explorations/pc_mn_benchmark.py [--datasets ...] [--methods ...]
Writes results/mn_benchmark/runs.csv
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
import yaml

from diada import paths

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = paths.RESULTS_DIR / "mn_benchmark"
TIMEOUT = 1800
METHODS = ["DIADA V0", "DIADA V1 (two-sided)", "DIADA V1.cmi_exact", "DIADA V1.cmi_sample", "G-test level 1", "PC-stable"]
BUCKETS = 10


def role(col: str) -> str:
    if col.startswith("spurious_"):
        return "spurious"
    if "_shuffled_" in col:
        return "shuffled"
    if col.startswith("noise_"):
        return "noise"
    return "real"


def prepare(name: str, cache: Path) -> Path:
    """the benchmark as integer codes after DIADA's labelling (cached)"""
    path = cache / f"{name}_mn.npz"
    if path.exists():
        return path
    from diada.core.diada_tool import _label_columns
    df = pd.read_csv(ROOT / "data" / "noise_mn" / f"{name}_mn_noise.csv")
    names = list(df.columns)
    lab = _label_columns(df.copy(), BUCKETS)
    codes = []
    for c in lab.columns:
        x, _ = pd.factorize(lab[c].astype(str))
        codes.append(x.astype(np.int32))
    np.savez(path, codes=np.column_stack(codes), nodes=np.array(names))
    return path


def worker(path: str, method: str) -> None:
    sys.path.insert(0, str(HERE))
    z = np.load(path)
    nodes, codes = [str(n) for n in z["nodes"]], z["codes"]
    cols = {c: np.ascontiguousarray(codes[:, i]) for i, c in enumerate(nodes)}
    from causallearn.search.ConstraintBased.PC import pc
    from compare_bnlearn import g_level1
    from diada.core.LIMA import Dataset, LIMA
    import v1_cmi
    from v1_two_sided import TwoSidedLIMA
    start = time.perf_counter()
    if method == "DIADA V0 + PC-stable max1":  # DIADA's graph as the candidates, then PC-stable levels 0 and 1 on them
        from pc_screened import pc_from
        m = LIMA(Dataset(nodes, [cols[c] for c in nodes]), seed=42).run()
        s = np.maximum(m, m.T)
        cand = {(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(s > 4, 1)))}
        mid = time.perf_counter()
        found = pc_from(codes.astype(np.int64), cand, max_depth=1)
        edges = [[nodes[i], nodes[j]] for i, j in sorted(found)]
        print(json.dumps(dict(seconds=time.perf_counter() - start, screen_seconds=mid - start, candidates=len(cand), edges=edges)))
        return
    if method.startswith("DIADA"):
        engine = LIMA if method == "DIADA V0" else TwoSidedLIMA
        m = engine(Dataset(nodes, [cols[c] for c in nodes]), seed=42).run()
        s = np.maximum(m, m.T)
        edges = [[nodes[i], nodes[j]] for i, j in zip(*np.nonzero(np.triu(s > 4, 1)))]
        if "cmi" in method:
            g = nx.Graph(map(tuple, edges))
            g.add_nodes_from(nodes)
            kind = method.split("_")[-1].split()[0]                     # exact / sample
            margin = float(method.split(" m")[-1]) if " m" in method.split("_")[-1] else v1_cmi.MARGIN  # e.g. "... m0.1"
            edges = [sorted(e) for e in v1_cmi.run(g, cols, kind, margin)["graph"].edges]
    elif method == "G-test level 1":
        edges = [sorted(e) for e in g_level1({c: v.astype(np.int64) for c, v in cols.items()})]
    elif method.startswith("PC-stable "):  # "PC-stable skeleton" / "PC-stable max1": explorations/pc_screened.py's replica
        from pc_screened import pc_from
        import itertools
        found = pc_from(codes.astype(np.int64), set(itertools.combinations(range(len(nodes)), 2)),
                        max_depth=1 if method.endswith("max1") else None)
        edges = [[nodes[i], nodes[j]] for i, j in sorted(found)]
    else:
        gr = pc(codes.astype(np.int64), alpha=0.01, indep_test="chisq", stable=True, show_progress=False).G.graph
        edges = [[nodes[i], nodes[j]] for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if gr[i, j] or gr[j, i]]
    print(json.dumps(dict(seconds=time.perf_counter() - start, edges=edges)))


def scores(nodes: list, target: str, edges: list) -> dict:
    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_edges_from(map(tuple, edges))
    r = {c: role(c) for c in nodes}
    comp = nx.node_connected_component(g, target)
    real = [c for c in nodes if r[c] == "real"]
    injected = [c for c in nodes if r[c] != "real"]
    spur = [c for c in nodes if r[c] == "spurious"]
    sp_comps = {}
    for c in spur:
        k = frozenset(nx.node_connected_component(g, c))
        sp_comps[k] = sp_comps.get(k, 0) + 1
    big = max(sp_comps, key=sp_comps.get) if sp_comps else frozenset()
    false = sum(1 for a, b in g.edges if "noise" in (r[a], r[b]) or "shuffled" in (r[a], r[b]) or {r[a], r[b]} == {"real", "spurious"})
    return dict(columns=len(nodes), edges=g.number_of_edges(), real=len(real), real_kept=sum(c in comp for c in real) - 1,
                real_kept_pct=round(100 * (sum(c in comp for c in real) - 1) / max(1, len(real) - 1), 1),
                injected=len(injected), injected_kept=sum(c in comp for c in injected),
                noise_shuffled_kept=sum(c in comp for c in injected if r[c] != "spurious"),
                spurious_kept=sum(c in comp for c in spur),
                spurious_together_pct=round(100 * sp_comps.get(big, 0) / max(1, len(spur)), 1),
                spurious_apart_from_target=bool(big) and target not in big, false_edges=false)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--methods", nargs="*", default=METHODS)
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_mn_cache"))
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    bench = yaml.safe_load(open(ROOT / "benchmarks.yaml"))
    names = args.datasets or sorted(bench, key=lambda n: os.path.getsize(ROOT / "data" / "noise_mn" / f"{n}_mn_noise.csv"))
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("CAUSAL_LEARN_PATH", ""), os.environ.get("PYTHONPATH", "")])))
    out_path = OUT / "runs.csv"
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {(r["dataset"], r["method"]) for r in rows}
    for name in names:
        path = prepare(name, cache)
        nodes = [str(n) for n in np.load(path)["nodes"]]
        rows_n = len(np.load(path)["codes"])
        for method in args.methods:
            if (name, method) in done:
                continue
            row = dict(dataset=name, rows=rows_n, method=method)
            try:
                res = subprocess.run([sys.executable, __file__, "--worker", str(path), method], capture_output=True, text=True,
                                     timeout=TIMEOUT, env=env)
                out = json.loads(res.stdout.strip().splitlines()[-1])
                row.update(seconds=round(out["seconds"], 3), **{k: round(out[k], 3) for k in ("screen_seconds", "candidates") if k in out},
                           **scores(nodes, bench[name]["target_column"], out["edges"]))
                (OUT / f"edges_{name}_{method.replace(' ', '_').replace('(', '').replace(')', '')}.json").write_text(json.dumps(out["edges"]))
            except subprocess.TimeoutExpired:
                row.update(seconds=f">{TIMEOUT}")
            except Exception as e:
                row.update(seconds="error", error=(res.stderr if "res" in dir() else str(e))[-300:])
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_path, index=False)
            print({k: row.get(k) for k in ("dataset", "method", "seconds", "edges", "real_kept_pct", "injected_kept", "false_edges")}, flush=True)


if __name__ == "__main__":
    main()
