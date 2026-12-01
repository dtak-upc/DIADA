"""
V1.cmi_exact and V1.cmi_sample (explorations/v1_cmi.py) on the bnlearn networks, for effectiveness
and time.

Data: the same samples as explorations/scaling_bnlearn.py / compare_bnlearn.py (pgmpy forward
sampling, seed 0, integer codes, cached in --cache). Each network in its own process, one at a time,
single-threaded; data in memory and libraries imported before the clock starts.

  V1 base            LIMA with the two-sided test (explorations/v1_two_sided.py), seed 42, soundness > 4
  V1.cmi_exact       base + splits with all pairs counted exactly
  V1.cmi_sample      base + splits with sequential sampling (exact switch at `rows` pairs per stream)
  --stat value: V1.value_space_exact / _sample (explorations/v1_value.py), the same on the values
  (both: PC-stable-style splits, then level 2 with pairs of columns; explorations/v1_cmi.py)

Effectiveness:
  graph      link precision / recall / F1 against the network's arcs (direction ignored), and
             dependence precision (found pairs that are d-connected), as in the comparison table
  triangles  (--truth) every tested triangle against the network's exact s (pair space: true_s; value
             space: true_value_s): the same pair-space
             statistic computed from the exact joint P(A, B, C) (variable elimination), i.e. what
             cmi_exact would give on an infinite table. Truth "explained": s < margin. Also: the
             table's own exact s, and whether cmi_sample agrees with cmi_exact.

Run with:  python explorations/v1_cmi_experiment.py [--networks ...] [--rows 20000] [--truth] [--rule stable|sequential] [--out DIR]
Writes results/v1_cmi/{runs.csv, tests.csv, triangles.csv, rows/...}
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

import numpy as np
import pandas as pd

from diada import paths

HERE = Path(__file__).parent
PAIR = " & "  # v1_cmi.PAIR
OUT = paths.RESULTS_DIR / "v1_cmi"
NETWORKS = ["asia", "sachs", "child", "insurance", "alarm", "hailfinder", "win95pts", "andes", "pigs"]
TIMEOUT = 3600
TRUTH_SECONDS = 900  # per network: stop computing exact truths after this


def worker(path: str, out: str, rule: str = "stable", margin: str = "0.2", stat: str = "pair") -> None:
    sys.path.insert(0, str(HERE))
    import networkx as nx
    import v1_cmi
    import v1_value
    from diada.core.LIMA import Dataset
    from v1_two_sided import TwoSidedLIMA
    z = np.load(path)
    nodes, codes = [str(n) for n in z["nodes"]], z["codes"]
    cols = {c: np.ascontiguousarray(codes[:, i], dtype=np.int32) for i, c in enumerate(nodes)}
    del z, codes
    t0 = time.perf_counter()
    lima = TwoSidedLIMA(Dataset(nodes, [cols[c] for c in nodes]), seed=42)
    m = lima.run()
    s = np.maximum(m, m.T)
    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_edges_from((nodes[i], nodes[j]) for i, j in zip(*np.nonzero(np.triu(s > 4, 1))))
    base = time.perf_counter() - t0
    del lima
    res = dict(base=dict(seconds=base, edges=[sorted(e) for e in g.edges]))
    for method in ("exact", "sample"):
        m = float(margin)
        engine = v1_value if stat == "value" else v1_cmi
        r = engine.run(g, cols, method, m, rule=rule, **({"eps": m / 4} if method == "sample" else {}))
        res[method] = dict(seconds=r["seconds"], edges=[sorted(e) for e in r["graph"].edges],
                           tests=[{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in t.items()} for t in r["tests"]],
                           splits=[[t["a"], t["b"], t["c"]] for t in r["splits"]])
    Path(out).write_text(json.dumps(res))


def scores(name: str, edges: list) -> dict:
    sys.path.insert(0, str(HERE))
    from scaling_bnlearn import scores as s
    return s(name, edges)


def _mi(p: np.ndarray) -> float:
    """value-space mutual information of a joint table (nats)"""
    p = p / p.sum()
    pa, pc = p.sum(1), p.sum(0)
    m = p > 1e-15
    return float(max(0.0, (p[m] * np.log(p[m] / np.outer(pa, pc)[m])).sum()))


def truths(name: str, triangles: list, margin: float = 0.2) -> pd.DataFrame:
    """the network's exact s for each (A, B, C), from P(A, B, C)"""
    sys.path.insert(0, str(HERE))
    import networkx as nx
    import v1_cmi
    from ground_truth_bnlearn import joint, load
    model, infer = load(name)
    dag = nx.DiGraph(model.edges())
    dag.add_nodes_from(model.nodes())
    rows, start = [], time.perf_counter()
    for a, b, c in triangles:
        if time.perf_counter() - start > TRUTH_SECONDS:
            break
        bs = b.split(v1_cmi.PAIR)
        p = joint(infer, (a, *bs, c))
        p = p.reshape(p.shape[0], -1, p.shape[-1])  # a pair (B1, B2) as one column
        pb = p.sum((0, 2))
        q = []
        for v in range(p.shape[1]):
            x = p[:, v, :]
            s_ac, s_a, s_c, tot = (x ** 2).sum(), (x.sum(1) ** 2).sum(), (x.sum(0) ** 2).sum(), pb[v] ** 2
            q.append([s_ac, s_a - s_ac, s_c - s_ac, tot - s_a - s_c + s_ac])
        q = np.clip(np.array(q), 0, None)
        q[q < 1e-15] = 0.0  # floating-point leftovers of exact zeros
        cmi = v1_cmi.cmi_of(q)[0]
        pac = p.sum(1)
        s_ac, s_a, s_c = (pac ** 2).sum(), (pac.sum(1) ** 2).sum(), (pac.sum(0) ** 2).sum()
        qa = np.clip(np.array([s_ac, s_a - s_ac, s_c - s_ac, 1 - s_a - s_c + s_ac]), 0, None)
        mi = float(v1_cmi.information(qa)[0])
        vmi = _mi(p.sum(1))
        vcmi = sum(pb[v] * _mi(p[:, v, :] / pb[v]) for v in range(p.shape[1]) if pb[v] > 1e-15)
        rows.append(dict(network=name, a=a, b=b, c=c, true_cmi=cmi, true_mi=mi, true_s=cmi / mi if mi > 0 else np.inf,
                         true_value_cmi=vcmi, true_value_mi=vmi, true_value_s=vcmi / vmi if vmi > 1e-12 else np.inf,
                         separated_given_b=nx.is_d_separator(dag, {a}, {c}, set(bs)),
                         adjacent=dag.has_edge(a, c) or dag.has_edge(c, a)))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", nargs="*", default=NETWORKS)
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--truth", action="store_true")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_scaling_cache"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--rule", default="stable", help="stable (PC-stable style splits) or sequential")
    parser.add_argument("--margin", default="0.2", help="split if B explains 1 - margin of A-C (0.2: 80%%, 0.1: 90%%)")
    parser.add_argument("--stat", default="pair", help="pair (V1.cmi: agree/differ patterns) or value (V1.value_space)")
    parser.add_argument("--worker", nargs=5)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    sys.path.insert(0, str(HERE))
    from scaling_bnlearn import cache_file, prepare
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    runs_path, tests_path, tri_path = out / "runs.csv", out / "tests.csv", out / "triangles.csv"
    runs = pd.read_csv(runs_path).to_dict("records") if runs_path.exists() else []
    tests = [pd.read_csv(tests_path)] if tests_path.exists() else []
    tri = [pd.read_csv(tri_path)] if tri_path.exists() else []
    for name in args.networks:
        if any(r["network"] == name and r["rows"] == args.rows for r in runs):
            continue
        prepare(cache, name, args.rows)
        res_file = out / f"_{name}_{args.rows}.json"
        try:
            subprocess.run([sys.executable, __file__, "--worker", str(cache_file(cache, name, args.rows)), str(res_file), args.rule, args.margin, args.stat],
                           check=True, timeout=TIMEOUT, env=env)
        except subprocess.TimeoutExpired:
            runs.append(dict(network=name, rows=args.rows, method="V1.cmi", seconds=f">{TIMEOUT}"))
            pd.DataFrame(runs).to_csv(runs_path, index=False)
            continue
        res = json.loads(res_file.read_text())
        base = res["base"]["seconds"]
        runs.append(dict(network=name, rows=args.rows, method="DIADA V1 (two-sided)", seconds=round(base, 3), test_seconds=0.0,
                         **scores(name, res["base"]["edges"])))
        for method in ("exact", "sample"):
            r = res[method]
            t = pd.DataFrame(r["tests"]).assign(network=name, rows=args.rows, method=method)
            tests.append(t)
            label = "V1.value_space" if args.stat == "value" else "V1.cmi"
            runs.append(dict(network=name, rows=args.rows, method=f"DIADA {label}_{method}", seconds=round(base + r["seconds"], 3),
                             test_seconds=round(r["seconds"], 3), triangles=len(t), splits=len(r["splits"]),
                             decided_small=int((t.decision == "small").sum()), borderline=int((t.decision == "borderline").sum()),
                             exact_switch=int((t.how == "exact switch").sum()), mean_pairs=round(float(t.pairs.mean()), 0) if len(t) else 0,
                             tests_level2=int((t.level == 2).sum()), splits_level2=sum(1 for x in r["splits"] if PAIR in x[1]),
                             **scores(name, r["edges"])))
        pd.DataFrame(runs).to_csv(runs_path, index=False)
        pd.concat(tests).to_csv(tests_path, index=False)
        print({k: v for k, v in runs[-1].items()}, flush=True)
        if args.truth:
            t = res["exact"]["tests"]
            have = set(map(tuple, pd.concat(tri)[["network", "a", "b", "c"]].values)) if tri else set()
            todo = [(x["a"], x["b"], x["c"]) for x in t if (name, x["a"], x["b"], x["c"]) not in have]
            tri.append(truths(name, todo).assign(rows=args.rows))
            pd.concat(tri).to_csv(tri_path, index=False)
            print(f"{name}: new truths for {len(tri[-1])} of {len(todo)} tests", flush=True)


if __name__ == "__main__":
    main()
