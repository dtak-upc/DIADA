"""
V0-V3 against a known causal graph: discrete Bayesian networks from the bnlearn repository
(data/benchmarks/bnlearn/*.bif.gz, https://www.bnlearn.com/bnrepository/).

For each network: sample `rows` rows (pgmpy forward sampling), run
  V0   diada.core.LIMA (= the jar), seed 42
  V1   V0 with the two-sided test (explorations/v1_two_sided.py), seed 42
  V2/V3 fixed        on V1's graph, one fixed sample of 2^20 pairs (explorations/v3_split.py)
  V2/V3 sequential   on V1's graph, sequential tests with the give-up rule (explorations/sequential_split.py)
  V2/V3 exact        on V1's graph, full counts with row-level uncertainty (explorations/v2_exact.py), with --methods
and compare with the network.

Truths, from the network itself:
  dependent      A and C are d-connected (not independent) in the graph
  adjacent       A and C share an arc (the true skeleton)
  separated|B    A and C are d-separated given B: B explains everything between them exactly
  effect|B       the exact value of V2's statistic: from the exact joint P(A, B, C) (variable
                 elimination), per value v of B, m_v = log P(C pattern | A pattern, B=v) -
                 log P(C pattern | B=v) on pairs of rows both with B=v; combined with the weights
                 the test uses in expectation (1 / its variance); the worst of the 4 patterns,
                 divided by the test's reference (V2: the exact A-C link; V3: the weaker of the
                 exact A-B and B-C links). Below 0.2 = negligible under V2's margin.
  link           the exact A-C link: max over patterns |log P(C pattern | A pattern) - log P(C pattern)|

Run with:  python explorations/ground_truth_bnlearn.py [--networks asia sachs ...] [--rows 20000]
Writes results/ground_truth/bnlearn/{pairs.csv, tests.csv, summary.csv}
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.inference import VariableElimination
from pgmpy.readwrite import BIFReader
from pgmpy.sampling import BayesianModelSampling

from diada import paths
from diada.core.dataset_builder import build_soundness_graph

sys.path.insert(0, str(Path(__file__).parent))
import sequential_split  # noqa: E402
import v2_exact  # noqa: E402
import v3_split  # noqa: E402
from v1_two_sided import run  # noqa: E402
from v2_split import EXPLAINED  # noqa: E402

NETWORKS = ["asia", "sachs", "child", "insurance", "alarm", "hailfinder", "win95pts"]
SOURCE = paths.DATA_DIR / "benchmarks" / "bnlearn"
OUT = paths.RESULTS_DIR / "ground_truth" / "bnlearn"


def load(name: str):
    model = BIFReader(string=gzip.open(SOURCE / f"{name}.bif.gz", "rt").read()).get_model()
    return model, VariableElimination(model)


def joint(infer, variables) -> np.ndarray:
    """exact P(variables) as an array with axes in the order given"""
    f = infer.query(variables=list(variables), joint=True, show_progress=False)
    return np.transpose(f.values, [f.variables.index(v) for v in variables])


def pair_patterns(p: np.ndarray) -> np.ndarray:
    """for a joint P(A, C): probability that two independent rows show each pattern of
    (A agree, C agree), in the order of v2_split.PATTERNS: =/=, =/!=, !=/=, !=/!="""
    s_ac, s_a, s_c = (p ** 2).sum(), (p.sum(1) ** 2).sum(), (p.sum(0) ** 2).sum()
    return np.array([s_ac, s_a - s_ac, s_c - s_ac, 1 - s_a - s_c + s_ac])


A_SIDE, C_SIDE = sequential_split.A_SIDE, sequential_split.C_SIDE


TINY = 1e-12  # pattern probabilities below this (relative) are zero: floating-point leftovers of exact zeros
BIG = 50.0     # |m| for a pattern that never occurs while both its sides do (a real, unbounded effect)


def pattern_m(q: np.ndarray, tot: float) -> list:
    """m for each pattern from pattern probabilities q (summing to tot), with the full-count test's
    rules: a pattern whose A side or C side is empty carries no information (None); a pattern that
    is empty while both sides are not is a real effect (BIG)."""
    q = np.where(q < TINY * tot, 0.0, q)
    out = []
    for i in range(4):
        a, c = q[A_SIDE[i]].sum(), q[C_SIDE[i]].sum()
        if a <= 0 or c <= 0:
            out.append(None)
        elif q[i] <= 0:
            out.append(BIG)
        else:
            out.append(float(np.log(q[i] / a) - np.log(c / tot)))
    return out


def link(p: np.ndarray) -> float:
    return max(abs(m) for m in pattern_m(pair_patterns(p), 1.0) if m is not None)


def effect_given(p: np.ndarray) -> float:
    """exact worst |m| given B (axis 1 of p = P(A, B, C)), combined over the values of B with
    the test's expected precision weights"""
    pb = p.sum((0, 2))
    per = [[] for _ in range(4)]
    for v in range(p.shape[1]):
        if pb[v] <= 0:
            continue
        tot = pb[v] ** 2
        q = pair_patterns(p[:, v, :] / pb[v]) * tot  # P(both rows have B=v and pattern)
        q = np.where(q < TINY * tot, 0.0, q)
        for i, m in enumerate(pattern_m(q, tot)):
            if m is not None:
                qi = max(q[i], 0.5 * TINY * tot)
                # expected variance of the four log shares, per pair drawn: sum of (1/p - 1)
                w = 1.0 / sum(1 / x - 1 for x in (qi, q[A_SIDE[i]].sum(), q[C_SIDE[i]].sum(), tot))
                per[i].append((m, w))
    return max((abs(np.average([m for m, _ in x], weights=[w for _, w in x])) for x in per if x), default=0.0)


def evaluate(name: str, rows: int, seed: int = 0, methods=("fixed", "sequential")) -> tuple:
    model, infer = load(name)
    dag = nx.DiGraph(model.edges())
    dag.add_nodes_from(model.nodes())
    nodes = sorted(model.nodes())
    df = BayesianModelSampling(model).forward_sample(size=rows, seed=seed, show_progress=False)[nodes].astype(str)

    # pair truths
    pair_rows, pj = [], {}
    for a, c in itertools.combinations(nodes, 2):
        pj[(a, c)] = joint(infer, (a, c))
        pair_rows.append(dict(network=name, a=a, c=c, adjacent=dag.has_edge(a, c) or dag.has_edge(c, a),
                              dependent=not nx.is_d_separator(dag, {a}, {c}, set()),
                              separable_by_one=any(nx.is_d_separator(dag, {a}, {c}, {b}) for b in nodes if b not in (a, c)),
                              link=link(pj[(a, c)])))
    pairs = pd.DataFrame(pair_rows)
    linkof = lambda a, c: pairs.loc[(pairs.a == min(a, c)) & (pairs.c == max(a, c)), "link"].item()

    out = dict(network=name, rows=rows, nodes=len(nodes), arcs=dag.number_of_edges())
    graphs, test_rows = {}, []
    for version, two_sided in (("V0", False), ("V1", True)):
        r = run(df, two_sided=two_sided, seed=42)
        graphs[version] = build_soundness_graph(r["soundness"], threshold=4)
        graphs[version].add_nodes_from(nodes)
        out[f"{version}_seconds"] = round(r["seconds"], 2)
        if two_sided:
            lima = r["lima"]
    for method in methods:
        start = time.perf_counter()
        if method == "fixed":
            v = v3_split.run_v2_v3(lima, graphs["V1"])
        elif method == "exact":
            v = v2_exact.run_v2_v3(lima, graphs["V1"])
        else:
            v = sequential_split.run_v2_v3(lima, graphs["V1"], give_up=True)
        out[f"{method}_seconds"] = round(time.perf_counter() - start, 2)
        graphs[f"V2 {method}"] = v["v3"]["graph"]
        out[f"V3 {method} separated"] = len(v["v3"]["separated"])
        for t in v["v3"]["tests"] + v["v3"]["open_tests"]:
            a, b, c = t["a"], t["b"], t["c"]
            kind = "triangle" if "explained" in t else "open"
            small = t["explained"] if kind == "triangle" else t["unrelated"]
            decision = t.get("decision") or ("small" if small else "keep")
            test_rows.append(dict(network=name, method=method, kind=kind, a=a, b=b, c=c, decision=decision,
                                  pairs=t.get("pairs", 1 << 20), share_upper=t["share_upper"],
                                  separated_given_b=nx.is_d_separator(dag, {a}, {c}, {b})))
    tests = pd.DataFrame(test_rows)
    # exact effect sizes, once per (B, {A, C})
    cache = {}
    for i, t in tests.iterrows():
        k = (t.b,) + tuple(sorted((t.a, t.c)))
        if k not in cache:
            cache[k] = effect_given(joint(infer, (k[1], k[0], k[2])))
        ref = linkof(t.a, t.c) if t.kind == "triangle" else min(linkof(t.a, t.b), linkof(t.b, t.c))
        tests.loc[i, "true_share"] = cache[k] / ref if ref > 0 else np.inf
    tests["true_negligible"] = tests.true_share < (1 - EXPLAINED)

    # summaries
    dep = {(r.a, r.c) for r in pairs.itertuples() if r.dependent}
    adj = {(r.a, r.c) for r in pairs.itertuples() if r.adjacent}
    strong = {(r.a, r.c) for r in pairs.itertuples() if r.link >= 0.05}
    for version, g in graphs.items():
        e = {tuple(sorted(x)) for x in g.edges}
        out[f"{version} edges"] = len(e)
        out[f"{version} edges dependent %"] = round(100 * len(e & dep) / max(1, len(e)), 1)
        out[f"{version} edges adjacent %"] = round(100 * len(e & adj) / max(1, len(e)), 1)
        out[f"{version} recall adjacent %"] = round(100 * len(e & adj) / max(1, len(adj)), 1)
        out[f"{version} recall dependent link>=0.05 %"] = round(100 * len(e & strong & dep) / max(1, len(strong & dep)), 1)
    out["dependent pairs"], out["adjacent pairs"], out["dependent link>=0.05"] = len(dep), len(adj), len(strong & dep)
    pairs["V0_edge"] = [tuple(sorted((r.a, r.c))) in {tuple(sorted(x)) for x in graphs["V0"].edges} for r in pairs.itertuples()]
    return pairs, tests, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", nargs="*", default=NETWORKS)
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--methods", nargs="*", default=["fixed", "sequential"], help="fixed, sequential, exact (full counts)")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_pairs, all_tests, summary = [], [], []
    for name in args.networks:
        start = time.perf_counter()
        p, t, s = evaluate(name, args.rows, methods=args.methods)
        all_pairs.append(p)
        all_tests.append(t)
        summary.append(s)
        pd.concat(all_pairs).to_csv(out / "pairs.csv", index=False)
        pd.concat(all_tests).to_csv(out / "tests.csv", index=False)
        pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
        print(f"{name}: done in {time.perf_counter() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
