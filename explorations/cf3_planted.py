"""
Test 2 of the CF3 validation: planted transitivity, where the right answer is known by construction.
Test 1 (explorations/cf3_definition_check.py) checked cuts against the definition; here columns are
generated so that we know which edges must go and which must stay.

Part A, planted columns on real tables. Hosts: data/base_datasets (real columns only, DIADA's labelling,
10 buckets). In each table, on up to HUBS hub columns B, for each noise level eta (one table per eta):
  C1, C2   children of B: a random many-to-one map of B, replaced by a random value with probability eta
  E        child of C1, built the same way
  D        direct child of B and of a real column A: with probability (1 - eta) / 2 a map of A, the same
           for a map of B, otherwise random
  D2       hard direct link, by context: a map of B, except on one common value of B, where it is a map of A
  D3       hard direct link, soft: mostly a map of B, with a small tilt towards a map of A among 8 values, so
           the signal is much weaker in agreement patterns than in values (Proposition 3 in practice)
Truth, from independence by construction:
  must go    X-C1 and X-C2 for every other column X except E, C1-C2, and X-E for every other column X
             except C1: all are separated by B or C1 in the population, whatever the data looks like
  must stay  B-C1, B-C2, C1-E, B-D, A-D. A-D counts only if the data agrees that B does not explain it
             (plug-in CMI at least half of the MI), otherwise it is reported as excluded
  hard       A-D2, A-D3 under the same condition: must stay, reported apart and included in rule 3
  either-or  with eta = 0, E is a function of C1 and of B, so E indep B | C1 and E indep C1 | B both hold exactly
             and C1-E or B-E can go: at least one must stay. (Found in a trial on diamonds, before the run)
Only edges present in the predicate graph can be judged. An edge can also be missing from the graph,
which is reported: a must-stay edge missing is a CF2 miss, not a CF3 error.

Part B, hub key. A star join of size n from a host table: a dimension of k rows sampled from the host, with
three real columns as D1, D2, D3, and fact rows each picking a key K at random; F is a noisy map of D1.
Key cardinality k is swept from 10 to n, same rows, kept as raw codes (no buckets on K). Truth:
  must go    D_i-D_j (functions of K), F-D2, F-D3
  must stay  K-D_i
  either-or  F-K or F-D1: D1 is a function of K, so F indep K | D1 and F indep D1 | K both hold exactly, and at
             least one must stay. Likewise K-D_j or D_i-D_j when K is also a function of D_i (possible at k = 10)
Unlike Part A, a key near-unique in the rows explains anything: the plug-in CMI goes to 0 for any link, and
a split through a unique key is lossless by definition. So losing every edge of F or of a D is what to watch.

Part C, scale: time only, on the graph and on the tests. Rows by bootstrap of a real table; columns by random
subsets of the superconductivity MN benchmark, to find where the graph stops scaling (it did not finish
in 45 minutes at 309 columns in test 1). Each size has a time limit and a memory limit; a size that
hits one ends that sweep.

Part D, join loss. For each hub of Part A, on a small block (B, C1, E, D, A), the
output graph of each method restricted to the block is triangulated if needed (minimum degree, fill-in
logged) and turned into a clique tree T. Then J(T) = sum H(relations) - sum H(separators) - H(block), plug-in
and Miller-Madow corrected, next to TC(block) and the number of relations. The reference is the planted tree
{B, C1}, {C1, E}, {A, B, D}, whose J is 0 in the population, so what it shows is the estimation noise.

Part D2, join loss with no outside columns. Part D's measure has a flaw: an edge of the block cut through a column
outside the block counts as lost, although the full composition keeps that column. So each method also runs
on the block alone, from a graph built on the block alone, with no other column to cut through. The graph
before any cut is reported too ("graph only"), which separates what CF2 misses from what the cuts lose.
Added after Part A had run; writes partD2.csv.

Methods, all on the same graph for a given table (LIMA two-sided, seed 42, soundness > 4), rule stable, level 1:
  blind     pure agree or differ
  pair      V1.cmi_exact
  value     V1.value_space_exact, plug-in
  value_mm  the same on Miller-Madow corrected CMI and MI (added here: the plug-in is biased at high
            cardinality; Sergi's note uses the corrected one)
V1.cmi_sample is left out: test 1 found it slower than exact and no more accurate.

Decision rule, fixed before the run. On Part A and Part B together, per method:
  1. at least 90% of the cuts of the host and planted columns within the budget of test 1
  2. at least 90% of the must-go edges in the graph removed
  3. at least 90% of the must-stay edges in the graph kept, an either-or pair counting as one that needs at
     least one of its two edges kept
Part A is judged on eta <= 0.3; eta = 0.5 is reported only, because the links get too weak to judge. Predicates
survive for CF3 if a predicate method passes all three, in Parts A and B, on real-column cuts too, and is
clearly faster than the value test at the largest sizes of Part C ("clearly" meaning at least 5 times end to
end, which test 1 did not reach). Otherwise predicates build the CF2 graph and values decide the cuts.

Run with:  python explorations/cf3_planted.py [--parts A B C] [--hosts ...] [--cache DIR]
Writes results/cf3_planted/{partA.csv, partB.csv, partC.csv, partD.csv, cuts_<part>.csv.gz, log}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from diada import paths

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = paths.RESULTS_DIR / "cf3_planted"
MARGIN = 0.2
HUBS = 3
SEED = 42
BUCKETS = 10
ETAS = [0.0, 0.1, 0.3, 0.5]
KEYS = [10, 100, 1_000, 10_000, 100_000, 1_000_000]
STAR_ROWS = 1_000_000
STAR_HOSTS = ["diamonds", "bank", "covertype"]
SCALE_ROWS = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]
SCALE_ROWS_HOST = "drive_diagnosis"
SCALE_COLS = [50, 100, 150, 200, 250, 309]
SCALE_COLS_HOST = "superconductivity"
TABLE_TIMEOUT = 1800
SCALE_TIMEOUT = 1200
MEMORY_LIMIT_GB = 10.0
METHODS = ["blind", "pair", "value", "value_mm"]


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, parts)).encode())])


def host_codes(name: str, cache: Path) -> dict:
    """the host's real columns as integer codes after DIADA's labelling (cached)"""
    path = cache / f"{name}_base.npz"
    if not path.exists():
        from diada.core.diada_tool import _label_columns
        df = pd.read_csv(ROOT / "data" / "base_datasets" / f"{name}.csv")
        names = list(df.columns)
        lab = _label_columns(df.copy(), BUCKETS)
        codes = [pd.factorize(lab[c].astype(str))[0].astype(np.int32) for c in lab.columns]
        np.savez(path, codes=np.column_stack(codes), nodes=np.array(names))
    z = np.load(path)
    return {str(n): np.ascontiguousarray(z["codes"][:, i], dtype=np.int32) for i, n in enumerate(z["nodes"])}


def noisy_map(x: np.ndarray, k_out: int, eta: float, rng: np.random.Generator) -> np.ndarray:
    """a random many-to-one map of x onto k_out values, replaced by a random value with probability eta"""
    k_in = int(x.max()) + 1
    table = rng.integers(0, k_out, k_in)
    table[:min(k_out, k_in)] = rng.permutation(k_out)[:min(k_out, k_in)]  # use the whole range when possible
    rng.shuffle(table)
    y = table[x].astype(np.int32)
    if eta > 0:
        swap = rng.random(len(x)) < eta
        y[swap] = rng.integers(0, k_out, int(swap.sum()))
    _, y = np.unique(y, return_inverse=True)
    return y.astype(np.int32)


def plug_in_mi(x: np.ndarray, y: np.ndarray) -> float:
    return plug_in_cmi(x, y, None)


def plug_in_cmi(x: np.ndarray, y: np.ndarray, z) -> float:
    import v1_value as v
    kx, ky = int(x.max()) + 1, int(y.max()) + 1
    if z is None:
        z, kz = np.zeros(len(x), dtype=np.int64), 1
    else:
        kz = int(z.max()) + 1
    return v.information(*v.strata(x, z, y, kx, kz, ky), corrected=False)[0]


def entropy_of(*columns) -> tuple:
    """plug-in entropy of the combination of the columns, and its Miller-Madow corrected value"""
    key = np.zeros(len(columns[0]), dtype=np.int64)
    for c in columns:
        _, key = np.unique(key * (int(c.max()) + 1) + c, return_inverse=True)
    n = np.bincount(key)
    n = n[n > 0]
    p = n / n.sum()
    h = float(-(p * np.log(p)).sum())
    return h, h + (len(n) - 1) / (2.0 * n.sum())


def choose_hubs(cols: dict, rng: np.random.Generator) -> list:
    """(B, A) pairs: B among the columns most linked to the rest, not constant; A linked to B without being a near-copy"""
    names = [c for c in cols if int(cols[c].max()) >= 2]
    if len(names) < 3:
        return []
    h = {c: entropy_of(cols[c])[0] for c in names}
    mi = {(a, b): plug_in_mi(cols[a], cols[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    get = lambda a, b: mi.get((a, b), mi.get((b, a), 0.0))
    total = {c: sum(get(c, x) for x in names if x != c) for c in names}
    hubs = []
    for b in sorted(names, key=lambda c: -total[c]):
        options = [a for a in names if a != b and 0.02 <= get(a, b) <= 0.5 * min(h[a], h[b])]
        if options:
            a = min(options, key=lambda x: get(x, b))  # the weakest usable link: B explains the least of A
            hubs.append((b, a))
        if len(hubs) == HUBS:
            break
    return hubs


def plant(cols: dict, hubs: list, eta: float, seed_parts: tuple) -> tuple:
    """the table with the planted columns; truth as {frozenset edge: kind}, kinds go / stay; the blocks of part D"""
    out = dict(cols)
    plants, stay, direct, blocks = [], [], [], []
    for i, (b, a) in enumerate(hubs):
        rng = rng_for(*seed_parts, i)
        c1, c2, e, d = f"plant{i}_C1", f"plant{i}_C2", f"plant{i}_E", f"plant{i}_D"
        kb = int(cols[b].max()) + 1
        out[c1] = noisy_map(cols[b], max(2, min(5, kb - 1)), eta, rng)
        out[c2] = noisy_map(cols[b], max(2, min(4, kb - 1)), eta, rng)
        out[e] = noisy_map(out[c1], 2, eta, rng)
        fa, fb = noisy_map(cols[a], 4, 0.0, rng), noisy_map(cols[b], 4, 0.0, rng)
        u = rng.random(len(fa))
        dv = np.where(u < (1 - eta) / 2, fa, np.where(u < 1 - eta, fb, rng.integers(0, 4, len(fa)))).astype(np.int32)
        out[d] = np.unique(dv, return_inverse=True)[1].astype(np.int32)
        d2, d3 = f"plant{i}_D2", f"plant{i}_D3"
        fa8, fb8 = noisy_map(cols[a], 8, 0.0, rng), noisy_map(cols[b], 8, 0.0, rng)
        counts = np.bincount(cols[b])
        common = int(np.argsort(-counts)[min(1, kb - 1)])  # the second most common value of B
        dv2 = np.where(cols[b] == common, fa, fb).astype(np.int32)
        if eta > 0:
            swap = rng.random(len(dv2)) < eta
            dv2[swap] = rng.integers(0, 4, int(swap.sum()))
        out[d2] = np.unique(dv2, return_inverse=True)[1].astype(np.int32)
        u = rng.random(len(fa8))
        dv3 = np.where(u < 0.5 * (1 - eta), fb8, np.where(u < 0.7 * (1 - eta), fa8, rng.integers(0, 8, len(fa8)))).astype(np.int32)
        out[d3] = np.unique(dv3, return_inverse=True)[1].astype(np.int32)
        plants.append(dict(hub=b, a=a, c1=c1, c2=c2, e=e, d=d))
        stay += [(b, c1), (b, c2), (c1, e), (b, d), (b, d2), (b, d3)]
        direct.append((a, d, b, "stay"))
        direct += [(a, d2, b, "hard"), (a, d3, b, "hard")]
    truth, either, names = {}, [], list(out)
    for p in plants:
        hub, c1, c2, e = p["hub"], p["c1"], p["c2"], p["e"]
        for x in names:
            if x not in (hub, c1, e):
                truth[frozenset((x, c1))] = "go"
            if x not in (hub, c2):
                truth[frozenset((x, c2))] = "go"
            if x not in (c1, e):
                truth[frozenset((x, e))] = "go"
    for edge in stay:
        truth[frozenset(edge)] = "stay"
    if eta == 0:  # E is a function of both C1 and B
        for p in plants:
            truth.pop(frozenset((p["c1"], p["e"])), None)
            truth.pop(frozenset((p["hub"], p["e"])), None)
            either.append((frozenset((p["c1"], p["e"])), frozenset((p["hub"], p["e"]))))
    excluded = 0
    for a, d, b, kind in direct:
        mi = plug_in_mi(out[a], out[d])
        if plug_in_cmi(out[a], out[d], out[b]) >= 0.5 * mi and mi > 0:
            truth[frozenset((a, d))] = kind
        else:
            truth.pop(frozenset((a, d)), None)
            excluded += 1
    return out, truth, either, plants, excluded


def judge(g: nx.Graph, base: nx.Graph, truth: dict, either: list) -> dict:
    go = stay = go_gone = stay_kept = go_absent = stay_absent = both_kept = hard = hard_kept = hard_absent = 0
    go_left, stay_lost = [], []
    for e, kind in truth.items():
        a, c = sorted(e)
        present, kept = base.has_edge(a, c), g.has_edge(a, c)
        if kind == "go":
            go_absent += not present
            if present:
                go += 1
                go_gone += not kept
                if kept:
                    go_left.append(f"{a} - {c}")
        else:
            stay_absent += not present
            if kind == "hard":
                hard_absent += not present
            if present:
                stay += 1
                stay_kept += kept
                if kind == "hard":
                    hard += 1
                    hard_kept += kept
                if not kept:
                    stay_lost.append(f"{a} - {c}")
    for e1, e2 in either:
        present = [e for e in (e1, e2) if base.has_edge(*sorted(e))]
        if not present:
            stay_absent += 1
            continue
        kept = [e for e in present if g.has_edge(*sorted(e))]
        stay += 1
        stay_kept += bool(kept)
        both_kept += len(kept) == 2
        if not kept:
            stay_lost.append(" or ".join(" - ".join(sorted(e)) for e in present))
    return dict(go=go, go_removed=go_gone, go_absent=go_absent, stay=stay, stay_kept=stay_kept, stay_absent=stay_absent, either_both_kept=both_kept,
                hard=hard, hard_kept=hard_kept, hard_absent=hard_absent,
                go_left=json.dumps(go_left[:40]), stay_lost=json.dumps(stay_lost))


def tests_of(cols, blind_test) -> dict:
    import v1_value

    def value_mm(cols_, a, b, c, margin=MARGIN):
        st = v1_value.strata(*v1_value._rows(cols_, a, b, c))
        cmi = v1_value.information(*st, corrected=True)[0]
        key = ("value-mi-mm", min(a, c), max(a, c))
        if key not in cols_._mi:
            cols_._mi[key] = v1_value.information(*v1_value.strata(*v1_value._rows(cols_, a, None, c)), corrected=True)[0]
        mi = cols_._mi[key]
        s = cmi / mi if mi > 0 else 0.0
        return dict(cmi=cmi, mi=mi, s=s, d=cmi - margin * mi, decision="small" if cmi < margin * mi or mi <= 0 else "large", order=s,
                    pairs=0, batches=0, how="exact")

    return dict(blind=blind_test, pair="exact", value=v1_value.exact_test, value_mm=value_mm)


def graph_of(nodes: list, raw: dict) -> tuple:
    from diada.core.LIMA import Dataset
    from v1_two_sided import TwoSidedLIMA
    t0 = time.perf_counter()
    m = TwoSidedLIMA(Dataset(nodes, [raw[c] for c in nodes]), seed=SEED).run()
    s = np.maximum(m, m.T)
    base = nx.Graph()
    base.add_nodes_from(nodes)
    base.add_edges_from((nodes[i], nodes[j]) for i, j in zip(*np.nonzero(np.triu(s > 4, 1))))
    return base, time.perf_counter() - t0


def run_methods(base: nx.Graph, raw: dict, role_of, record: dict, truth: dict, either: list, cut_log: list) -> dict:
    """the four methods on one table: one summary row per method; the output graphs"""
    sys.path.insert(0, str(HERE))
    import v1_cmi
    from cf3_definition_check import Reference, blind_test, cut_rows
    cols = v1_cmi.Columns(raw)
    ref = Reference(cols)
    fns = tests_of(cols, blind_test)
    rows, graphs, noise = [], {}, {}
    for method in METHODS:
        t0 = time.perf_counter()
        g, splits, tests = v1_cmi.find_splits(base, cols, fns[method], MARGIN, "stable", 1)
        seconds = time.perf_counter() - t0
        graphs[method] = g
        cuts = pd.DataFrame(cut_rows(method, splits, ref, cols, role_of, noise)) if splits else pd.DataFrame()
        real = cuts[cuts.kind == "real-real"] if len(cuts) else cuts
        rows.append(dict(record, method=method, seconds=round(seconds, 3), base_edges=base.number_of_edges(), triples=len(tests),
                         cuts=len(cuts), within=int(cuts.within_corrected.sum()) if len(cuts) else 0,
                         within_noise=int(cuts.within_above_noise.sum()) if len(cuts) else 0, cuts_real=len(real),
                         within_real=int(real.within_corrected.sum()) if len(real) else 0, **judge(g, base, truth, either)))
        if len(cuts):
            cut_log.append(cuts.assign(**{k: v for k, v in record.items() if k in ("host", "eta", "k", "star_host")}))
    return dict(rows=rows, graphs=graphs)


def join_loss(raw: dict, nodes: list, g: nx.Graph) -> dict:
    """J(T) of the clique tree of g restricted to `nodes` (triangulated if needed), plug-in and corrected"""
    sub = g.subgraph(nodes).copy()
    fill = 0
    if not nx.is_chordal(sub):
        full, _ = nx.complete_to_chordal_graph(sub)
        fill = full.number_of_edges() - sub.number_of_edges()
        sub = nx.Graph(full.edges)
        sub.add_nodes_from(nodes)
    cliques = [tuple(sorted(c)) for c in nx.find_cliques(sub)]
    tree = nx.Graph()
    tree.add_nodes_from(cliques)
    for i, x in enumerate(cliques):
        for y in cliques[i + 1:]:
            tree.add_edge(x, y, weight=len(set(x) & set(y)))
    forest = nx.maximum_spanning_tree(tree) if len(cliques) > 1 else tree
    j = jc = 0.0
    for c in cliques:
        h, hc = entropy_of(*[raw[x] for x in c])
        j, jc = j + h, jc + hc
    for x, y in forest.edges:
        s = sorted(set(x) & set(y))
        if s:
            h, hc = entropy_of(*[raw[v] for v in s])
            j, jc = j - h, jc - hc
    h, hc = entropy_of(*[raw[x] for x in nodes])
    return dict(relations=len(cliques), fill_in=fill, j=j - h, j_corrected=jc - hc)


def part_d_rows(raw: dict, base_name: str, eta: float, plants: list, graphs: dict) -> list:
    rows = []
    for i, p in enumerate(plants):
        block = [p["hub"], p["c1"], p["e"], p["d"], p["a"]]
        tc = sum(entropy_of(raw[c])[0] for c in block) - entropy_of(*[raw[c] for c in block])[0]
        planted = nx.Graph([(p["hub"], p["c1"]), (p["c1"], p["e"]), (p["hub"], p["d"]), (p["a"], p["d"]), (p["a"], p["hub"])])
        rows.append(dict(host=base_name, eta=eta, plant=i, method="planted tree", tc=tc, **join_loss(raw, block, planted)))
        for method, g in graphs.items():
            rows.append(dict(host=base_name, eta=eta, plant=i, method=method, tc=tc, **join_loss(raw, block, g)))
    return rows


def role_a(c: str) -> str:
    return "planted" if c.startswith("plant") else "real"


def role_b(c: str) -> str:
    return "real"


def worker_a(name: str, eta: float, cache: str, out: str) -> None:
    sys.path.insert(0, str(HERE))
    cols = host_codes(name, Path(cache))
    hubs = choose_hubs(cols, rng_for("hubs", name))
    if not hubs:
        print(json.dumps(dict(rows=[], blocks=[], note="no usable hub")))
        return
    raw, truth, either, plants, excluded = plant(cols, hubs, eta, (name, eta))
    nodes = list(raw)
    base, base_seconds = graph_of(nodes, raw)
    record = dict(host=name, n=len(next(iter(raw.values()))), columns=len(nodes), eta=eta, hubs=len(hubs), direct_excluded=excluded,
                  base_seconds=round(base_seconds, 3))
    log = []
    res = run_methods(base, raw, role_a, record, truth, either, log)
    if log:
        pd.concat(log).to_csv(Path(out) / f"cuts_A_{name}_{eta}.csv.gz", index=False)
    print(json.dumps(dict(rows=res["rows"], blocks=part_d_rows(raw, name, eta, plants, res["graphs"])), default=float))


def worker_d2(name: str, eta: float, cache: str) -> None:
    sys.path.insert(0, str(HERE))
    import v1_cmi
    from cf3_definition_check import blind_test
    cols = host_codes(name, Path(cache))
    hubs = choose_hubs(cols, rng_for("hubs", name))
    rows = []
    if hubs:
        raw, _, _, plants, _ = plant(cols, hubs, eta, (name, eta))
        for i, pl in enumerate(plants):
            block = [pl["hub"], pl["c1"], pl["e"], pl["d"], pl["a"]]
            sub_raw = {c: raw[c] for c in block}
            base, _ = graph_of(block, sub_raw)
            columns = v1_cmi.Columns(sub_raw)
            fns = tests_of(columns, blind_test)
            tc = sum(entropy_of(sub_raw[c])[0] for c in block) - entropy_of(*[sub_raw[c] for c in block])[0]
            record = dict(host=name, eta=eta, plant=i, tc=tc, base_edges=base.number_of_edges())
            planted = nx.Graph([(pl["hub"], pl["c1"]), (pl["c1"], pl["e"]), (pl["hub"], pl["d"]), (pl["a"], pl["d"]), (pl["a"], pl["hub"])])
            rows.append(dict(record, method="planted tree", edges=planted.number_of_edges(), **join_loss(sub_raw, block, planted)))
            rows.append(dict(record, method="graph only", edges=base.number_of_edges(), **join_loss(sub_raw, block, base)))
            for method in METHODS:
                g, _, _ = v1_cmi.find_splits(base, columns, fns[method], MARGIN, "stable", 1)
                rows.append(dict(record, method=method, edges=g.number_of_edges(), **join_loss(sub_raw, block, g)))
    print(json.dumps(dict(rows=rows), default=float))


def star_join(host: dict, k: int, n: int, name: str) -> tuple:
    rng = rng_for("star", name, k, n)
    names = sorted(host, key=lambda c: -entropy_of(host[c])[0])
    d_cols = [c for c in names if int(host[c].max()) >= 2][:3]
    row = rng.integers(0, len(host[d_cols[0]]), k)
    key = rng.integers(0, k, n).astype(np.int32)
    raw = {}
    raw["K"] = np.unique(key, return_inverse=True)[1].astype(np.int32)
    for i, c in enumerate(d_cols):
        raw[f"D{i + 1}"] = np.unique(host[c][row][key], return_inverse=True)[1].astype(np.int32)
    raw["F"] = noisy_map(raw["D1"], 4, 0.2, rng)
    truth = {frozenset(e): "go" for e in [("D1", "D2"), ("D1", "D3"), ("D2", "D3"), ("F", "D2"), ("F", "D3")]}
    truth.update({frozenset(e): "stay" for e in [("K", "D1"), ("K", "D2"), ("K", "D3")]})
    either = [(frozenset(("F", "K")), frozenset(("F", "D1")))]
    for i in ("D1", "D2", "D3"):  # K is also a function of D_i: D_i and K are copies of each other
        if entropy_of(raw["K"], raw[i])[0] - entropy_of(raw[i])[0] < 1e-9:
            truth.pop(frozenset(("K", i)), None)
            for j in ("D1", "D2", "D3"):
                if j != i:
                    truth.pop(frozenset((i, j)), None)
                    truth.pop(frozenset(("K", j)), None)
                    either.append((frozenset(("K", j)), frozenset((i, j))))
    return raw, truth, either


def worker_b(name: str, k: int, cache: str, out: str) -> None:
    sys.path.insert(0, str(HERE))
    host = host_codes(name, Path(cache))
    raw, truth, either = star_join(host, k, STAR_ROWS, name)
    nodes = list(raw)
    base, base_seconds = graph_of(nodes, raw)
    record = dict(star_host=name, k=k, n=STAR_ROWS, k_seen=int(raw["K"].max()) + 1, columns=len(nodes), base_seconds=round(base_seconds, 3))
    log = []
    res = run_methods(base, raw, role_b, record, truth, either, log)
    if log:
        pd.concat(log).to_csv(Path(out) / f"cuts_B_{name}_{k}.csv.gz", index=False)
    for r, m in zip(res["rows"], METHODS):
        r["edges_kept"] = json.dumps(sorted("-".join(sorted(e)) for e in res["graphs"][m].edges))
        r["base_edge_list"] = json.dumps(sorted("-".join(sorted(e)) for e in base.edges))
    print(json.dumps(dict(rows=res["rows"]), default=float))


def worker_c(kind: str, size: int, cache: str) -> None:
    sys.path.insert(0, str(HERE))
    import v1_cmi
    import v1_value
    if kind == "rows":
        host = host_codes(SCALE_ROWS_HOST, Path(cache))
        rng = rng_for("rows", size)
        idx = rng.integers(0, len(next(iter(host.values()))), size)
        raw = {c: np.ascontiguousarray(v[idx]) for c, v in host.items()}
    else:
        z = np.load(Path(cache) / f"{SCALE_COLS_HOST}_mn.npz")
        nodes = [str(n) for n in z["nodes"]]
        keep = sorted(rng_for("cols", size).permutation(len(nodes))[:size].tolist())
        raw = {nodes[i]: np.ascontiguousarray(z["codes"][:, i], dtype=np.int32) for i in keep}
    nodes = list(raw)
    base, base_seconds = graph_of(nodes, raw)
    print(json.dumps(dict(stage="graph", seconds=base_seconds, edges=base.number_of_edges())), flush=True)
    cols = v1_cmi.Columns(raw)
    for method, fn in (("pair", "exact"), ("value", v1_value.exact_test)):
        t0 = time.perf_counter()
        _, splits, tests = v1_cmi.find_splits(base, cols, fn, MARGIN, "stable", 1)
        print(json.dumps(dict(stage=method, seconds=time.perf_counter() - t0, triples=len(tests), cuts=len(splits))), flush=True)


def watch_memory(pid: int, limit_gb: float, stop: threading.Event, hit: dict) -> None:
    while not stop.wait(10):
        cmd = ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue).WorkingSet64"]
        try:
            used = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
            if used and int(used) / 2**30 > limit_gb:
                hit["memory"] = int(used) / 2**30
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
                return
        except Exception:
            pass


def call(args: list, timeout: int, env: dict) -> tuple:
    """a worker with a time and a memory limit: (status, stdout)"""
    proc = subprocess.Popen([sys.executable, "-W", "ignore", __file__, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    stop, hit = threading.Event(), {}
    threading.Thread(target=watch_memory, args=(proc.pid, MEMORY_LIMIT_GB, stop, hit), daemon=True).start()
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        return "timeout", out
    stop.set()
    if hit:
        return f"memory {hit['memory']:.1f} GB", out
    return ("ok" if proc.returncode == 0 else "error: " + err[-400:]), out


def save(rows: list, path: Path) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="*", default=["A", "B", "C"])
    parser.add_argument("--hosts", nargs="*")
    parser.add_argument("--etas", nargs="*", type=float, default=ETAS)
    parser.add_argument("--keys", nargs="*", type=int, default=KEYS)
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_mn_cache"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--worker", nargs="*")
    args = parser.parse_args()
    if args.worker:
        kind = args.worker[0]
        if kind == "A":
            worker_a(args.worker[1], float(args.worker[2]), args.worker[3], args.worker[4])
        elif kind == "B":
            worker_b(args.worker[1], int(args.worker[2]), args.worker[3], args.worker[4])
        elif kind == "D2":
            worker_d2(args.worker[1], float(args.worker[2]), args.worker[3])
        else:
            worker_c(args.worker[1], int(args.worker[2]), args.worker[3])
        return
    bench = yaml.safe_load(open(ROOT / "benchmarks.yaml"))
    sizes = {n: os.path.getsize(ROOT / "data" / "base_datasets" / f"{n}.csv") for n in bench}
    # superconductivity is left out of Part A: Part C studies it. Quickest expected first.
    hosts = args.hosts or sorted([n for n in bench if n != SCALE_COLS_HOST], key=sizes.get)
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if "B" in args.parts:  # quickest first
        rows = []
        for name in STAR_HOSTS:
            start = time.perf_counter()
            for k in args.keys:
                st, text = call(["--worker", "B", name, str(k), str(cache), str(out)], TABLE_TIMEOUT, env)
                if st == "ok":
                    rows += json.loads(text.strip().splitlines()[-1])["rows"]
                else:
                    rows.append(dict(star_host=name, k=k, method="-", status=st))
                save(rows, out / "partB.csv")
                print(f"B {name} k={k}: {st} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "A" in args.parts:  # part D comes with it
        rows, blocks = [], []
        for name in hosts:
            start = time.perf_counter()
            status = "ok"
            for eta in args.etas:
                st, text = call(["--worker", "A", name, str(eta), str(cache), str(out)], TABLE_TIMEOUT, env)
                if st == "ok":
                    d = json.loads(text.strip().splitlines()[-1])
                    rows += d["rows"]
                    blocks += d["blocks"]
                else:
                    status = f"eta {eta}: {st}"
                    rows.append(dict(host=name, eta=eta, method="-", status=st))
                save(rows, out / "partA.csv")
                save(blocks, out / "partD.csv")
            print(f"A {name}: {status} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "D2" in args.parts:
        rows = []
        for name in hosts:
            start = time.perf_counter()
            status = "ok"
            for eta in [e for e in args.etas if e <= 0.3]:
                st, text = call(["--worker", "D2", name, str(eta), str(cache)], TABLE_TIMEOUT, env)
                if st == "ok":
                    rows += json.loads(text.strip().splitlines()[-1])["rows"]
                else:
                    status = f"eta {eta}: {st}"
                save(rows, out / "partD2.csv")
            print(f"D2 {name}: {status} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "C" in args.parts:
        rows = []
        for kind, sweep in (("rows", SCALE_ROWS), ("columns", SCALE_COLS)):
            for size in sweep:
                start = time.perf_counter()
                st, text = call(["--worker", "C", kind, str(size), str(cache)], SCALE_TIMEOUT, env)
                row = dict(sweep=kind, size=size, status=st)
                for line in (text or "").strip().splitlines():
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    row.update({f"{d['stage']}_{k}": v for k, v in d.items() if k != "stage"})
                rows.append(row)
                save(rows, out / "partC.csv")
                print(f"C {kind}={size}: {st} ({time.perf_counter() - start:.0f} s)", flush=True)
                if st != "ok":
                    break


if __name__ == "__main__":
    main()
