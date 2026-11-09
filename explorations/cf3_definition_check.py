"""
Test 1 of the CF3 validation: do the cuts approved by the predicate tests really lose little
information? The reference is the definition itself, computed exactly on the table's values, so no
causal ground truth is needed (and the value test is favoured by construction: this measures how well
predicates approximate the definition, not which is the right definition).

On each MN benchmark (DIADA's labelling, 10 buckets), all methods start from the same graph: LIMA with
the two-sided test, seed 42, soundness > 4. The split step (explorations/v1_cmi.py, rule "stable") runs
with one test at a time:
  blind    pure predicates: pairs agreeing on B, any value; agree/differ patterns of A and C
  pair     V1.cmi_exact: agree/differ patterns of A and C, per value of B
  sample   V1.cmi_sample: the same with sequential sampling of pairs
  value    V1.value_space_exact: the definition, plug-in (for comparison, on the same graph)
Margin 0.2: a cut is approved if B explains 80% of the A-C information.

Budgets, for a cut of A-C through B, measured on the values:
  corrected (primary)  CMI < margin * MI with both Miller-Madow corrected (explorations/v1_value.py):
                       sampling noise of a weak link is not information. No measurable link (corrected
                       MI = 0): within budget, there is nothing to lose
  plug-in (stricter)   CMI < margin * MI on the raw counts, as in v1_value.exact_test
  above noise (check)  the same on what is left after subtracting the noise of each, the mean of 5
                       shuffles: A within each value of B for the CMI, A overall for the MI. Added after
                       a first trial on students, because Miller-Madow undercorrects with many empty cells
Decision rule fixed before the run: predicates pass if at least 90% of the removed edges stay within the
budget. Also reported: the loss in nats, and as a share of the smaller entropy of A and C.

Reverse direction, order 1: for each edge of the base graph, is there any column B of the table within
the budget? Only triples allowed by an exact bound are computed:
  I(A;C) - I(A;C|B) <= min(I(A;B), I(B;C))   (plug-in values; the identity holds for them exactly)
so the plug-in budget needs both arms >= (1 - margin) MI, and the corrected one needs both arms >
MI - margin * MI_corrected - (kA - 1)(kC - 1) kB / (2n), the largest possible correction. An edge the
reference could cut and a method kept is then: "not tested" (no such B among the common neighbours),
"refused" (tested, the test said no) or "guard" (the test said yes, the duplicate guard kept the edge).

Run with:  python explorations/cf3_definition_check.py [--datasets ...] [--cache DIR] [--level2]
Writes results/cf3_definition_check/{summary.csv, cuts_<name>.csv, triples_<name>.csv.gz, worst_cuts.csv}
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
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
OUT = paths.RESULTS_DIR / "cf3_definition_check"
TIMEOUT = 7200
LEVEL2_TIMEOUT = 1800
MARGIN = 0.2
PERMUTATIONS = 5
METHODS =["blind", "pair", "sample", "value"]


def blind_test(cols, a, b, c, margin=MARGIN):
    """pure predicates: the patterns of the pairs that agree on B, whatever the value"""
    import v1_cmi
    cmi = v1_cmi.cmi_of(cols.patterns(a, b, c).sum(0, keepdims=True))[0]
    mi = cols.mi_exact(a, c)
    d = cmi - margin * mi
    s = cmi / mi if mi > 0 else np.inf
    return dict(cmi=cmi, mi=mi, s=s, d=d, decision="small" if d < 0 else "large", order=s, pairs=0, batches=0, how="exact")


class Reference:
    """the value CMI and MI of a triple, plug-in and corrected, computed once"""

    def __init__(self, cols):
        self.cols, self.memo, self.mis = cols, {}, {}

    def mi(self, a, c):
        import v1_value as v
        key = (min(a, c), max(a, c))
        if key not in self.mis:
            st = v.strata(*v._rows(self.cols, a, None, c))
            self.mis[key] = (v.information(*st, corrected=False)[0], v.information(*st, corrected=True)[0])
        return self.mis[key]

    def noise(self, a, b, c, reps=PERMUTATIONS):
        """the plug-in CMI and MI left when A is shuffled within each value of B / overall: their noise"""
        import v1_cmi
        import v1_value as v
        extra = self.cols.pair(*b.split(v1_cmi.PAIR)) if v1_cmi.PAIR in b and b not in self.cols.codes else None
        rng = np.random.default_rng([v1_cmi.SEED, zlib.crc32(f"{a}|{b}|{c}".encode())])
        xa, xb, xc, ka, kb, kc = v._rows(self.cols, a, b, c)
        by_b = np.argsort(xb, kind="stable")
        cmi, mi = [], []
        for _ in range(reps):
            within = xa.copy()
            within[by_b] = xa[np.lexsort((rng.random(len(xa)), xb))]
            cmi.append(v.information(*v.strata(within, xb, xc, ka, kb, kc), corrected=False)[0])
            mi.append(v.information(*v.strata(rng.permutation(xa), np.zeros(len(xa), dtype=np.int64), xc, ka, 1, kc), corrected=False)[0])
        if extra:
            self.cols.forget(extra)
        return float(np.mean(cmi)), float(np.mean(mi))

    def triple(self, a, b, c):
        import v1_cmi
        import v1_value as v
        key = (min(a, c), b, max(a, c))
        if key not in self.memo:
            extra = None
            if v1_cmi.PAIR in b and b not in self.cols.codes:
                extra = self.cols.pair(*b.split(v1_cmi.PAIR))
            st = v.strata(*v._rows(self.cols, a, b, c))
            self.memo[key] = (v.information(*st, corrected=False)[0], v.information(*st, corrected=True)[0])
            if extra:
                self.cols.forget(extra)
        cmi, cmic = self.memo[key]
        mi, mic = self.mi(a, c)
        return dict(v_cmi=cmi, v_cmic=cmic, v_mi=mi, v_mic=mic, within_plugin=bool(cmi < MARGIN * mi),
                    within_corrected=bool(mic <= 0 or cmic < MARGIN * mic))


def entropy(x: np.ndarray) -> float:
    p = np.bincount(x) / len(x)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def reverse_reference(cols, ref: Reference, nodes: list, edges: list) -> dict:
    """for each base edge: does any column B of the table meet each budget? (the exact bound first)"""
    n, m = cols.n, len(nodes)
    plug, corr = np.zeros((m, m)), np.zeros((m, m))
    start = time.perf_counter()
    for i, j in itertools.combinations(range(m), 2):
        plug[i, j], corr[i, j] = plug[j, i], corr[j, i] = ref.mi(nodes[i], nodes[j])
    mi_seconds = time.perf_counter() - start
    ix = {c: i for i, c in enumerate(nodes)}
    k = np.array([cols.k[c] for c in nodes], dtype=float)
    out, computed = {}, 0
    start = time.perf_counter()
    for a, c in edges:
        i, j = ix[a], ix[c]
        mi, mic = plug[i, j], corr[i, j]
        arms = np.minimum(plug[i], plug[j])
        need = np.minimum((1 - MARGIN) * mi, mi - MARGIN * max(mic, 0) - (k[i] - 1) * (k[j] - 1) * k / (2.0 * n))
        cand = np.nonzero(arms >= need - 1e-12)[0]
        best_p, best_c = None, None
        for b in cand:
            if b in (i, j):
                continue
            computed += 1
            t = ref.triple(a, nodes[b], c)
            if t["within_plugin"] and (best_p is None or t["v_cmi"] < best_p[0]):
                best_p = (t["v_cmi"], nodes[b])
            if t["within_corrected"] and (best_c is None or t["v_cmic"] < best_c[0]):
                best_c = (t["v_cmic"], nodes[b])
        out[frozenset((a, c))] = dict(plugin=best_p[1] if best_p else None, corrected=best_c[1] if best_c else None,
                                      no_link=bool(mic <= 0))
    linked = int(sum(corr[i, j] >= 0.01 for i, j in itertools.combinations(range(m), 2)))
    base = {frozenset(e) for e in edges}
    missing = int(sum(corr[i, j] >= 0.01 and frozenset((nodes[i], nodes[j])) not in base for i, j in itertools.combinations(range(m), 2)))
    return dict(edges=out, mi_seconds=mi_seconds, seconds=time.perf_counter() - start, computed=computed,
                all_triples=m * (m - 1) * (m - 2) // 2, value_linked=linked, value_linked_not_in_graph=missing)


def cut_rows(method: str, splits: list, ref: Reference, cols, role, noise: dict) -> list:
    rows, h = [], {}
    for t in splits:
        a, b, c = t["a"], t["b"], t["c"]
        for x in (a, c):
            h.setdefault(x, entropy(cols.codes[x]))
        r = ref.triple(a, b, c)
        key = (min(a, c), b, max(a, c))
        if key not in noise:
            noise[key] = ref.noise(a, b, c)
        cmi0, mi0 = noise[key]
        loss, link = max(0.0, r["v_cmi"] - cmi0), max(0.0, r["v_mi"] - mi0)
        rows.append(dict(method=method, a=a, b=b, c=c, level=t["level"], kind="-".join(sorted((role(a), role(c)))), test_s=t["s"],
                         **r, v_s=r["v_cmic"] / r["v_mic"] if r["v_mic"] > 0 else np.nan,
                         loss_share=r["v_cmic"] / max(min(h[a], h[c]), 1e-12), noise_cmi=cmi0, noise_mi=mi0, loss_above_noise=loss,
                         link_above_noise=link, within_above_noise=bool(link <= 0 or loss < MARGIN * link)))
    return rows


def method_summary(name: str, method: str, cuts: pd.DataFrame, tests: list, g: nx.Graph, base: nx.Graph, seconds: float, rev: dict | None) -> dict:
    c = cuts[(cuts.method == method)] if len(cuts) else cuts
    s = dict(dataset=name, method=method, seconds=round(seconds, 3), base_edges=base.number_of_edges(), triples=len(tests),
             approved=sum(t["decision"] == "small" for t in tests), cuts=len(c))
    if len(c):
        s.update(within_corrected=round(100 * c.within_corrected.mean(), 1), within_plugin=round(100 * c.within_plugin.mean(), 1),
                 within_above_noise=round(100 * c.within_above_noise.mean(), 1),
                 within_above_noise_real=round(100 * c[c.kind == "real-real"].within_above_noise.mean(), 1) if (c.kind == "real-real").any() else np.nan,
                 loss_above_noise_median=round(float(c.loss_above_noise.median()), 5), loss_above_noise_p90=round(float(c.loss_above_noise.quantile(.9)), 5),
                 loss_above_noise_max=round(float(c.loss_above_noise.max()), 5), loss_above_noise_sum=round(float(c.loss_above_noise.sum()), 4),
                 loss_median=round(float(c.v_cmic.median()), 5), loss_p90=round(float(c.v_cmic.quantile(.9)), 5), loss_max=round(float(c.v_cmic.max()), 5),
                 loss_sum=round(float(c.v_cmic.sum()), 4), share_median=round(float(c.loss_share.median()), 5), share_max=round(float(c.loss_share.max()), 5),
                 cuts_over_001=int((c.v_cmic > 0.01).sum()), cuts_over_005=int((c.v_cmic > 0.05).sum()),
                 cuts_real=int((c.kind == "real-real").sum()),
                 within_corrected_real=round(100 * c[c.kind == "real-real"].within_corrected.mean(), 1) if (c.kind == "real-real").any() else np.nan)
    if rev:
        tested = {}
        for t in tests:
            tested.setdefault(frozenset((t["a"], t["c"])), {})[t["b"]] = t["decision"]
        counts = dict(ref_cuttable=0, ref_no_link=0, found=0, not_tested=0, refused=0, guard=0)
        for e, r in rev["edges"].items():
            if r["corrected"] is None and not r["no_link"]:
                continue
            counts["ref_cuttable"] += 1
            counts["ref_no_link"] += int(r["no_link"])
            a, b = tuple(e)
            if not g.has_edge(a, b):
                counts["found"] += 1
            elif any(d == "small" for d in tested.get(e, {}).values()):
                counts["guard"] += 1
            elif tested.get(e):
                counts["refused"] += 1
            else:
                counts["not_tested"] += 1
        s.update(counts)
        s["kept_not_cuttable"] = sum(1 for e, r in rev["edges"].items() if r["corrected"] is None and not r["no_link"] and g.has_edge(*tuple(e)))
        s["cut_not_cuttable"] = sum(1 for e, r in rev["edges"].items() if r["corrected"] is None and not r["no_link"] and not g.has_edge(*tuple(e)))
    return s


def worker(path: str, name: str, out: str, level2: bool) -> None:
    sys.path.insert(0, str(HERE))
    import v1_cmi
    import v1_value
    from diada.core.LIMA import Dataset
    from pc_mn_benchmark import role
    from v1_two_sided import TwoSidedLIMA
    z = np.load(path)
    nodes, codes = [str(n) for n in z["nodes"]], z["codes"]
    raw = {c: np.ascontiguousarray(codes[:, i], dtype=np.int32) for i, c in enumerate(nodes)}
    t0 = time.perf_counter()
    m = TwoSidedLIMA(Dataset(nodes, [raw[c] for c in nodes]), seed=42).run()
    s = np.maximum(m, m.T)
    base = nx.Graph()
    base.add_nodes_from(nodes)
    base.add_edges_from((nodes[i], nodes[j]) for i, j in zip(*np.nonzero(np.triu(s > 4, 1))))
    base_seconds = time.perf_counter() - t0
    del m, s
    cols = v1_cmi.Columns(raw)
    ref = Reference(cols)
    out = Path(out)
    if level2:  # V1.cmi_exact with pairs of columns: real loss of what level 2 adds
        t0 = time.perf_counter()
        g, splits, tests = v1_cmi.find_splits(base, cols, "exact", MARGIN, "stable", 2)
        rows = cut_rows("pair level 2", [t for t in splits if t["level"] == 2], ref, cols, role, {})
        pd.DataFrame(rows).to_csv(out / f"cuts_level2_{name}.csv", index=False)
        print(json.dumps(dict(dataset=name, seconds=time.perf_counter() - t0, tests_level2=sum(t["level"] == 2 for t in tests), cuts=len(rows))))
        return
    results, cuts, noise = {}, [], {}
    tests_fn = dict(blind=blind_test, pair="exact", sample="sample", value=v1_value.exact_test)
    for method in METHODS:
        t0 = time.perf_counter()
        g, splits, tests = v1_cmi.find_splits(base, cols, tests_fn[method], MARGIN, "stable", 1)
        results[method] = (g, tests, time.perf_counter() - t0)
        cuts += cut_rows(method, splits, ref, cols, role, noise)
        pd.DataFrame(cuts).to_csv(out / f"cuts_{name}.csv", index=False)
        summary = [method_summary(name, x, pd.DataFrame(cuts), results[x][1], results[x][0], base, results[x][2], None) for x in results]
        (out / f"summary_{name}.json").write_text(json.dumps(dict(rows=cols.n, columns=len(nodes), base_seconds=base_seconds, methods=summary), default=float))
    rows = []
    for t in results["value"][1]:
        a, b, c = t["a"], t["b"], t["c"]
        rows.append(dict(a=a, b=b, c=c, kind="-".join(sorted((role(a), role(c)))), **ref.triple(a, b, c)))
    tr = pd.DataFrame(rows)
    if len(tr):
        key = lambda d: (frozenset((d["a"], d["c"])), d["b"])
        for method in ("blind", "pair", "sample"):
            by = {key(t): t for t in results[method][1]}
            tr[f"{method}_s"] = [by[key(r)]["s"] for r in rows]
            tr[f"{method}_small"] = [by[key(r)]["decision"] == "small" for r in rows]
        sampled = {key(t): t for t in results["sample"][1]}
        tr["sample_pairs"] = [sampled[key(r)]["pairs"] for r in rows]
        tr.to_csv(out / f"triples_{name}.csv.gz", index=False)
    rev = reverse_reference(cols, ref, nodes, [tuple(sorted(e)) for e in base.edges])
    summary = [method_summary(name, x, pd.DataFrame(cuts), results[x][1], results[x][0], base, results[x][2], rev) for x in results]
    (out / f"summary_{name}.json").write_text(json.dumps(dict(
        rows=cols.n, columns=len(nodes), base_seconds=base_seconds, reference=dict(mi_seconds=rev["mi_seconds"], seconds=rev["seconds"], computed=rev["computed"],
        all_triples=rev["all_triples"], value_linked=rev["value_linked"], value_linked_not_in_graph=rev["value_linked_not_in_graph"]), methods=summary), default=float))


def collect(out: Path) -> None:
    rows, worst = [], []
    for f in sorted(out.glob("summary_*.json")):
        d = json.loads(f.read_text())
        ref = d.get("reference", {})
        for s in d["methods"]:
            rows.append(dict(rows=d["rows"], columns=d["columns"], base_seconds=round(d["base_seconds"], 3), reference_complete=bool(ref),
                             **{f"ref_{k}": (round(v, 3) if isinstance(v, float) else v) for k, v in ref.items()}, **s))
    if rows:
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    for f in sorted(out.glob("cuts_*.csv")):
        if f.name.startswith("cuts_level2") or f.stat().st_size < 5:
            continue
        c = pd.read_csv(f)
        worst.append(c.assign(dataset=f.stem[5:]))
    if worst:
        w = pd.concat(worst)
        w[~w.within_corrected].sort_values("v_cmic", ascending=False).to_csv(out / "worst_cuts.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_mn_cache"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--level2", action="store_true", help="also the real loss of V1.cmi_exact's level-2 cuts")
    parser.add_argument("--worker", nargs=4)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], args.worker[1], args.worker[2], args.worker[3] == "level2")
        return
    sys.path.insert(0, str(HERE))
    from pc_mn_benchmark import prepare
    bench = yaml.safe_load(open(ROOT / "benchmarks.yaml"))
    names = args.datasets or sorted(bench, key=lambda n: os.path.getsize(ROOT / "data" / "noise_mn" / f"{n}_mn_noise.csv"))
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for name in names:
        path = prepare(name, cache)
        start = time.perf_counter()
        mode = "level2" if args.level2 else "level1"
        try:
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "--worker", str(path), name, str(out), mode],
                               timeout=LEVEL2_TIMEOUT if args.level2 else TIMEOUT, env=env, capture_output=True, text=True)
            status = "ok" if r.returncode == 0 else "error: " + r.stderr[-400:]
            if args.level2 and r.returncode == 0:
                status = r.stdout.strip().splitlines()[-1]
        except subprocess.TimeoutExpired:
            status = "timeout"
        collect(out)
        print(f"{name}: {status} ({time.perf_counter() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
