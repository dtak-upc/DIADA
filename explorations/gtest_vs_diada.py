"""
Where does DIADA's graph differ from a plain pairwise G-test (every pair, Bonferroni 0.01 over the pairs,
explorations/compare_bnlearn.g_pairs)? Three tests. DIADA = CompiledLIMA (the same output as LIMA),
edges with soundness > 4; settings as in explorations/compose_once_predicates.py
(C: buckets {=, !=}; E: buckets {=, !=, >, <}; B: raw values {=, !=, >, <=, <, >=}).

  rows      covertype (Matryoshka's AutoFeat lake, joined along its declared join graph; 55 columns),
            subsamples of 1k ... 423k rows: edges, how many are weak (plug-in MI of the 10-bucket codes
            < 0.005 nats), seconds. Does the G-test's graph fill up with rows while DIADA's does not?
  buckets   jannis' training rows (compose-once pilot split), the G-test and DIADA E with 5 ... 100 buckets,
            and DIADA B on the raw values: edges, and the pilot's check (LightGBM from each target's
            neighbours: predictable targets missed, share within 0.02 of all columns).
  highcard  jannis' training rows + injected text columns: independent of everything (a row id; random
            values with 50,000 / 5,000 / 500 levels) and high-cardinality but dependent (V9, V8 rounded
            to 4 decimals, as text): false edges (touching an independent one), found dependent ones.

Run with:  python explorations/gtest_vs_diada.py [rows] [buckets] [highcard] --lake <covertype lake dir>
Writes results/compose_once/gtest_vs_diada_<test>.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from compose_once_pilot import OUT, classification, fit_score, load_split, mutual_info  # noqa: E402

THRESHOLD = 4
EMPTY_AFTER = 1_000_000  # CompiledLIMA: a predicate with no match in 1M pairs is done (None: the jar's rule)


def labelled(df: pd.DataFrame, buckets: int) -> dict:
    """DIADA's labelling with `buckets` buckets, as ordered codes (compose_once_predicates.bucket_codes)"""
    from diada.core.diada_tool import _label_columns
    lab = _label_columns(df.copy(), buckets)
    out = {}
    for c, lc in zip(df.columns, lab.columns):
        s = lab[lc]
        out[c] = s.cat.codes.to_numpy().astype(np.int64) if isinstance(s.dtype, pd.CategoricalDtype) \
            else pd.factorize(s.astype(str), sort=True)[0].astype(np.int64)
    return out


def diada_edges(df: pd.DataFrame, setting: str, codes: dict | None) -> tuple[set, float]:
    """setting C / E on `codes` (bucketed), or B on the raw values"""
    from diada.core.LIMA import Dataset
    from diada.core.LIMA.compiled import CompiledLIMA
    cols = list(df.columns)
    num = lambda c: pd.api.types.is_numeric_dtype(df[c]) and not isinstance(df[c].dtype, pd.CategoricalDtype)
    if setting == "B":
        ds = Dataset([f"{c}(Double)" if num(c) else f"{c}(String)" for c in cols],
                     [df[c].to_numpy(np.float32) if num(c) else pd.factorize(df[c])[0].astype(np.int32) for c in cols])
    elif setting == "C":
        ds = Dataset([f"{c}(String)" for c in cols], [codes[c].astype(np.int32) for c in cols])
    else:
        from compose_once_predicates import _paper_dataset
        ds = _paper_dataset()([f"{c}(Integer)" if num(c) else f"{c}(String)" for c in cols],  # binary too: < and > give the direction
                              [codes[c] if num(c) else codes[c].astype(np.int32) for c in cols])
    t = time.perf_counter()
    m = CompiledLIMA(ds, seed=42, empty_after=EMPTY_AFTER).run()
    sec = time.perf_counter() - t
    s = np.maximum(m, m.T)
    return {(cols[i], cols[j]) for i, j in zip(*np.nonzero(np.triu(s > THRESHOLD, 1)))}, sec


def g_test_sparse(x: np.ndarray, y: np.ndarray) -> float:
    """compare_bnlearn.g_test without the dense table (only the cells that occur): the same p-value"""
    from scipy.stats import chi2
    ny = int(y.max()) + 1
    cells, o = np.unique(x.astype(np.int64) * ny + y, return_counts=True)
    xs, ys = cells // ny, cells % ny
    r = np.bincount(x, minlength=int(x.max()) + 1)
    c = np.bincount(y, minlength=ny)
    n = len(x)
    g = 2 * float((o * np.log(o * n / (r[xs].astype(float) * c[ys]))).sum())
    dof = max(0, (int((r > 0).sum()) - 1) * (int((c > 0).sum()) - 1))
    return 1.0 if dof == 0 else float(chi2.sf(g, dof))


def gtest_edges(codes: dict, alpha: float = 0.01) -> tuple[set, float]:
    """every pair, Bonferroni alpha over the pairs (compare_bnlearn.g_pairs, sparse)"""
    import itertools
    t = time.perf_counter()
    cols = list(codes)
    pairs = list(itertools.combinations(cols, 2))
    e = {tuple(sorted(p)) for p in pairs if g_test_sparse(codes[p[0]], codes[p[1]]) < alpha / len(pairs)}
    return e, time.perf_counter() - t


def canon(edges: set) -> set:
    return {tuple(sorted(e)) for e in edges}


# ------------------------------------------------------------------ test 1

def test_rows(lake: Path) -> None:
    from compose_once_covertype import join_lake
    wide, _ = join_lake(lake)
    data = wide.drop(columns=[c for c in wide.columns if c.startswith("Key_")])
    rows = []
    for n in [1000, 3000, 10000, 30000, 100000, len(data)]:
        df = data.sample(n=n, random_state=0).reset_index(drop=True) if n < len(data) else data
        codes = labelled(df, 10)
        mi = {}
        res = {}
        res["G-test"] = gtest_edges(codes)
        res["DIADA C"] = diada_edges(df, "C", codes)
        res["DIADA E"] = diada_edges(df, "E", codes)
        pairs = len(df.columns) * (len(df.columns) - 1) // 2
        for name, (e, sec) in res.items():
            e = canon(e)
            for a, b in e:
                if (a, b) not in mi:
                    mi[(a, b)] = mutual_info(codes[a], codes[b])
            weak = sum(mi[x] < 0.005 for x in e)
            rows.append(dict(rows=n, method=name, edges=len(e), share_of_pairs=len(e) / pairs, weak_edges=weak, seconds=sec))
            print(f"  rows {n:>7}: {name:8s} {len(e):>5} edges ({len(e) / pairs:5.1%} of pairs), {weak:>4} with MI < 0.005, {sec:6.1f} s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "gtest_vs_diada_rows.csv", index=False)


# ------------------------------------------------------------------ test 2

def neighbour_check(graph_edges: set, cols: list, train, test, df, label, all_scores: pd.Series) -> dict:
    g = nx.Graph()
    g.add_nodes_from(cols)
    g.add_edges_from(graph_edges)
    pred = all_scores[all_scores >= 0.05].index
    drops, missed, sizes = [], 0, []
    for t in pred:
        neigh = sorted(g.neighbors(t))
        sizes.append(len(neigh))
        if not neigh:
            missed += 1
        s, _, _ = fit_score(train, test, t, neigh, classification(df[t], t == label))
        drops.append(s - all_scores[t])
    drops = np.array(drops)
    return dict(missed=missed, within_002=float((drops >= -0.02).mean()), mean_drop=float(drops.mean()),
                worst_drop=float(drops.min()), mean_neighbours=float(np.mean(sizes)))


def test_buckets() -> None:
    label, df, train, test, _, _ = load_split("jannis")
    cols = list(train.columns)
    allsc = pd.read_csv(OUT / "jannis_scores.csv")
    allsc = allsc[allsc.method == "all"].set_index("target").score
    rows = []
    for b in [5, 10, 20, 50, 100]:
        codes = labelled(train, b)
        for name, (e, sec) in {"G-test": gtest_edges(codes), "DIADA E": diada_edges(train, "E", codes)}.items():
            r = dict(buckets=b, method=name, edges=len(e), seconds=sec, **neighbour_check(canon(e), cols, train, test, df, label, allsc))
            rows.append(r)
            print(f"  buckets {b:>3}: {name:8s} {len(e):>4} edges, missed {r['missed']}, within 0.02 {r['within_002']:.0%}, "
                  f"worst {r['worst_drop']:+.3f}, {r['mean_neighbours']:.1f} neighbours, {sec:.1f} s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "gtest_vs_diada_buckets.csv", index=False)
    e, sec = diada_edges(train, "B", None)
    r = dict(buckets=0, method="DIADA B (raw)", edges=len(e), seconds=sec, **neighbour_check(canon(e), cols, train, test, df, label, allsc))
    rows.append(r)
    print(f"  raw values:  DIADA B  {len(e):>4} edges, missed {r['missed']}, within 0.02 {r['within_002']:.0%}, "
          f"worst {r['worst_drop']:+.3f}, {r['mean_neighbours']:.1f} neighbours, {sec:.1f} s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "gtest_vs_diada_buckets.csv", index=False)


# ------------------------------------------------------------------ test 3

def test_highcard(empty_after: int | None = 1_000_000) -> None:
    global EMPTY_AFTER
    EMPTY_AFTER = empty_after
    _, _, train, _, _, _ = load_split("jannis")
    rng = np.random.default_rng(1)
    df = train.copy()
    n = len(df)
    noise = {"id": np.array([f"r{i}" for i in rng.permutation(n)]),
             "text_50000": np.array([f"t{v}" for v in rng.integers(0, 50000, n)]),
             "text_5000": np.array([f"t{v}" for v in rng.integers(0, 5000, n)]),
             "text_500": np.array([f"t{v}" for v in rng.integers(0, 500, n)])}
    dep = {"V9_text": df["V9"].round(4).astype(str).values, "V8_text": df["V8"].round(4).astype(str).values}
    for c, v in {**noise, **dep}.items():
        df[c] = pd.Series(v, index=df.index).astype("category")
    print("  levels:", {c: df[c].nunique() for c in list(noise) + list(dep)}, flush=True)
    codes = labelled(df, 10)
    rows = []
    for name, (e, sec) in {"G-test": gtest_edges(codes), "DIADA C": diada_edges(df, "C", codes),
                           "DIADA E": diada_edges(df, "E", codes)}.items():
        e = canon(e)
        false = sorted(x for x in e if x[0] in noise or x[1] in noise)
        found = {c: sorted(x[0] if x[1] == c else x[1] for x in e if c in x) for c in dep}
        r = dict(method=name, edges=len(e), false_edges=len(false), seconds=sec,
                 **{f"{c} neighbours": len(v) for c, v in found.items()},
                 **{f"{c} linked to {c[:2]}": (tuple(sorted((c, c[:2]))) in e) for c in dep})
        rows.append(r)
        print(f"  {name:8s} {len(e):>4} edges; false (touching an independent column): {len(false)} "
              f"{false[:6]}{'...' if len(false) > 6 else ''}; dependent: "
              + ", ".join(f"{c} {len(v)} neighbours (incl. {c[:2]}: {c[:2] in v})" for c, v in found.items()) + f"; {sec:.1f} s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "gtest_vs_diada_highcard.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*", default=["rows", "buckets", "highcard"])
    ap.add_argument("--lake", type=Path, default=Path("C:/Projects/DIADA_external/Matryoshka/examples/covertype/data"))
    a = ap.parse_args()
    for t in a.tests:
        print(f"== {t}", flush=True)
        {"rows": lambda: test_rows(a.lake), "buckets": test_buckets, "highcard": test_highcard}[t]()


if __name__ == "__main__":
    main()
