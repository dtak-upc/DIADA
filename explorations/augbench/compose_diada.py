"""
DIADA and the pairwise G-test as augmentation systems, after FREYJA's join discovery (freyja_discovery.py).
Run in the augbench image (DIADA from /diada/src).

  1. materialize  the raw query table left-joined along FREYJA's joins (keys normalized as the other systems do,
                  matryoshka.utils.common.process_key). A join on a non-unique column is made many-to-one by
                  aggregating the right table per key value first: numeric columns by mean, others by their most
                  frequent value. Lake columns are named <table>.<column>; join columns are left out of DIADA's input.
  2. compose      ONE composition of the joined relation, target included, all query rows (as every system here
                  selects on the whole query table):
                    DIADA C   10 buckets, {=, !=}                (DIADA's default)
                    DIADA D   10 buckets, {=, !=, >, <=, <, >=}  (numeric columns; binary ones too)
                    DIADA E   10 buckets, {=, !=, >, <}          (the paper's operators)
                    G-test    every pair, Bonferroni 0.01 over the pairs, on the same 10-bucket codes
                  DIADA = CompiledLIMA, edges with soundness > 4, empty_after = 1,000,000 pairs, patterns of up
                  to 3 predicates (MAX_SIZE; check_maxsize.py: on every relation where the exact search finishes,
                  the same neighbours and components, at most 18 of 20,588 edges missed; school needs the cap:
                  over 100 million patterns at size 3, out of memory beyond).
  3. features     the lake columns that are the target's neighbours in the graph, or in the target's
                  connected component (two systems per method).
Times: offline = FREYJA's profiling, online = FREYJA's queries + materialization + composition. Numba's one-off
compilation of CompiledLIMA is done first on a toy relation and not counted (printed).

Run with:  python compose_diada.py --lakes credit ... [--settings C D E G]   (G = the G-test)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Q, RES, Timer, save, specs  # noqa: E402

THRESHOLD, EMPTY_AFTER, BUCKETS, ALPHA, MAX_SIZE = 4, 1_000_000, 10, 0.01, 3
SPECS = specs()


# ------------------------------------------------------------------ 1. materialize

def materialize(lake: str, joins: list | None = None) -> tuple[pd.DataFrame, dict, set, str]:
    """joins: FREYJA's (default) or any list of {left_table, left_column, right_table, right_column}"""
    from matryoshka.utils.common import process_key
    s = SPECS[lake]
    fr = {"joins": joins} if joins is not None else json.loads((RES / lake / "_freyja.json").read_text())
    base = f"query_{lake}"
    raw = pd.read_csv(Q / lake / f"raw_{s['query_table']}")
    # the paper's 'categorical' setup (what every system's query table holds): key, categorical features, target
    raw = raw[[c for c in raw.columns if c in set(s["categorical_features"]) | {s["key"], s["target"]}]]
    tables = {base: raw}
    wide = tables[base].copy()
    origin = {c: "query" for c in wide.columns}
    name = {(base, c): c for c in wide.columns}
    join_cols = set()
    kq = "__key__"
    wide[kq] = wide[s["key"]].map(process_key)
    for j in fr["joins"]:
        right = pd.read_csv(f"/lakes/{lake}/{j['right_table']}.csv", low_memory=False)
        lc = name.get((j["left_table"], j["left_column"]))
        if lc is None or j["right_column"] not in right.columns:
            continue
        rk = "__r__"
        right[rk] = right[j["right_column"]].map(process_key)
        feats = [c for c in right.columns if c not in (j["right_column"], rk)]
        if not right[rk].is_unique:
            agg = {c: ("mean" if pd.api.types.is_numeric_dtype(right[c]) and right[c].dtype != bool else
                       (lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)) for c in feats}
            right = right.groupby(rk, as_index=False).agg(agg)
        renamed = {c: f"{j['right_table']}.{c}" for c in feats}
        right = right[[rk] + feats].rename(columns=renamed)
        left_key = wide[lc].map(process_key)
        wide = wide.assign(__l__=left_key).merge(right, how="left", left_on="__l__", right_on=rk).drop(columns=["__l__", rk])
        join_cols.update({lc, f"{j['right_table']}.{j['right_column']}"})
        for c in feats:
            origin[renamed[c]] = j["right_table"]
            name[(j["right_table"], c)] = renamed[c]
        name[(j["right_table"], j["right_column"])] = f"{j['right_table']}.{j['right_column']}"
    return wide, origin, join_cols, kq


# ------------------------------------------------------------------ 2. compose

def labelled(df: pd.DataFrame) -> dict:
    """DIADA's labelling with 10 buckets, as ordered codes (explorations/gtest_vs_diada.labelled)"""
    from diada.core.diada_tool import _label_columns
    lab = _label_columns(df.copy(), BUCKETS)
    out = {}
    for c, lc in zip(df.columns, lab.columns):
        v = lab[lc]
        # a missing value (no match in a left join) is code -1: shifted, it is its own (lowest) bucket for both methods
        out[c] = v.cat.codes.to_numpy().astype(np.int64) + 1 if isinstance(v.dtype, pd.CategoricalDtype) \
            else pd.factorize(v.astype(str), sort=True)[0].astype(np.int64)
    return out


def numeric(df: pd.DataFrame, c: str) -> bool:
    return pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool


def diada_edges(df: pd.DataFrame, codes: dict, setting: str, max_size: int | None = MAX_SIZE) -> tuple[set, float]:
    from diada.core.LIMA import Dataset
    from diada.core.LIMA.compiled import CompiledLIMA
    cols = list(df.columns)
    if setting == "C":
        ds = Dataset([f"{c}(String)" for c in cols], [codes[c].astype(np.int32) for c in cols])
    else:
        cls = Dataset
        if setting == "E":
            class PaperDataset(Dataset):  # numeric columns: {=, !=, >, <} (LIMA's operators 0, 1, 2, 4)
                def predicates(self):
                    return [(c, p) for c, k in enumerate(self.kinds) for p in ((0, 1) if k == "STRING" else (0, 1, 2, 4))]
            cls = PaperDataset
        ds = cls([f"{c}(Integer)" if numeric(df, c) else f"{c}(String)" for c in cols],
                 [codes[c] if numeric(df, c) else codes[c].astype(np.int32) for c in cols])
    t = time.perf_counter()
    m = CompiledLIMA(ds, seed=42, empty_after=EMPTY_AFTER, max_size=max_size).run()
    sec = time.perf_counter() - t
    sym = np.maximum(m, m.T)
    return {(cols[i], cols[j]) for i, j in zip(*np.nonzero(np.triu(sym > THRESHOLD, 1)))}, sec


def g_test(x: np.ndarray, y: np.ndarray) -> float:
    """the G-test p-value from the occurring cells only (explorations/gtest_vs_diada.g_test_sparse)"""
    from scipy.stats import chi2
    ny = int(y.max()) + 1
    cells, o = np.unique(x.astype(np.int64) * ny + y, return_counts=True)
    xs, ys = cells // ny, cells % ny
    r, c, n = np.bincount(x), np.bincount(y, minlength=ny), len(x)
    g = 2 * float((o * np.log(o * n / (r[xs].astype(float) * c[ys]))).sum())
    dof = max(0, (int((r > 0).sum()) - 1) * (int((c > 0).sum()) - 1))
    return 1.0 if dof == 0 else float(chi2.sf(g, dof))


def gtest_edges(codes: dict) -> tuple[set, float]:
    t = time.perf_counter()
    pairs = list(itertools.combinations(list(codes), 2))
    e = {p for p in pairs if g_test(codes[p[0]], codes[p[1]]) < ALPHA / len(pairs)}
    return e, time.perf_counter() - t


# ------------------------------------------------------------------ 3. features

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", required=True)
    ap.add_argument("--settings", nargs="+", default=["C", "D", "E", "G"])
    ap.add_argument("--discovery", choices=["freyja", "guided", "guided_lsh", "guided_mkoverlap"], default="freyja",
                    help="FREYJA's joins, or FREYJA's candidates resolved by target dependence (guided_joins.py)")  # G = the G-test
    ap.add_argument("--max-size", type=int, default=MAX_SIZE,
                    help="DIADA's pattern cap (columns per pattern, target included); 0 = no cap; a cap other than "
                         "MAX_SIZE is named in the system (the lattice-level ablation, ablation_levels.py)")
    a = ap.parse_args()
    warm = []
    for lake in a.lakes:
        s = SPECS[lake]
        if lake.endswith("_tj"):  # true-join lake (build_tj.py): every table joins on the query key, no discovery
            joins = [dict(left_table=f"query_{lake}", left_column=s["key"], right_table=f.stem, right_column=s["key"])
                     for f in sorted(Path(f"/lakes/{lake}").glob("*.csv"))]
            fr, tag = dict(joins=joins, profile_s=0.0, online_s=0.0), "true joins"
        elif a.discovery == "guided":  # FREYJA's candidates, each table joined on its most target-dependent one
            from guided_joins import resolve
            fr, tag = resolve(lake), "FREYJA guided"
        elif a.discovery.startswith("guided_"):  # another generic discovery's candidates (candidates.py), guided
            from guided_joins import resolve
            src = a.discovery.split("_", 1)[1]
            fr, tag = resolve(lake, source=src), {"lsh": "LSH guided", "mkoverlap": "Matryoshka overlap guided"}[src]
        else:
            fr, tag = json.loads((RES / lake / "_freyja.json").read_text()), "FREYJA"
        with Timer() as tm:
            wide, origin, join_cols, kq = materialize(lake, fr["joins"])
        target = s["target"]
        data = wide.drop(columns=[kq] + [c for c in join_cols if c in wide.columns])
        data = data.loc[:, data.nunique(dropna=True) > 1]  # constant columns carry no dependence
        if target not in data.columns:
            raise SystemExit(f"{lake}: target {target} constant")
        with Timer() as tl:
            codes = labelled(data)
        print(f"[{lake}] joined relation {wide.shape} in {tm.s:.1f} s; DIADA input {data.shape}, labelled in {tl.s:.1f} s", flush=True)
        if not warm and set(a.settings) - {"G"}:  # Numba compiles CompiledLIMA on its first call (once per process): done on a toy relation, untimed
            toy = pd.DataFrame({"a": np.arange(40) % 3, "b": np.arange(40) % 5, "c": (np.arange(40) % 2).astype(str)})
            with Timer() as tw:
                for st in [x for x in a.settings if x != "G"]:
                    diada_edges(toy, labelled(toy), st)
            warm.append(tw.s)
            print(f"warm-up (Numba compilation, not counted) {tw.s:.1f} s", flush=True)
        cap = a.max_size or None
        if a.max_size != MAX_SIZE:
            tag = f"{tag}, cap {a.max_size or 'none'}"
        methods = {f"DIADA {st}": (lambda st=st: diada_edges(data, codes, st, cap)) for st in a.settings if st != "G"}
        if "G" in a.settings:
            methods["G-test"] = lambda: gtest_edges(codes)
        for mname, run in methods.items():
            edges, sec = run()
            g = nx.Graph()
            g.add_nodes_from(data.columns)
            g.add_edges_from(edges)
            lake_cols = {c for c in data.columns if origin.get(c, "query") != "query"}
            sets = {"neighbours": sorted(set(g.neighbors(target)) & lake_cols),
                    "component": sorted(nx.node_connected_component(g, target) & lake_cols)}
            for kind, cols in sets.items():
                added = wide[[kq] + cols].rename(columns={kq: s["key"]}).drop_duplicates(subset=[s["key"]])
                rec = dict(offline_s=fr["profile_s"], discovery_s=fr["online_s"], materialize_s=tm.s,
                           label_s=tl.s, compose_s=sec, online_s=fr["online_s"] + tm.s + tl.s + sec,
                           edges=len(edges), input_columns=data.shape[1], max_size=a.max_size,
                           target_neighbours=sorted(g.neighbors(target)), freyja_joins=len(fr["joins"]))
                save(lake, f"{mname} {kind} ({tag})", added, rec)


if __name__ == "__main__":
    main()
