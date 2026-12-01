"""
Does DIADA's graph catch jannis' V9 (R^2 0.95 from the other columns, but linear correlation <= 0.25)
under other predicate settings? Same training rows as explorations/compose_once_pilot.py.

Settings (LIMA = the jar's engine; the column kind comes from the name suffix):
  A raw, unordered   raw values, {=, !=}                     (name "(String)", values factorized)
  B raw, ordered     raw values, {=, !=, >, <=, <, >=}       (name "(Double)", float32 values)
  C buckets, unord.  DIADA's default: 10 buckets, {=, !=}    (diada_tool._label_columns)
  D buckets, ordered the same 10 buckets, ordered by bucket, {=, !=, >, <=, <, >=}
  E buckets, paper's  the same, with the paper's {=, !=, <, >} (no <=, >=)
Edges: soundness > 4 (as in pc_mn_benchmark.py / compose_once_pilot.py).

For each setting: seconds, edges, components, V9's neighbours and its best soundness, and the
LightGBM score of V9 (and of every target) from its DIADA neighbours.

Run with:  python explorations/compose_once_predicates.py [--dataset jannis] [--focus V9]
Writes results/compose_once/predicates_<dataset>.csv (one row per setting x target)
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
from compose_once_pilot import OUT, classification, fit_score, load_split  # noqa: E402


def bucket_codes(train: pd.DataFrame) -> dict:
    """DIADA's 10 buckets, as ordered codes (the bucket's position)"""
    from diada.core.diada_tool import _label_columns
    lab = _label_columns(train.copy(), 10)
    out = {}
    for c, lc in zip(train.columns, lab.columns):
        s = lab[lc]
        out[c] = s.cat.codes.to_numpy().astype(np.int64) if isinstance(s.dtype, pd.CategoricalDtype) \
            else pd.factorize(s.astype(str), sort=True)[0].astype(np.int64)
    return out


def dataset(train: pd.DataFrame, setting: str):
    from diada.core.LIMA import Dataset
    if setting.startswith("E"):  # D's input, numeric columns with {=, !=, >, <} only
        d = dataset(train, "D buckets, ordered")
        return _paper_dataset()(d.columns, d.values)
    cols = list(train.columns)
    num = lambda c: pd.api.types.is_numeric_dtype(train[c]) and not isinstance(train[c].dtype, pd.CategoricalDtype)
    if setting.startswith("A"):
        return Dataset([f"{c}(String)" for c in cols],
                       [pd.factorize(train[c])[0].astype(np.int32) for c in cols])
    if setting.startswith("B"):
        return Dataset([f"{c}(Double)" if num(c) else f"{c}(String)" for c in cols],
                       [train[c].to_numpy(np.float32) if num(c) else pd.factorize(train[c])[0].astype(np.int32) for c in cols])
    b = bucket_codes(train)
    if setting.startswith("C"):
        return Dataset([f"{c}(String)" for c in cols], [b[c].astype(np.int32) for c in cols])
    return Dataset([f"{c}(Integer)" if num(c) else f"{c}(String)" for c in cols],
                   [b[c] if num(c) else b[c].astype(np.int32) for c in cols])


def _paper_dataset():
    from diada.core.LIMA import Dataset

    class PaperDataset(Dataset):
        """numeric columns get {=, !=, >, <} (LIMA's operators 0, 1, 2, 4) instead of all six"""
        def predicates(self):
            return [(c, p) for c, k in enumerate(self.kinds) for p in ((0, 1) if k == "STRING" else (0, 1, 2, 4))]
    return PaperDataset


SETTINGS = ["A raw, unordered", "B raw, ordered", "C buckets, unordered", "D buckets, ordered"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="jannis")
    ap.add_argument("--focus", default="V9")
    a = ap.parse_args()
    from diada.core.LIMA import LIMA
    label, df, train, test, _, _ = load_split(a.dataset)
    cols = list(train.columns)
    rows = []
    for setting in SETTINGS:
        d = dataset(train, setting)
        t = time.perf_counter()
        m = LIMA(d, seed=42).run()
        sec = time.perf_counter() - t
        s = np.maximum(m, m.T)
        g = nx.Graph()
        g.add_nodes_from(cols)
        g.add_edges_from((cols[i], cols[j]) for i, j in zip(*np.nonzero(np.triu(s > 4, 1))))
        comps = sorted((len(c) for c in nx.connected_components(g)), reverse=True)
        f = cols.index(a.focus)
        best = sorted(((float(s[f, j]), cols[j]) for j in range(len(cols)) if j != f), reverse=True)[:4]
        print(f"{setting}: {sec:.1f} s, {g.number_of_edges()} edges, components {comps[:3]}... "
              f"({sum(c == 1 for c in comps)} isolated)", flush=True)
        print(f"  {a.focus}: neighbours {sorted(g.neighbors(a.focus))}; best soundness {[(c, round(v, 1)) for v, c in best]}", flush=True)
        for target in cols:
            neigh = sorted(g.neighbors(target))
            score, _, _ = fit_score(train, test, target, neigh, classification(df[target], target == label))
            rows.append(dict(setting=setting, target=target, n_neighbours=len(neigh), score=score, seconds=sec,
                             edges=g.number_of_edges(), component=len(nx.node_connected_component(g, target))))
        r = pd.DataFrame([x for x in rows if x["setting"] == setting])
        print(f"  {a.focus} from its neighbours: {r.set_index('target').loc[a.focus, 'score']:.3f}; "
              f"isolated targets {(r.n_neighbours == 0).sum()}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"predicates_{a.dataset}.csv", index=False)


if __name__ == "__main__":
    main()
