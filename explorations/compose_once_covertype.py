"""
Matryoshka's own example (github.com/D2IP-TUB/Matryoshka, examples/covertype): the AutoFeat covertype
lake (Zenodo 12755408): a base table (class + 4 soil indicators + Key_0_0) and 12 lake tables, 423,680
rows each, joined 1:1 through Key_0_0 -> Key_1_x (_metadata/connections.csv). Matryoshka's favourable
setting: few, multi-column tables. Matryoshka runs unmodified with examples/covertype/run_example.py
(its log: results/compose_once/covertype/matryoshka_example.log).

DIADA's side, on the same lake:
  1. join the lake along its declared join graph into one wide relation (the input of DIADA, paper §5)
  2. compose it ONCE, on the training rows only, with DIADA's default predicates (C: 10 buckets, {=, !=})
     and with the ordered ones (D: the same buckets, {=, !=, >, <=, <, >=}); the G-test pairs as baseline
  3. features for `class`: the base table's 4 columns plus the lake columns related to `class`
     (its direct neighbours, or its connected component)

Every feature set is scored with run_example.py's model and split: a random forest (100 trees,
min_samples_leaf 2, seed 42) on the 80/20 split of matryoshka.train_test_split_by_key (seed 42),
accuracy and weighted F1. Matryoshka's 8 selected columns (from its plan) are re-scored the same way.
(Matryoshka's example selects on all query rows, test rows included; DIADA composes on training rows.)

Run with:  python explorations/compose_once_covertype.py --lake <...>/examples/covertype/data [--sample 50000]
(after explorations/compose_once_covertype_mk.py, which records Matryoshka's rows, split and plan)
Writes results/compose_once/covertype/scores_sample<N>.csv and costs_sample<N>.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from compose_once_pilot import OUT, codes_of, compose  # noqa: E402

OUT = OUT / "covertype"
SEED = 42
BASE, KEY, TARGET = "table_0_0.csv", "Key_0_0", "class"


def join_lake(lake: Path) -> tuple[pd.DataFrame, dict]:
    """the wide relation along connections.csv's tree (base -> level 1 -> level 2), base row order"""
    conn = pd.read_csv(lake / "_metadata" / "connections.csv")
    tables = {f.name: pd.read_csv(f) for f in sorted(lake.glob("table_*.csv"))}
    origin = {c: BASE for c in tables[BASE].columns}
    wide = tables[BASE]
    done, frontier = {BASE}, [BASE]
    while frontier:
        nxt = []
        for t in frontier:
            for _, r in conn[conn.fk_table == t].iterrows():
                if r.pk_table in done:
                    continue
                right = tables[r.pk_table]
                new = [c for c in right.columns if c not in wide.columns]
                wide = wide.merge(right[[r.pk_column] + new], how="left", left_on=r.fk_column, right_on=r.pk_column,
                                  suffixes=("", "_dup"))
                origin.update({c: r.pk_table for c in new})
                done.add(r.pk_table)
                nxt.append(r.pk_table)
        frontier = nxt
    assert len(wide) == len(tables[BASE]) and len(done) == len(tables)
    return wide, origin


def matryoshka_columns(plan: list, wide: pd.DataFrame, origin: dict) -> list:
    """plan entries, e.g. table_1_2.csv.horizontaldistancetohydrology_min -> the lake column"""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    cols = []
    for line in plan:
        m = re.match(r"(table_\d+_\d+\.csv)\.(\S+)$", line.strip())
        if not m:
            continue
        table, feat = m.group(1), re.sub(r"__\d+_\d+_\d+$", "", m.group(2))
        base = feat.rsplit("_", 1)[0]  # drop the aggregate (_min, _median, ...): the join is 1:1
        hit = [c for c in wide.columns if origin.get(c) == table and norm(c) == norm(base)]
        if hit and hit[0] not in cols:
            cols.append(hit[0])
    return cols


def score(train, test, feats) -> dict:
    t = time.perf_counter()
    m = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED, min_samples_leaf=2)
    m.fit(train[feats].to_numpy(), train[TARGET].to_numpy())
    p = m.predict(test[feats].to_numpy())
    return dict(n_features=len(feats), accuracy=accuracy_score(test[TARGET], p),
                f1_weighted=f1_score(test[TARGET], p, average="weighted"), fit_seconds=time.perf_counter() - t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lake", required=True)
    ap.add_argument("--sample", type=int, default=50000, help="the rows of compose_once_covertype_mk.py --sample N")
    ap.add_argument("--max-level", type=int, default=2, help="1: only the tables one join from the base (Matryoshka's 1 hop)")
    ap.add_argument("--hops", type=int, default=1, help="Matryoshka's n_hops (its run's file)")
    a = ap.parse_args()
    lake = Path(a.lake)
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    wide, origin = join_lake(lake)
    join_sec = time.perf_counter() - t
    keys = [c for c in wide.columns if c.startswith("Key_")]
    tag = f"sample{a.sample}" + ("" if a.hops == 1 else f"_hops{a.hops}")
    mk = json.loads((OUT / f"matryoshka_{tag}.json").read_text())
    if a.max_level < 2:  # drop the level-2 tables (table_2_*)
        wide = wide[[c for c in wide.columns if not origin[c].startswith("table_2_")]]
        tag += "_level1"  # Matryoshka's rows, split and plan
    data = wide.drop(columns=keys).set_index(wide[KEY].astype(str).str.strip().str.lower())
    train = data.loc[[str(k) for k in mk["train_keys"]]].reset_index(drop=True)
    test = data.loc[[str(k) for k in mk["test_keys"]]].reset_index(drop=True)
    print(f"wide relation {data.shape} joined in {join_sec:.1f} s; train {len(train)}, test {len(test)}", flush=True)

    base = [c for c in data.columns if origin[c] == BASE and c != TARGET]
    lake_cols = [c for c in data.columns if origin[c] != BASE]
    costs = dict(join_seconds=join_sec)
    sets = {"base only (query table)": base, "base + every lake column": base + lake_cols}
    mk_cols = matryoshka_columns(mk["plan"], wide, origin)
    costs["Matryoshka seconds"] = mk["seconds"]
    if mk_cols:
        sets["base + Matryoshka"] = base + mk_cols
    codes = codes_of(train)
    for pred in ["C", "D", "E"]:
        t = time.perf_counter()
        graphs, extra = compose(codes, train, pred)
        costs[f"DIADA {pred} seconds"] = extra["cost"]["DIADA"]
        g = graphs["DIADA"]
        comps = sorted((len(c) for c in nx.connected_components(g)), reverse=True)
        costs[f"DIADA {pred} components"] = comps
        neigh = [c for c in g.neighbors(TARGET) if c not in base]
        comp = [c for c in nx.node_connected_component(g, TARGET) if c not in base and c != TARGET]
        sets[f"base + DIADA {pred} neighbours"] = base + sorted(neigh)
        sets[f"base + DIADA {pred} component"] = base + sorted(comp)
        print(f"DIADA {pred}: {extra['cost']['DIADA']:.1f} s, {g.number_of_edges()} edges, components {comps[:4]}..., "
              f"class neighbours {sorted(g.neighbors(TARGET))}", flush=True)
        if pred == "C":
            costs["G-test seconds"] = extra["cost"]["G-test"]
            sets["base + G-test neighbours"] = base + sorted(c for c in graphs["G-test"].neighbors(TARGET) if c not in base)
    rows = []
    for name, feats in sets.items():
        r = dict(method=name, **score(train, test, feats), columns=" ".join(feats))
        rows.append(r)
        print(f"  {name:32s} {r['n_features']:>3} features  acc {r['accuracy']:.4f}  f1 {r['f1_weighted']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"scores_{tag}.csv", index=False)
    (OUT / f"costs_{tag}.json").write_text(json.dumps(costs, indent=1))


if __name__ == "__main__":
    main()
