"""
DIADA vs Matryoshka on the AutoFeat lakes of Matryoshka's paper (benchmarks/paper/autofeat_queries.json;
Zenodo 12755408, CC BY 4.0): a base table (table_0_0.csv: target, a few features, Key_0_0) and lake
tables 1-3 joins away (connections.csv), all 1:1 on synthetic keys.

Three steps (two environments):
  prepare   (DIADA env)       the lake with the keys prefixed by "k" (as Matryoshka's prepare_data.py)
                              and unique column names, in <out>/<lake>/ (+ _metadata/)
  select    (Matryoshka env)  index the lake (category_indicators=True: text columns are candidates)
                              and augment the base table with the paper's AutoFeat settings
                              (benchmarks/paper/settings.json: top_k 20, budget 1000 s, 1 hop,
                              conditional_mahalanobis, tol 0.05, no correlation pruning), n_jobs 2;
                              selection on all rows, as in examples/covertype/run_example.py
  evaluate  (DIADA env)       join the lake along connections.csv; DIADA (C: 10 buckets {=, !=};
                              D: + {>, <=, <, >=}; E: + {>, <}) and the G-test pairs, composed once on
                              all rows (no labels involved; the target is one column among others);
                              feature sets = base table + the lake columns related to the target;
                              random forest (100 trees, min_samples_leaf 2), 5-fold stratified CV x 3
                              repeats, accuracy. Matryoshka's picks map to their lake columns (a category
                              indicator to its whole column). --max-level 1: only tables one join away.

Run with:
  python explorations/compose_once_autofeat.py prepare --lakes credit steel eyemove --raw <...>/raw/autofeat --out <...>/lakes
  <matryoshka env> python explorations/compose_once_autofeat.py select --lakes credit --out <lakes dir>
  python explorations/compose_once_autofeat.py evaluate --lakes credit --out <lakes dir> [--max-level 1] [--joins freyja]
Writes results/compose_once/autofeat/<lake>_matryoshka.json and <lake>_scores[_level1].csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE.parent / "results" / "compose_once" / "autofeat"
QUERIES = {"bioresponse": "target", "covertype": "class", "credit": "class", "eyemove": "label",
           "jannis": "class", "miniboone": "signal", "steel": "Class"}
BASE, KEY = "table_0_0.csv", "Key_0_0"


def prepare(lake: str, raw: Path, out: Path) -> None:
    import pandas as pd
    src, dst = raw / lake, out / lake
    (dst / "_metadata").mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("table_*.csv")):
        t = pd.read_csv(f, dtype={c: str for c in pd.read_csv(f, nrows=0).columns if c.startswith("Key_")})
        for c in t.columns:  # pandas renames duplicate headers to "<name>.1"
            if c.startswith("Key_"):
                t[c] = "k" + t[c].astype(str)
        t.columns = [c.replace(".", "_dup") if re.search(r"\.\d+$", c) else c for c in t.columns]
        t.to_csv(dst / f.name, index=False)
    for extra in ("tables.json", "connections.csv"):
        (dst / "_metadata" / extra).write_bytes((src / extra).read_bytes())
    print(f"{lake}: {len(list(dst.glob('table_*.csv')))} tables -> {dst}")


def select(lake: str, out: Path, jobs: int) -> None:
    import polars as pl
    import matryoshka as mk
    index = mk.LakeIndex(f"af_{lake}")
    rec = {}
    if not index.exists():
        t = time.perf_counter()
        index.build(out / lake, max_workers=1, category_indicators=True)
        rec["index_seconds"] = time.perf_counter() - t
    st = index.stats()
    rec.update(index_rows=st.rows, index_tables=st.tables_indexed, index_size=st.total_size)
    print(f"{lake}: index {st.rows:,} rows over {st.tables_indexed} tables, {st.total_size}", flush=True)
    raw = pl.read_csv(out / lake / BASE)
    target = QUERIES[lake]
    query = mk.prepare_query_table(raw, key=KEY, target=target, task="classification")
    aug = mk.Augmenter(index, task="classification", top_k=20, metric="conditional_mahalanobis", tol=0.05,
                       corr_threshold=None, n_jobs=jobs, budget_seconds=1000, exclude_tables=[BASE],
                       params={"n_hops": 1})
    t = time.perf_counter()
    res = aug.augment(query, key=KEY, target=target, debug=True)
    rec.update(augment_seconds=time.perf_counter() - t, plan=[str(p) for p in res.plan])
    RES.mkdir(parents=True, exist_ok=True)
    res.table.write_csv(RES / f"{lake}_matryoshka_table.csv")  # its augmented table, with the values it joined
    print(f"  {len(rec['plan'])} features in {rec['augment_seconds']:.0f} s: {rec['plan']}", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{lake}_matryoshka.json").write_text(json.dumps(rec, indent=1))


def join_lake(d: Path):
    import pandas as pd
    conn = pd.read_csv(d / "_metadata" / "connections.csv")
    tables = {f.name: pd.read_csv(f) for f in sorted(d.glob("table_*.csv"))}
    origin = {c: BASE for c in tables[BASE].columns}
    wide, done, frontier = tables[BASE], {BASE}, [BASE]
    while frontier:
        nxt = []
        for t in frontier:
            for _, r in conn[conn.fk_table == t].iterrows():
                if r.pk_table in done or r.fk_column not in wide.columns:
                    continue
                right = tables[r.pk_table]
                new = [c for c in right.columns if c not in wide.columns]
                wide = wide.merge(right[[r.pk_column] + new], how="left", left_on=r.fk_column, right_on=r.pk_column)
                origin.update({c: r.pk_table for c in new})
                done.add(r.pk_table)
                nxt.append(r.pk_table)
        frontier = nxt
    assert len(wide) == len(tables[BASE]), "joins must be 1:1"
    missing = set(tables) - done
    return wide, origin, missing


def join_freyja(d: Path, lake: str):
    """the wide relation from FREYJA's joins (explorations/freyja_joins.py), base row order"""
    import pandas as pd
    rec = json.loads((RES / f"{lake}_freyja.json").read_text())
    conn = pd.read_csv(d / "_metadata" / "connections.csv")
    truth = {frozenset([(r.fk_table, r.fk_column), (r.pk_table, r.pk_column)]) for _, r in conn.iterrows()}
    tables = {f.name: pd.read_csv(f) for f in sorted(d.glob("table_*.csv"))}
    origin = {c: BASE for c in tables[BASE].columns}
    wide = tables[BASE]
    for j in rec["joins"]:
        right = tables[j["right_table"]]
        new = [c for c in right.columns if c not in wide.columns and not c.startswith("Key_")]
        r = right[[j["right_column"]] + new].rename(columns={j["right_column"]: "__key"})
        wide = wide.merge(r, how="left", left_on=j["left_column"], right_on="__key").drop(columns="__key")
        origin.update({c: j["right_table"] for c in new})
        j["correct"] = frozenset([(j["left_table"], j["left_column"]), (j["right_table"], j["right_column"])]) in truth
    assert len(wide) == len(tables[BASE])
    return wide, origin, rec


def evaluate(lake: str, out: Path, max_level: int, joins: str = "declared") -> None:
    import networkx as nx
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    sys.path.insert(0, str(HERE))
    from compose_once_pilot import codes_of, compose
    target = QUERIES[lake]
    t = time.perf_counter()
    if joins == "freyja":
        wide, origin, frec = join_freyja(out / lake, lake)
        missing = set()
    else:
        wide, origin, missing = join_lake(out / lake)
    join_sec = time.perf_counter() - t
    keys = [c for c in wide.columns if c.startswith("Key_")]
    data = wide.drop(columns=keys)
    if max_level < 9:
        data = data[[c for c in data.columns if int(origin[c].split("_")[1]) <= max_level]]
    for c in data.columns:  # text -> ordinal codes by first appearance (as Matryoshka's prepare_query_table)
        if not pd.api.types.is_numeric_dtype(data[c]):
            data[c] = pd.Series(pd.factorize(data[c])[0], index=data.index).replace(-1, np.nan)
    data = data.fillna(data.median(numeric_only=True))
    y = pd.factorize(data[target])[0]
    base = [c for c in data.columns if origin[c] == BASE and c != target]
    lake_cols = [c for c in data.columns if origin[c] != BASE]
    print(f"{lake}{' (level <= %d)' % max_level if max_level < 9 else ''}: {data.shape}, joined in {join_sec:.2f} s; "
          f"{len(lake_cols)} lake columns{'; not reached: ' + str(sorted(missing)) if missing else ''}", flush=True)

    sets, costs = {"base only": base, "base + every lake column": base + lake_cols}, {"join_seconds": join_sec}
    if joins == "freyja":
        costs.update(freyja_profile_seconds=frec["profile_seconds"], freyja_online_seconds=frec["online_seconds"])
        ok = sum(j["correct"] for j in frec["joins"])
        print(f"  FREYJA: {len(frec['joins'])} joins, {ok} correct, {frec['reached']}/{frec['tables']} tables; "
              f"{len(lake_cols)} lake columns ({sum(1 for c in lake_cols if any(j['correct'] and j['right_table'] == origin[c] for j in frec['joins']))} correctly joined)", flush=True)
    mk = json.loads((RES / f"{lake}_matryoshka.json").read_text())
    costs.update({k: mk[k] for k in mk if k.endswith("seconds")})
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    picks = []
    for p in mk["plan"]:
        m = re.match(r"(table_\d+_\d+\.csv)\.(.+)$", p.strip())
        if not m:
            continue
        cands = [c for c in lake_cols if origin[c] == m.group(1) and norm(m.group(2)).startswith(norm(c))]
        if cands:
            c = max(cands, key=lambda c: len(norm(c)))
            if c not in picks:
                picks.append(c)
    if joins == "declared":
        sets["base + Matryoshka (picks as correct columns)"] = base + picks
    mt = RES / f"{lake}_matryoshka_table.csv"
    if mt.exists():  # Matryoshka's own augmented table: the values as it joined them
        m = pd.read_csv(mt)
        extra_cols = [c for c in m.columns if c not in (KEY, target) and c not in base]
        m = m[[KEY] + extra_cols].rename(columns={c: f"mk::{c}" for c in extra_cols})
        k = wide[KEY].astype(str).str.strip().str.lower()
        m[KEY] = m[KEY].astype(str).str.strip().str.lower()
        add = pd.DataFrame({KEY: k}).merge(m, on=KEY, how="left").drop(columns=KEY)
        add.index = data.index
        for c in add.columns:
            data[c] = add[c].fillna(add[c].median())
        sets["base + Matryoshka (its joined values)"] = base + list(add.columns)
    raw = data[[c for c in data.columns if not c.startswith("mk::")]].copy()
    codes = codes_of(raw)
    for pred in ["C", "D", "E"]:
        graphs, extra = compose(codes, raw, pred)
        costs[f"DIADA {pred} seconds"] = extra["cost"]["DIADA"]
        g = graphs["DIADA"]
        sets[f"base + DIADA {pred} neighbours"] = base + sorted(c for c in g.neighbors(target) if c not in base)
        sets[f"base + DIADA {pred} component"] = base + sorted(c for c in nx.node_connected_component(g, target)
                                                              if c not in base and c != target)
        if pred == "C":
            costs["G-test seconds"] = extra["cost"]["G-test"]
            sets["base + G-test neighbours"] = base + sorted(c for c in graphs["G-test"].neighbors(target) if c not in base)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    rows = []
    for name, feats in sets.items():
        rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=42)
        s = cross_val_score(rf, data[feats].to_numpy(), y, cv=cv, scoring="accuracy") if feats else np.array([np.nan])
        rows.append(dict(lake=lake, max_level=max_level, method=name, n_features=len(feats), accuracy=s.mean(),
                         sd=s.std(), columns=" ".join(feats)))
        print(f"  {name:30s} {len(feats):>3} features  accuracy {s.mean():.4f} ± {s.std():.4f}", flush=True)
    tag = ("" if max_level >= 9 else f"_level{max_level}") + ("" if joins == "declared" else f"_{joins}")
    pd.DataFrame(rows).to_csv(RES / f"{lake}_scores{tag}.csv", index=False)
    (RES / f"{lake}_costs{tag}.json").write_text(json.dumps(costs, indent=1))
    print("  seconds:", {k: round(v, 1) for k, v in costs.items()}, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "select", "evaluate"])
    ap.add_argument("--lakes", nargs="+", default=["credit", "steel", "eyemove"])
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--max-level", type=int, default=9)
    ap.add_argument("--joins", choices=["declared", "freyja"], default="declared",
                    help="the lake's connections.csv, or FREYJA's discovered joins (explorations/freyja_joins.py)")
    a = ap.parse_args()
    for lake in a.lakes:
        if a.step == "prepare":
            prepare(lake, a.raw, a.out)
        elif a.step == "select":
            select(lake, a.out, a.jobs)
        else:
            evaluate(lake, a.out, a.max_level, a.joins)


if __name__ == "__main__":
    main()
