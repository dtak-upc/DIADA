"""
Why DIADA (after FREYJA) trails some systems: discovery or selection? Run in the augbench image.

For each synthetic AutoFeat lake (tables linked by key columns named Key_<hop>_<id>, the same name on both sides):
  1. FREYJA's joins: how many link two columns of the same key name (correct) and how many join the query key to
     another key (Key_0_0 = Key_1_1: the values overlap, the rows do not correspond).
  2. Saves, for evaluate.py (system names prefixed "diag -"):
       diag - FREYJA all columns            every lake column FREYJA's joins bring (no selection): discovery's ceiling
       diag - true joins all columns        every lake column reachable by the true joins (same key name), no selection
       diag - DIADA <s> <kind> (true joins) DIADA on the true joins' relation
     (the true joins are an oracle: no system is given them).

Run with:  python diagnose_diada.py --lakes credit steel eyemove bioresponse jannis miniboone [--settings D E]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import LAKES, RES, save  # noqa: E402
from compose_diada import SPECS, diada_edges, labelled, materialize  # noqa: E402


def true_joins(lake: str) -> list:
    """breadth-first from the query key over same-named key columns (the lakes' own construction)"""
    s = SPECS[lake]
    cols = {f.stem: list(pd.read_csv(f, nrows=0).columns) for f in sorted((LAKES / lake).glob("*.csv"))}
    base = f"query_{lake}"
    have = {s["key"]: base}  # key name -> the table that brought it
    joins, reached, frontier = [], {base}, [s["key"]]
    while frontier:
        nxt = []
        for key in frontier:
            for t, cs in cols.items():
                if t in reached or key not in cs:
                    continue
                joins.append(dict(left_table=have[key], left_column=key, right_table=t, right_column=key))
                reached.add(t)
                for c in cs:
                    if c.startswith("Key_") and c not in have:
                        have[c] = t
                        nxt.append(c)
        frontier = nxt
    return joins


def relation(lake: str, joins: list | None):
    wide, origin, join_cols, kq = materialize(lake, joins)
    data = wide.drop(columns=[kq] + [c for c in join_cols if c in wide.columns])
    data = data.loc[:, data.nunique(dropna=True) > 1]
    lake_cols = [c for c in data.columns if origin.get(c, "query") != "query"]
    return wide, data, lake_cols, kq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", required=True)
    ap.add_argument("--settings", nargs="+", default=["D", "E"])
    ap.add_argument("--relation-only", nargs="*", default=[], help="lakes where DIADA is not run on the true joins")
    a = ap.parse_args()
    for lake in a.lakes:
        s = SPECS[lake]
        fr = json.loads((RES / lake / "_freyja.json").read_text())
        ok = [j for j in fr["joins"] if j["left_column"] == j["right_column"]]
        tj = true_joins(lake)
        tables = {j["right_table"] for j in tj}
        print(f"[{lake}] FREYJA: {len(fr['joins'])} joins, {len(ok)} on the same key name; "
              f"true joins reach {len(tables)} tables; FREYJA joins {len({j['right_table'] for j in ok})} of them "
              f"correctly", flush=True)
        for name, joins in [("FREYJA", None), ("true joins", tj)]:
            wide, data, lake_cols, kq = relation(lake, joins)
            added = wide[[kq] + lake_cols].rename(columns={kq: s["key"]}).drop_duplicates(subset=[s["key"]])
            save(lake, f"diag - {name} all columns", added, {"input_columns": len(lake_cols)})
            print(f"[{lake}] {name}: {len(lake_cols)} lake columns", flush=True)
            if name == "true joins" and lake not in a.relation_only:
                codes = labelled(data)
                for st in a.settings:
                    edges, sec = diada_edges(data, codes, st)
                    g = nx.Graph()
                    g.add_nodes_from(data.columns)
                    g.add_edges_from(edges)
                    sets = {"neighbours": sorted(set(g.neighbors(s["target"])) & set(lake_cols)),
                            "component": sorted(nx.node_connected_component(g, s["target"]) & set(lake_cols))}
                    for kind, cs in sets.items():
                        out = wide[[kq] + cs].rename(columns={kq: s["key"]}).drop_duplicates(subset=[s["key"]])
                        save(lake, f"diag - DIADA {st} {kind} (true joins)", out, {"compose_s": sec})


if __name__ == "__main__":
    main()
