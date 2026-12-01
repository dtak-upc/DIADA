"""
Does capping DIADA's pattern size (CompiledLIMA max_size) change the augmentation? Run in the augbench image.
For each lake and setting: the edges (soundness > 4), the target's neighbours and its component with the pattern
size capped at 2 and 3, against the exact search (no cap), on the relation compose_diada.py builds (FREYJA's joins;
every table on the key for the _tj lakes). A lake/setting whose exact search is too slow is run capped only.

Run with:  python check_maxsize.py --lakes credit ... [--settings C D E] [--sizes 2 3] [--no-exact school]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RES  # noqa: E402
from compose_diada import SPECS, diada_edges, labelled, materialize  # noqa: E402


def relation(lake):
    s = SPECS[lake]
    joins = None
    if lake.endswith("_tj"):
        joins = [dict(left_table=f"query_{lake}", left_column=s["key"], right_table=f.stem, right_column=s["key"])
                 for f in sorted(Path(f"/lakes/{lake}").glob("*.csv"))]
    wide, origin, join_cols, kq = materialize(lake, joins)
    data = wide.drop(columns=[kq] + [c for c in join_cols if c in wide.columns])
    data = data.loc[:, data.nunique(dropna=True) > 1]
    return data, labelled(data), {c for c in data.columns if origin.get(c, "query") != "query"}


def picks(edges, cols, target, lake_cols):
    g = nx.Graph()
    g.add_nodes_from(cols)
    g.add_edges_from(edges)
    return set(g.neighbors(target)) & lake_cols, nx.node_connected_component(g, target) & lake_cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", required=True)
    ap.add_argument("--settings", nargs="+", default=["C", "D", "E"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--no-exact", nargs="*", default=[], help="lake:setting (or lake) whose exact search is skipped")
    a = ap.parse_args()
    toy = pd.DataFrame({"a": np.arange(40) % 3, "b": np.arange(40) % 5, "c": (np.arange(40) % 2).astype(str)})
    for st in a.settings:
        diada_edges(toy, labelled(toy), st)
    out, rows = RES / "maxsize_check.csv", []
    for lake in a.lakes:
        data, codes, lake_cols = relation(lake)
        target = SPECS[lake]["target"]
        for st in a.settings:
            runs = {}
            for m in a.sizes + ([0] if lake not in a.no_exact and f"{lake}:{st}" not in a.no_exact else []):
                edges, sec = diada_edges(data, codes, st, m)
                runs[m] = (edges, sec) + picks(edges, data.columns, target, lake_cols)
            ref = runs.get(0)
            for m, (edges, sec, nb, comp) in runs.items():
                r = dict(lake=lake, setting=st, max_size=m or "exact", columns=data.shape[1], seconds=round(sec, 2),
                         edges=len(edges), neighbours=len(nb), component=len(comp))
                if ref is not None:
                    r.update(edges_missed=len(ref[0] - edges), edges_extra=len(edges - ref[0]),
                             same_neighbours=nb == ref[2], same_component=comp == ref[3])
                rows.append(r)
                print(json.dumps(r), flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
