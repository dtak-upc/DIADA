"""
Where V1.cmi_exact's link errors come from, against the network (explorations/v1_cmi_experiment.py
results, 20,000 rows).

False positives (an edge kept between A and C that is not an arc), by the first reason that applies:
  independent     A and C are independent in the network (d-separated by nothing): the base graph's
                  dependence is false; no conditioning is needed, a marginal test would drop it
  single, tested  some single column B separates A and C in the network and a triangle A-B-C was
                  tested, but no split was applied (kept by the test, or the triangle was already
                  broken by an earlier split)
  single, absent  some single column B separates them, but B is not linked to both A and C in the
                  base graph, so A-B-C was never tested
  needs a set     no single column separates A and C: only two or more columns at once do (e.g. both
                  parents), which a triangle test cannot express
False negatives (an arc missing):
  base            the base graph (two-sided LIMA) never had the edge
  split           the edge was removed by a split; with the network's exact s of the triangle used

Run with:  python explorations/v1_cmi_errors.py      Writes results/v1_cmi/errors.csv, errors.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

from diada import paths

sys.path.insert(0, str(Path(__file__).parent))
from ground_truth_bnlearn import load  # noqa: E402

BASE = paths.RESULTS_DIR / "v1_cmi"
NETWORKS = ["asia", "sachs", "child", "insurance", "alarm", "hailfinder", "win95pts", "andes", "pigs"]


def main() -> None:
    import argparse
    global BASE
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=str(BASE))
    BASE = Path(parser.parse_args().base)
    tri = pd.read_csv(BASE / "triangles.csv")
    rows, detail = [], []
    for name in NETWORKS:
        res = json.loads((BASE / f"_{name}_20000.json").read_text())
        model, _ = load(name)
        dag = nx.DiGraph(model.edges())
        dag.add_nodes_from(model.nodes())
        arcs = {frozenset(e) for e in model.edges()}
        base = {frozenset(e) for e in res["base"]["edges"]}
        final = {frozenset(e) for e in res["exact"]["edges"]}
        g = nx.Graph([tuple(e) for e in base])
        g.add_nodes_from(dag.nodes)
        tested = {(frozenset((t["a"], t["c"])), t["b"]) for t in res["exact"]["tests"]}
        split_by = {frozenset((a, c)): b for a, b, c in res["exact"]["splits"]}
        out = dict(network=name, arcs=len(arcs), edges=len(final), right=len(final & arcs))
        for e in final - arcs:
            a, c = sorted(e)
            if nx.is_d_separator(dag, {a}, {c}, set()):
                why = "independent"
            else:
                seps = [b for b in dag.nodes if b not in e and nx.is_d_separator(dag, {a}, {c}, {b})]
                if not seps:
                    why = "needs a set"
                elif any((e, b) in tested for b in seps):
                    why = "single, tested"
                else:
                    why = "single, absent"
            out[f"FP {why}"] = out.get(f"FP {why}", 0) + 1
            detail.append(dict(network=name, kind="FP", a=a, c=c, why=why))
        for e in arcs - final:
            a, c = sorted(e)
            if e not in base:
                why = "base"
            else:
                why = "split"
                b = split_by[e]
                x = tri[(tri.network == name) & (tri.b == b) & (((tri.a == a) & (tri.c == c)) | ((tri.a == c) & (tri.c == a)))]
                detail.append(dict(network=name, kind="FN", a=a, c=c, why=why, b=b, true_s=float(x.true_s.iloc[0]) if len(x) else None,
                                   true_mi=float(x.true_mi.iloc[0]) if len(x) else None))
                out[f"FN {why}"] = out.get(f"FN {why}", 0) + 1
                continue
            out[f"FN {why}"] = out.get(f"FN {why}", 0) + 1
            detail.append(dict(network=name, kind="FN", a=a, c=c, why=why))
        rows.append(out)
        print(out, flush=True)
    cols = ["network", "arcs", "edges", "right", "FP independent", "FP single, tested", "FP single, absent", "FP needs a set", "FN base", "FN split"]
    df = pd.DataFrame(rows).reindex(columns=cols).fillna(0)
    df.loc[len(df)] = ["all"] + [int(df[c].sum()) for c in cols[1:]]
    df.to_csv(BASE / "errors.csv", index=False)
    pd.DataFrame(detail).to_csv(BASE / "errors_detail.csv", index=False)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(int(v)) if not isinstance(v, str) else v for v in r) + " |" for r in df.itertuples(index=False)]
    (BASE / "errors.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
