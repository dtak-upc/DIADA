"""
The closest competitors on Experiment 1's cases and on the house sales candidates of exp2.py.

  CD-NOD  causal discovery on Q and T pooled, with the table as an extra variable (causal-learn, G-test, alpha 0.05:
          the setting E1's audit chose). A column joined to the table variable changed; with parents in CD-NOD's
          graph, its rule changed; without, its values.
  DoWhy   its mechanism change test per column, given a graph learned by PC on Q and T pooled (e1_dowhy.py, run in
          the union_ext environment on the case folders this script writes). A changed column with parents: rule;
          without: values.
  DCI     already in exp1.py's output (a link reported as changed = its rule changed).

Per link a-b (the links exp1.py scored), a column-level answer is read as:
  rule    one end changed, has parents, and the other end is one of them (or a neighbour, if CD-NOD left the edge
          undirected);
  values  otherwise, one end changed;
  same    neither end changed.

Run with:
  python exp1_others.py cdnod <links_csv> <out_csv>          CD-NOD on every case
  python exp1_others.py export <dowhy_dir>                   write DoWhy's subset of cases (graphs learned here)
  (union_ext) python e1_dowhy.py <dowhy_dir> <dowhy_csv>
  python exp1_others.py house <out_dir> <dowhy_dir_house>    CD-NOD and DCI on the house sales candidates, DoWhy's folders
"""

from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

import exp1

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent / "external" / "pydeps"))
sys.modules.setdefault("momentchi2", types.SimpleNamespace(hbe=None, lpb4=None, sw=None, wf=None))

DOWHY_SUBSET = lambda name: (name.startswith("syn_") and name.endswith("_0")) or \
    (name.startswith(("bn_asia_", "bn_sachs_")) and ("_0" in name)) or name in {
        "cadrift_none_0", "cadrift_virtual_0", "cadrift_real_0", "cadrift_severe_0"}


def bucket(u):
    keep = [c for c in u.columns if u[c].nunique() > 1]
    data = np.column_stack([pd.qcut(u[c], 5, labels=False, duplicates="drop") if pd.api.types.is_numeric_dtype(u[c]) and u[c].nunique() > 5
                            else pd.factorize(u[c])[0] for c in keep])
    return keep, np.nan_to_num(data).astype(int)


def cdnod(q, t, alpha=0.05):
    """(changed columns, parents per column, neighbours per column) from CD-NOD's graph."""
    from causallearn.search.ConstraintBased.CDNOD import cdnod as run
    u = pd.concat([q, t], ignore_index=True)
    keep, data = bucket(u)
    s = np.r_[np.zeros(len(q)), np.ones(len(t))].astype(int).reshape(-1, 1)
    g = run(data, s, alpha=alpha, indep_test="gsq", show_progress=False).G.graph
    n = len(keep)
    changed = {keep[i] for i in range(n) if g[i, n] != 0}
    parents = {keep[j]: {keep[i] for i in range(n) if g[j, i] == 1 and g[i, j] == -1} for j in range(n)}
    near = {keep[j]: {keep[i] for i in range(n) if i != j and g[i, j] != 0} for j in range(n)}
    return changed, parents, near


def link_answer(a, b, changed, parents, near):
    for x, o in ((a, b), (b, a)):
        if x in changed and parents.get(x) and (o in parents[x] or (o in near.get(x, set()) and x not in parents.get(o, set()))):
            return "rule"
    return "values" if (a in changed or b in changed) else "same"


def run_cdnod(links_csv, out_csv):
    links = pd.read_csv(links_csv)
    rows, secs = [], []
    for name, q, t, meta in exp1.cases():
        x = links[links.case == name]
        t0 = time.time()
        try:
            changed, parents, near = cdnod(q, t)
            err = ""
        except Exception as e:
            changed, parents, near, err = set(), {}, {}, repr(e)[:100]
        secs.append(time.time() - t0)
        for r in x.itertuples():
            rows.append(dict(case=name, a=r.a, b=r.b, cdnod="error" if err else link_answer(r.a, r.b, changed, parents, near)))
        print(name, round(secs[-1], 1), "s", sorted(changed), err, flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("median seconds", np.median(secs))


def write_dowhy_case(d: Path, q, t, meta_extra):
    sys.path.insert(0, str(HERE))
    import e1
    d.mkdir(parents=True, exist_ok=True)
    q.to_csv(d / "q.csv", index=False)
    t.to_csv(d / "t.csv", index=False)
    meta = dict(source=meta_extra.get("source", "x"), base=d.name, seed=0, y="", nodes=[], candidates={"t": meta_extra.get("kind", "")},
                graphs={"t": e1.learned_graph(q, t)})
    json.dump(meta, open(d / "meta.json", "w"))


def export(dowhy_dir):
    for name, q, t, meta in exp1.cases():
        if DOWHY_SUBSET(name):
            write_dowhy_case(Path(dowhy_dir) / name, q, t, meta)
            print(name, flush=True)


def house(out_dir, dowhy_dir):
    import dci_tests
    import exp2
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(exp2.DATA)
    q, _, cands = exp2.draw(d, 0)
    rows = []
    for k, (t, _) in cands.items():
        t0 = time.time()
        changed, parents, near = cdnod(q, t)
        cd_s = time.time() - t0
        cols = [c for c in q.columns if pd.concat([q[c], t[c]]).std() > 0]
        t0 = time.time()
        try:
            adj = dci_tests.run_dci(q[cols].astype(float), t[cols].astype(float), alpha_ug=0.1, alpha_skeleton=0.1)
            dci = sorted({tuple(sorted((cols[i], cols[j]))) for i in range(len(cols)) for j in range(len(cols)) if adj[i, j] != 0})
        except Exception as e:
            dci = [("error", repr(e)[:80])]
        dci_s = time.time() - t0
        rows.append(dict(candidate=k, cdnod_rule=sorted(c for c in changed if parents.get(c)), cdnod_values=sorted(c for c in changed if not parents.get(c)),
                         cdnod_s=round(cd_s, 1), dci_links=len(dci), dci=dci, dci_s=round(dci_s, 1)))
        write_dowhy_case(Path(dowhy_dir) / f"house_{k}", q, t, dict(source="house", kind=k))
        print(k, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "competitors.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cdnod":
        run_cdnod(sys.argv[2], sys.argv[3])
    elif cmd == "export":
        export(sys.argv[2])
    else:
        house(sys.argv[2], sys.argv[3])
