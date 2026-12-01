"""
How DoWhy's distribution_change (Budhathoki et al.) depends on what it is given, and what it costs.

  python dowhy_tests.py graph <data_dir> <out_csv> <table>   union_ext: right graph and target / reversed graph / a different target
  python dowhy_tests.py gen <out_dir>                        any env: synthetic tables for the cost test, one mechanism changed
  python dowhy_tests.py cost <gen_dir> <out_csv>             union_ext: seconds as rows and columns grow, 240 s limit
  python dowhy_tests.py ours <gen_dir> <out_csv>             main env: the same tables with our method

Same settings as ext_env.py: 500 samples for the Shapley values (the library's default is 2000), gradient boosting with 50 rounds.
The attribution is the library's default: KL divergence of the target's values, not a change in its mean.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
LIMIT = 240
CANDS = ["T1", "T2", "T3_level", "T3_flip", "T4_blend", "T5"]
SIZES = [("rows", 10, n) for n in (500, 1000, 2000, 4000, 8000)] + [("columns", c, 2000) for c in (5, 10, 20, 40, 80)]


def build(cols, edges, first, last):
    """Edges oriented by a total order: first comes first, last comes last."""
    import networkx as nx
    rank = {c: i for i, c in enumerate([first] + [c for c in cols if c not in (first, last)] + [last])}
    g = nx.DiGraph()
    g.add_nodes_from(cols)
    for a, b in edges:
        if a in rank and b in rank:
            g.add_edge(*sorted((a, b), key=rank.get))
    return g


def attribute(q, t, g, target):
    from dowhy import gcm
    gcm.config.disable_progress_bars()
    cols = list(q.columns)
    model = gcm.StructuralCausalModel(g)
    for n in g.nodes:
        if g.in_degree(n) == 0:
            model.set_causal_mechanism(n, gcm.EmpiricalDistribution())
        else:
            model.set_causal_mechanism(n, gcm.AdditiveNoiseModel(gcm.ml.create_hist_gradient_boost_regressor(max_iter=50)))
    attr, changed, *_ = gcm.distribution_change(model, q[cols].astype(float), t[cols].astype(float), target, num_samples=500, return_additional_info=True)
    return {k: float(v) for k, v in attr.items()}, sorted(k for k, v in changed.items() if v)


def graph(data, out_csv, table):
    import networkx as nx
    d = Path(data) / f"{table}_0"
    meta = json.load(open(d / "meta.json"))
    x, y = meta["x"], meta["y"]
    rows = []
    for name in CANDS:
        q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / f"{name}.csv")
        cols = list(q.columns)
        right = build(cols, meta["edges"], x, y)
        ancestors = {c: len(nx.ancestors(right, c)) for c in cols if c != y}
        other = max(ancestors, key=ancestors.get)
        for setup, g, target in (("right", right, y), ("reversed", build(cols, meta["edges"], y, x), x), ("other_target", right, other)):
            t0 = time.time()
            try:
                attr, changed = attribute(q, t, g, target)
                top = max(attr, key=lambda k: abs(attr[k])) if attr else ""
                res = dict(changed="+".join(changed), y_flagged=y in changed, top=top, top_kl=attr.get(top, 0.0), kl_of_y=attr.get(y), nodes_seen=len(attr))
            except Exception as e:
                res = dict(changed="error", detail=repr(e)[:150])
            rows.append(dict(table=table, candidate=name, truth=meta["candidates"][name], setup=setup, target=target, y=y, seconds=round(time.time() - t0, 1), **res))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(table, name, setup, res.get("changed"), flush=True)


def gen(out):
    """Each column depends on the two before it. T changes the slope of the last column only."""
    out = Path(out)
    rng = np.random.default_rng(0)
    for what, c, n in SIZES:
        d = out / f"{what}_{c}_{n}"
        d.mkdir(parents=True, exist_ok=True)
        for side in ("q", "t"):
            x = np.zeros((n, c))
            x[:, 0] = rng.normal(size=n)
            for j in range(1, c):
                past = x[:, max(0, j - 2):j]
                slope = -0.8 if side == "t" and j == c - 1 else 0.8
                x[:, j] = slope * past.mean(1) + rng.normal(size=n)
            pd.DataFrame(x, columns=[f"c{j}" for j in range(c)]).to_csv(d / f"{side}.csv", index=False)
    print("written", out)


def _run(conn, f, d):
    conn.send(f(d))


def limited(f, d):
    a, b = mp.Pipe(False)
    p = mp.Process(target=_run, args=(b, f, d))
    t0 = time.time()
    p.start()
    b.close()
    try:
        if a.poll(LIMIT):
            return a.recv(), round(time.time() - t0, 1)
        return "timeout", LIMIT
    except EOFError:
        return "error", round(time.time() - t0, 1)
    finally:
        p.terminate()
        p.join()


def run_dowhy(d):
    import networkx as nx
    q, t = pd.read_csv(Path(d) / "q.csv"), pd.read_csv(Path(d) / "t.csv")
    cols = list(q.columns)
    g = nx.DiGraph()
    g.add_nodes_from(cols)
    g.add_edges_from((cols[i], cols[j]) for j in range(1, len(cols)) for i in range(max(0, j - 2), j))
    return "+".join(attribute(q, t, g, cols[-1])[1])


def run_ours(d):
    sys.path.insert(0, str(Path(__file__).parent))
    import others
    from generate import edges
    q, t = pd.read_csv(Path(d) / "q.csv"), pd.read_csv(Path(d) / "t.csv")
    res = others.m_ours(q, t, dict(rng=np.random.default_rng(0), q_edges=lambda z: edges(z)))
    return res["answer"] + ": " + "+".join(res["columns"])


def cost(gen_dir, out_csv, f, method):
    rows, stop = [], set()
    for what, c, n in SIZES:
        if what in stop:
            continue
        answer, sec = limited(f, str(Path(gen_dir) / f"{what}_{c}_{n}"))
        rows.append(dict(method=method, grows=what, columns=c, rows_each=n, seconds=sec, answer=answer))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(rows[-1], flush=True)
        if answer == "timeout":
            stop.add(what)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "graph":
        graph(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "gen":
        gen(sys.argv[2])
    elif mode == "cost":
        cost(sys.argv[2], sys.argv[3], run_dowhy, "dowhy")
    elif mode == "ours":
        cost(sys.argv[2], sys.argv[3], run_ours, "ours")
