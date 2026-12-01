"""
Runs in the separate conda environment union_ext (Python 3.11): the code that needs its packages.

  python ext_env.py cadrift <out_dir> <repeats> [iid]   CaDrift streams: Q = before an abrupt drift, T = after, with the drifted node.
                                                  By default each column remembers its earlier rows (ewma_alpha 0.05, rho 0.5), so two
                                                  windows of a stream with no drift still differ. iid turns that memory off
                                                  with the generator's own parameters (ewma_alpha 1, rho 0).
  python ext_env.py run <data_dir> <out_csv>      DoWhy's distribution_change and the k-sparse transport maps on exported candidates

DoWhy (py-why/dowhy) is the implementation of Budhathoki et al. It needs a causal graph. It gets the most favourable one
available: DIADA's edges of Q plus X-y and W-y, oriented with X first and y last, so the true direction of the injected
changes is given to it. Reading: it reports which mechanisms changed. None: same. Only a root: values. Any other: relation.

Transport maps (inouye-lab/explaining-distribution-shifts, BaseTransport with EMD, Kulinski & Inouye) on 500 standardised rows
per table. They describe movement rather than test anything; the reading adds a shuffle test on the transport cost to say
same or differs, and names the 2 columns that move most, with how far they move on average.
"""

from __future__ import annotations

import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
EXT = Path(__file__).parent.parent / "external"


def cadrift(out, repeats, iid=False):
    sys.path.insert(0, str(EXT / "CaDrift"))
    from DAG_Utils import build_er_dag
    out = Path(out)
    n = 3000
    rows = []
    for drift in ("none", "virtual", "real", "severe"):
        for rep in range(repeats):
            random.seed(rep)
            np.random.seed(rep)
            name = f"{drift}_{rep}"
            try:
                graph, label = build_er_dag(n_features=9, p_edge=0.3, task="classification", ensure_label_parents=True, seed=rep)
                if iid:
                    for v in graph.vertices.values():
                        v.mapper.rho = 0.0
                        if hasattr(v.mapper, "ewma_alpha"):
                            v.mapper.ewma_alpha = 1.0
                kw = dict(dataset_size=2 * n, intervention_prob=0.0, missing_prob=0.0)
                if drift != "none":
                    kw.update(drift_points=[n], drift_sizes=[1], drift_types=[drift], drift_types_time=["abrupt"])
                samples = pd.DataFrame(graph.generate(**kw))
                drop = [c for c in samples.columns if c.lower() in ("drift", "concept", "drift_flag")]
                samples = samples.drop(columns=drop).apply(pd.to_numeric, errors="coerce")
                nodes = sorted({getattr(v, "name", str(v)) for v in (getattr(graph, "drifted_nodes", []) or [])})
                if drift == "severe":
                    nodes = ["y"]
                d = out / f"cadrift_{name}"
                d.mkdir(parents=True, exist_ok=True)
                samples.iloc[:n].dropna().to_csv(d / "q.csv", index=False)  # split first: the drift point is a row number
                samples.iloc[n:].dropna().to_csv(d / "t.csv", index=False)
                parents = {k: [getattr(p, "name", str(p)) for p in getattr(v, "parents", [])] for k, v in graph.vertices.items()}
                roots_ = [k for k, v in parents.items() if not v]
                json.dump(dict(drift=drift, nodes=nodes, parents=parents, rep=rep, base=f"cadrift_{drift}", seed=rep, x=roots_[0], y="y", w="",
                               candidates={"t": drift}, dag=[[p, k] for k, v in parents.items() for p in v]), open(d / "meta.json", "w"))
                rows.append(name)
                print(name, "nodes", nodes, samples.shape, flush=True)
            except Exception as e:
                print(name, "failed", repr(e)[:200], flush=True)
    print(len(rows), "streams")


def order_graph(cols, edges, x, y):
    import networkx as nx
    rank = {c: i for i, c in enumerate([x] + [c for c in cols if c not in (x, y)] + [y])}
    g = nx.DiGraph()
    g.add_nodes_from(cols)
    for a, b in edges:
        if a in rank and b in rank:
            g.add_edge(*sorted((a, b), key=rank.get))
    return g


def dowhy_method(q, t, meta):
    from dowhy import gcm
    cols = list(q.columns)
    if "dag" in meta:  # CaDrift: the true graph
        import networkx as nx
        g = nx.DiGraph()
        g.add_nodes_from(cols)
        g.add_edges_from(meta["dag"])
    else:
        g = order_graph(cols, meta["edges"], meta["x"], meta["y"])
    model = gcm.StructuralCausalModel(g)
    for n in g.nodes:
        if g.in_degree(n) == 0:
            model.set_causal_mechanism(n, gcm.EmpiricalDistribution())
        else:
            model.set_causal_mechanism(n, gcm.AdditiveNoiseModel(gcm.ml.create_hist_gradient_boost_regressor(max_iter=50)))
    a, b = q[cols].astype(float), t[cols].astype(float)

    attr, changed, *_ = gcm.distribution_change(model, a, b, meta["y"], num_samples=500, return_additional_info=True)
    names = [k for k, v in changed.items() if v]
    roots = {n for n in g.nodes if g.in_degree(n) == 0}
    answer = "same" if not names else "relation" if any(n not in roots for n in names) else "values"
    top = max(attr, key=lambda k: abs(attr[k])) if attr else ""
    return dict(answer=answer, columns="+".join(names), detail=f"KL attribution for the values of {meta['y']}: largest {top} = {attr.get(top, 0):.3g}")


def transport_method(q, t, meta, n=500):
    sys.path.insert(0, str(EXT / "explaining-distribution-shifts" / "notebooks"))
    import ot
    cols = list(q.columns)
    s = pd.concat([q[cols], t[cols]]).astype(float).std().replace(0, 1)
    rng = np.random.default_rng(0)
    a = (q[cols].astype(float) / s).sample(min(n, len(q)), random_state=0).values
    b = (t[cols].astype(float) / s).sample(min(n, len(t)), random_state=0).values
    tr = ot.da.EMDTransport(max_iter=1e7).fit(Xs=a, Xt=b)
    moved = tr.transform(Xs=a) - a
    cost = float((moved ** 2).sum(1).mean())
    both = np.vstack([a, b])
    null = []
    for _ in range(20):
        i = rng.permutation(len(both))
        x, y = both[i[: len(a)]], both[i[len(a):]]
        null.append(float(ot.emd2(ot.unif(len(x)), ot.unif(len(y)), ot.dist(x, y), numItermax=int(1e7))))
    differs = cost > np.mean(null) + 3 * np.std(null)
    share = (moved ** 2).mean(0)
    top = np.argsort(share)[::-1][:2]
    detail = "; ".join(f"{cols[i]} moves on average {moved[:, i].mean() * s.iloc[i]:+.3g} (share of movement {share[i] / max(share.sum(), 1e-12):.0%})" for i in top)
    return dict(answer="differs" if differs else "same", columns="+".join(cols[i] for i in top) if differs else "", detail=detail)


def run(data, out_csv):
    data, rows = Path(data), []
    methods = dict(dowhy=dowhy_method, transport=transport_method)
    for d in sorted(p for p in data.iterdir() if p.is_dir()):
        meta = json.load(open(d / "meta.json"))
        for name in meta["candidates"]:
            q = pd.read_csv(d / f"q_{name}.csv" if (d / f"q_{name}.csv").exists() else d / "q.csv")
            t = pd.read_csv(d / f"{name}.csv")
            if len(sys.argv) > 4 and sys.argv[4] not in d.name:
                continue
            for m, f in methods.items():
                t0 = time.time()
                try:
                    res = f(q, t, meta)
                except Exception as e:
                    res = dict(answer="error", columns="", detail=repr(e)[:200])
                rows.append(dict(method=m, base=meta["base"], seed=meta["seed"], candidate=name, truth=meta["candidates"][name],
                                 y=meta["y"], x=meta["x"], w=meta["w"], seconds=round(time.time() - t0, 2), **res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(d.name, "done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cadrift":
        cadrift(sys.argv[2], int(sys.argv[3]), len(sys.argv) > 4)
    else:
        run(sys.argv[2], sys.argv[3])
