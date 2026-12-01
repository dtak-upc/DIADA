"""
E1: does a method name what a candidate adds? Every method runs on the same candidates, and its own labels are mapped to our
kinds afterwards (e1_analyse.py).

Data, one folder per case with q.csv, one csv per candidate (and q_<name>.csv when a candidate has its own Q) and meta.json:
  holdout   the 5 hold-out tables of generate.py, seeds 0 and 1
  dev       the 2 development tables, seeds 0 and 1: the only data used to choose the baselines' settings
  cadrift   the clean CaDrift streams (ext_env.py cadrift ... iid), copied
  bnlearn   discrete Bayesian networks from the bnlearn repository (asia, sachs, child, insurance, alarm). Graphs and
            probabilities are theirs; the changes are ours, one per case, on a window of up to 10 columns around the changed node:
              same          two samples of the network
              mix           a root's distribution reweighted, all its values still present
              region        Q lacks one value of a root (rows with it removed), T has it
              variation     a non-root node's table of probabilities replaced
              relationship  in Q a node ignores one parent (its table averaged over that parent), in T it does not
              none          T with every column shuffled on its own
meta.json also holds, per candidate, a graph learned by PC (causal-learn, G-test on 5 buckets, alpha 0.05) on Q and T
pooled, for DoWhy, which needs one. Undirected edges are oriented by column order.

Methods (setting = what the audit varies):
  ours3, ours4   method.py (v3, frozen) and method_v4.py (the check-order fix)
  webb           the rule on Webb et al.'s pair drift (webb_measures.rule), setting = k in mean + k sd
  cdnod          CD-NOD (causal-learn), setting = "<test>:<alpha>"
  dci            DCI (causaldag 0.1a130), setting = "<alpha_ug>:<alpha_skeleton>"
  c2st           classifier two-sample test (others.m_c2st)
  dowhy          e1_dowhy.py, in the union_ext environment

Run with:  python e1.py export <out_dir> <cadrift_dir>
           python e1.py run <data_dir> <method> <out_csv> [setting] [source,source]
           python e1.py audit <data_dir> <out_csv>
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
EXT = HERE.parent / "external"
BN = HERE.parents[2] / "data" / "benchmarks" / "bnlearn"
NETS = ["asia", "sachs", "child", "insurance", "alarm"]
N = 3000
DEFAULTS = dict(webb="3", cdnod="gsq:0.01", dci="0.1:0.1")
GRID = dict(webb=["2", "3", "4"], cdnod=["gsq:0.01", "gsq:0.05", "fisherz:0.01", "fisherz:0.05"],
            dci=[f"{u}:{s}" for u in ("0.01", "0.1", "1.0") for s in ("0.05", "0.1")])


# ---------- data ----------

def learned_graph(q, t):
    """PC on Q and T pooled, the graph a practitioner without one would give DoWhy."""
    sys.path.append(str(EXT / "pydeps"))
    sys.modules.setdefault("momentchi2", types.SimpleNamespace(hbe=None, lpb4=None, sw=None, wf=None))
    from causallearn.search.ConstraintBased.PC import pc
    u = pd.concat([q, t], ignore_index=True)
    keep = [c for c in u.columns if u[c].nunique() > 1]
    data = np.column_stack([pd.qcut(u[c], 5, labels=False, duplicates="drop") if pd.api.types.is_numeric_dtype(u[c]) and u[c].nunique() > 5 else pd.factorize(u[c])[0] for c in keep])
    g = pc(np.nan_to_num(data).astype(int), 0.05, "gsq", show_progress=False).G.graph
    out = []
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            if g[i, j] == -1 and g[j, i] == 1:
                out.append([keep[i], keep[j]])
            elif g[j, i] == -1 and g[i, j] == 1:
                out.append([keep[j], keep[i]])
            elif g[i, j] != 0:
                out.append([keep[i], keep[j]])
    return out


def write_case(d, q, cands, meta, own_q=None):
    d.mkdir(parents=True, exist_ok=True)
    q.to_csv(d / "q.csv", index=False)
    meta["graphs"] = {}
    for name, t in cands.items():
        t.to_csv(d / f"{name}.csv", index=False)
        qq = q
        if own_q and name in own_q:
            own_q[name].to_csv(d / f"q_{name}.csv", index=False)
            qq = own_q[name]
        meta["graphs"][name] = learned_graph(qq, t)
    json.dump(meta, open(d / "meta.json", "w"))
    print(d.name, flush=True)


def export_tables(out):
    from generate import DEV, EXTRA, HOLDOUT, KINDS, build
    for source, bases in (("dev", DEV), ("holdout", HOLDOUT)):
        for base in bases:
            for seed in (0, 1):
                r = build(base, seed, hard=False, strict=True, extras=True)
                if r is None:
                    continue
                meta = dict(source=source, base=base, seed=seed, x=r["x"], y=r["y"], w=r["w"], nodes=[],
                            candidates={c: {**KINDS, **EXTRA}[c] for c in r["cands"]})
                write_case(Path(out) / f"{base}_{seed}", r["q"], r["cands"], meta, r["own_q"])


def export_cadrift(out, cadrift_dir):
    for d in sorted(Path(cadrift_dir).iterdir()):
        if not (d / "meta.json").exists():
            continue
        meta = json.load(open(d / "meta.json"))
        q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / "t.csv")
        meta.update(source="cadrift", base=f"cadrift_{meta['drift']}", seed=meta["rep"], candidates={"t": meta["drift"]})
        write_case(Path(out) / d.name, q, {"t": t}, meta)


def bn_load(name):
    from pgmpy.readwrite import BIFReader
    return BIFReader(string=gzip.open(BN / f"{name}.bif.gz", "rt").read()).get_model()


def bn_sample(model, n, seed):
    from pgmpy.sampling import BayesianModelSampling
    return BayesianModelSampling(model).forward_sample(size=n, seed=seed, show_progress=False)


def window(model, v, size=10):
    """The changed node and its nearest neighbours in the network, up to size columns."""
    g = model.to_undirected() if hasattr(model, "to_undirected") else None
    seen, frontier = [v], [v]
    while frontier and len(seen) < size:
        nxt = []
        for a in frontier:
            for b in sorted(set(model.predecessors(a)) | set(model.successors(a))):
                if b not in seen and len(seen) < size:
                    seen.append(b)
                    nxt.append(b)
        frontier = nxt
    return seen


def with_cpd(model, v, values):
    from pgmpy.factors.discrete import TabularCPD
    cpd = model.get_cpds(v)
    ev = cpd.variables[1:]
    new = TabularCPD(v, int(cpd.variable_card), values, evidence=ev or None, evidence_card=[int(c) for c in cpd.cardinality[1:]] or None,
                     state_names={k: cpd.state_names[k] for k in cpd.variables})
    m = model.copy()
    m.remove_cpds(m.get_cpds(v))
    m.add_cpds(new)
    return m


def effect(cpd, p):
    """How much a node's distribution moves across the values of parent p (mean total variation)."""
    vals = cpd.get_values().reshape([int(c) for c in cpd.cardinality])
    ax = cpd.variables.index(p)
    moved = np.moveaxis(vals, ax, 1)
    mean = moved.mean(axis=1, keepdims=True)
    return float(0.5 * np.abs(moved - mean).sum(axis=0).mean())


def bn_case(name, kind, rep):
    rng = np.random.default_rng(1000 * NETS.index(name) + 10 * rep + ["same", "mix", "region", "variation", "relationship", "none"].index(kind))
    model = bn_load(name)
    nodes = list(model.nodes)
    roots = [v for v in nodes if not list(model.predecessors(v))]
    inner = [v for v in nodes if list(model.predecessors(v))]
    seed = int(rng.integers(1e6))
    if kind in ("same", "none"):
        v = sorted(nodes, key=lambda x: -len(list(model.successors(x))) - len(list(model.predecessors(x))))[rep % len(nodes)]
        q, t = bn_sample(model, N, seed), bn_sample(model, N, seed + 1)
        if kind == "none":
            t = t.apply(lambda c: c.sample(frac=1, random_state=int(rng.integers(1e6))).values)
    elif kind == "mix":
        v = sorted(roots, key=lambda x: -len(list(model.successors(x))))[rep % len(roots)]
        p = model.get_cpds(v).get_values()[:, 0]
        for _ in range(100):
            new = 0.4 * p + 0.6 * rng.dirichlet(np.ones(len(p)))
            if 0.5 * np.abs(new - p).sum() >= 0.15:
                break
        q, t = bn_sample(model, N, seed), bn_sample(with_cpd(model, v, new.reshape(-1, 1)), N, seed + 1)
    elif kind == "region":
        v = sorted(roots, key=lambda x: -len(list(model.successors(x))))[rep % len(roots)]
        cpd = model.get_cpds(v)
        p = cpd.get_values()[:, 0]
        k = int(np.argmin(np.abs(p - 0.3)))
        state = cpd.state_names[v][k]
        big = bn_sample(model, int(N / max(1 - p[k], 0.05) * 1.3) + 100, seed)
        q, t = big[big[v] != state].head(N).reset_index(drop=True), bn_sample(model, N, seed + 1)
    elif kind == "variation":
        v = sorted(inner, key=lambda x: -len(list(model.successors(x))) - len(list(model.predecessors(x))))[rep % len(inner)]
        vals = model.get_cpds(v).get_values()
        new = np.column_stack([0.3 * vals[:, j] + 0.7 * rng.dirichlet(np.ones(vals.shape[0])) for j in range(vals.shape[1])])
        q, t = bn_sample(model, N, seed), bn_sample(with_cpd(model, v, new), N, seed + 1)
    else:  # relationship: the strongest parent links first
        links = sorted(((effect(model.get_cpds(c), p), c, p) for c in inner for p in model.predecessors(c)), reverse=True)
        _, v, par = links[rep % len(links)]
        cpd = model.get_cpds(v)
        cards = [int(c) for c in cpd.cardinality]
        vals = cpd.get_values().reshape(cards)
        ax = cpd.variables.index(par)
        flat = np.broadcast_to(vals.mean(axis=ax, keepdims=True), vals.shape).reshape(cards[0], -1)
        q, t = bn_sample(with_cpd(model, v, flat), N, seed), bn_sample(model, N, seed + 1)
        v = [v, par]
    changed = v if isinstance(v, list) else [v]
    cols = window(model, changed[0])
    for c in changed:
        if c not in cols:
            cols = cols[:-1] + [c]
    q, t = q[cols].astype(str), t[cols].astype(str)
    return q, t, changed, cols


def export_bnlearn(out, reps=2):
    for name in NETS:
        for kind in ("same", "mix", "region", "variation", "relationship", "none"):
            for rep in range(reps):
                q, t, changed, cols = bn_case(name, kind, rep)
                meta = dict(source="bnlearn", base=f"bn_{name}", seed=rep, x=changed[0], y=changed[-1], w="", nodes=changed,
                            candidates={"t": kind}, columns=cols)
                write_case(Path(out) / f"bn_{name}_{kind}_{rep}", q, {"t": t}, meta)


# ---------- methods ----------

def m_ours(q, t, ctx, version):
    import importlib
    mod = importlib.import_module("method_v4" if version == 4 else "method")
    p = mod.characterise(q, t, ctx["rng"], q_edges=ctx["q_edges"](q))
    changed = {c for x in p["pairs"] if x["kind"] != "consistent" for c in x["pair"].split("|")}
    return dict(answer=p["label"], columns="+".join(sorted(set(p["roots"]) | set(p["separators"]) | changed)))


def m_webb(q, t, ctx, setting):
    import webb_measures as W
    answer, cols = W.rule(q, t, ctx["rng"], k=float(setting))
    return dict(answer=answer, columns=cols)


def m_cdnod(q, t, ctx, setting):
    import others
    test, alpha = setting.split(":")
    sys.path.append(str(EXT / "pydeps"))
    sys.modules.setdefault("momentchi2", types.SimpleNamespace(hbe=None, lpb4=None, sw=None, wf=None))
    from causallearn.search.ConstraintBased.CDNOD import cdnod
    a, b = others.together(q, t)
    u = pd.concat([a, b], ignore_index=True)
    keep = [c for c in u.columns if u[c].nunique() > 1]
    if test == "gsq":
        data = np.nan_to_num(np.column_stack([pd.qcut(u[c], 5, labels=False, duplicates="drop") if u[c].nunique() > 5 else pd.factorize(u[c])[0] for c in keep])).astype(int)
    else:
        x = u[keep].fillna(u[keep].mean())
        data = ((x - x.mean()) / x.std()).values
    s = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int).reshape(-1, 1)
    g = cdnod(data, s, alpha=float(alpha), indep_test=test, show_progress=False).G.graph
    n = len(keep)
    near = [i for i in range(n) if g[i, n] != 0]
    has_parent = [j for j in near if any(g[j, i] == 1 and g[i, j] == -1 for i in range(n))]
    return dict(answer="same" if not near else "relation" if has_parent else "values", columns="+".join(keep[j] for j in near))


def m_dci(q, t, ctx, setting):
    import others
    from dci_tests import answer, run_dci
    ug, sk = setting.split(":")
    a, b = others.usable(q, t)
    res, cols = answer(run_dci(a, b, alpha_ug=float(ug), alpha_skeleton=float(sk)), q, t)
    return dict(answer=res, columns=cols)


def m_c2st(q, t, ctx, setting):
    import others
    r = others.m_c2st(q, t, ctx)
    return dict(answer=r["answer"], columns="+".join(r["columns"]))


METHODS = dict(ours3=lambda q, t, c, s: m_ours(q, t, c, 3), ours4=lambda q, t, c, s: m_ours(q, t, c, 4),
               webb=m_webb, cdnod=m_cdnod, dci=m_dci, c2st=m_c2st)


def cases(data, sources=None):
    for d in sorted(p for p in Path(data).iterdir() if (p / "meta.json").exists()):
        meta = json.load(open(d / "meta.json"))
        if sources and meta["source"] not in sources:
            continue
        for name, truth in meta["candidates"].items():
            own = d / f"q_{name}.csv"
            yield d, meta, name, truth, own if own.exists() else d / "q.csv"


def run(data, method, out_csv, setting=None, sources=None):
    from generate import edges
    setting = setting or DEFAULTS.get(method, "")
    rows, cache = [], {}
    f = METHODS[method]
    for d, meta, name, truth, qpath in cases(data, sources):
        q, t = pd.read_csv(qpath), pd.read_csv(d / f"{name}.csv")
        if meta["source"] == "bnlearn":
            q, t = q.astype(str), t.astype(str)
        ctx = dict(rng=np.random.default_rng(meta["seed"]), y=meta["y"], q_edges=lambda z, k=str(qpath): cache.setdefault(k, edges(z)))
        t0 = time.time()
        try:
            res = f(q, t, ctx, setting)
        except Exception as e:
            res = dict(answer="error", columns=repr(e)[:150])
        rows.append(dict(method=method, setting=setting, source=meta["source"], case=d.name, base=meta["base"], seed=meta["seed"],
                         candidate=name, truth=truth, y=meta["y"], nodes="+".join(meta.get("nodes", [])), seconds=round(time.time() - t0, 2), **res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(method, setting, len(rows), flush=True)


def audit(data, out_csv):
    rows = []
    for method, settings in GRID.items():
        for setting in settings:
            tmp = Path(out_csv).with_suffix(f".{method}.{setting.replace(':', '_')}.csv")
            run(data, method, tmp, setting, ["dev"])
            rows.append(pd.read_csv(tmp))
    pd.concat(rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        export_tables(sys.argv[2])
        export_bnlearn(sys.argv[2])
        export_cadrift(sys.argv[2], sys.argv[3])
    elif cmd == "export_bn":
        export_bnlearn(sys.argv[2])
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None,
            sys.argv[6].split(",") if len(sys.argv) > 6 else None)
    elif cmd == "audit":
        audit(sys.argv[2], sys.argv[3])
