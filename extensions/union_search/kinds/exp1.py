"""
Experiment 1: is every link labelled correctly? (../SCOPE.md, "Evidence" and item 15)

Sources, each with the true label of the links next to the column that changed:
  synthetic  a numeric generator made for this: random DAGs of 7 columns, roots uniform on 0-10, every other column a
             weighted sum of its parents plus noise. One change per case (kinds below), 6 cases per kind.
  bnlearn    the E1 cases (asia, sachs, child, insurance, alarm; same, mix, region, variation, relationship, none),
             plus every relationship case with Q and T swapped (lost relationship) and T = Q with its rows shuffled
             (same dataset).
  cadrift    the E1 CaDrift streams (none, virtual, real, severe; the two severe streams whose drift had no effect
             are left out, as in E1).

True labels, for a change of column v (the rest of the DAG unchanged):
  - links between two columns that do not descend from v: same information (their joint distribution is unchanged);
  - links of v with its parents or children, by kind (truth_for);
  - any other link (between descendants of v, or of v with a non-adjacent column) is not scored: its label depends
    on how the change travels through the graph.

Methods, on the links DIADA finds above 4 in Q or T:
  ours         union_kinds.characterise (FLOOR = "diada", and "share" for the floor comparison)
  graphs only  compare the two DIADA graphs and nothing else: new / lost relationship, otherwise same information
  DCI          numeric sources only: a link DCI reports as changed = its rule changed (alpha_ug = alpha_skeleton = 0.1,
               the setting E1's audit chose)

Run with:  python exp1.py run <out_csv>      then      python exp1.py analyse <out_csv>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import union_kinds as U

HERE = Path(__file__).parent
CASES = HERE.parent / "bench" / "e1_cases"
INERT = {"cadrift_severe_13", "cadrift_severe_15"}
VALUES = {"new distribution", "new region"}
RULE = {"new variation", "new relationship", "lost relationship"}


# ---------------------------------------------------------------- the numeric generator

SYN_KINDS = ["same", "mix", "region", "apart", "apart variation", "apart reversed", "variation", "relationship", "lost",
             "none", "same dataset"]


def syn_case(kind, rep, n=2000):
    rng = np.random.default_rng(100 * SYN_KINDS.index(kind) + rep)
    k = 7
    while True:
        dag = [(i, j) for i in range(k) for j in range(i + 1, k) if rng.random() < 0.35]
        g = nx.DiGraph(dag); g.add_nodes_from(range(k))
        roots = [v for v in g if g.in_degree(v) == 0]
        kids = {v: list(g.successors(v)) for v in g}
        inner = [v for v in g if g.in_degree(v) > 0]
        if inner and any(kids[r] for r in roots):
            break
    w = {e: rng.choice([-1, 1]) * rng.uniform(0.5, 1.5) for e in dag}
    root_with_kids = [r for r in roots if kids[r]]
    v, par, extra = None, None, {}
    if kind in ("mix", "region", "apart", "apart variation", "apart reversed"):
        v = root_with_kids[rep % len(root_with_kids)]
    elif kind == "variation":
        v = inner[rep % len(inner)]
        par = list(g.predecessors(v))[0]
    elif kind in ("relationship", "lost"):
        cands = [(a, b) for b in inner for a in roots if a not in nx.ancestors(g, b) and a != b]
        if not cands:
            return syn_case(kind, rep + 1000, n)
        par, v = cands[rep % len(cands)]
    else:
        v = sorted(g, key=lambda z: -g.degree(z))[0]

    def sample(root_law=None, weights=None, nrows=n):
        x = np.zeros((nrows, k))
        for j in nx.topological_sort(g):
            if g.in_degree(j) == 0 and not (weights and any(e[1] == j for e in weights)):
                x[:, j] = root_law(nrows) if (root_law and j == v) else rng.uniform(0, 10, nrows)
            else:
                ws = dict(w); ws.update(weights or {})
                x[:, j] = sum(ws[(p, j)] * x[:, p] for p, c in ws if c == j) + rng.normal(0, 1, nrows)
                if g.in_degree(j) == 0:  # a root that receives a new parent
                    x[:, j] += rng.uniform(0, 10, nrows)
        return pd.DataFrame(x + 100, columns=[f"c{i}" for i in range(k)])

    child = kids[v][0] if v in kids and kids[v] else None
    q = sample()
    t_weights, law = None, None
    if kind == "mix":
        law = lambda m: 10 * rng.beta(3, 1, m)
    elif kind == "region":
        law = lambda m: rng.uniform(5, 15, m)
    elif kind.startswith("apart"):
        law = lambda m: rng.uniform(20, 30, m)
        if kind == "apart variation":
            t_weights = {(v, child): 1.6 * w[(v, child)]}
        if kind == "apart reversed":
            t_weights = {(v, child): -w[(v, child)]}
    elif kind == "variation":
        t_weights = {(par, v): 1.6 * w[(par, v)]}
    elif kind in ("relationship", "lost"):
        t_weights = {(par, v): rng.choice([-1, 1]) * rng.uniform(0.8, 1.5)}
    t = sample(law, t_weights)
    if kind == "lost":
        q, t = t, q
    if kind == "none":
        t = t.apply(lambda c: c.sample(frac=1, random_state=int(rng.integers(1e6))).values)
    if kind == "same dataset":
        t = q.sample(frac=1, random_state=rep).reset_index(drop=True)
    edges_ = list(dag) + ([(par, v)] if kind in ("relationship", "lost") else [])
    name = lambda i: f"c{i}"
    return q, t, dict(source="synthetic", kind=kind, v=name(v), par=name(par) if par is not None else None,
                      child=name(child) if child is not None else None,
                      dag=[[name(a), name(b)] for a, b in edges_])


# ---------------------------------------------------------------- truths

def truth_for(kind, a, b, v, par, child, g, const_q=()):
    """The true label of link a-b, or None if not scored. g: the DAG (including a relationship's new edge)."""
    if kind in ("same", "same dataset", "cadrift none"):
        return "same information"
    if kind in ("none",):
        return None
    if v is None:
        return None
    desc = nx.descendants(g, v) | {v} if v in g else {v}
    if a not in desc and b not in desc:
        return "same information"
    if v not in (a, b):
        return None
    o = b if a == v else a
    parent, kid = g.has_edge(o, v), g.has_edge(v, o)
    if kind == "mix" or kind == "bn mix":
        return "new distribution" if kid else None
    if kind in ("region", "bn region"):
        if not kid:
            return None
        return "new relationship" if v in const_q else "new region"  # v has one value in Q: no link is possible there
    if kind in ("virtual",):
        return "values" if kid else None
    if kind in ("apart", "apart variation", "apart reversed"):
        if o != child:
            return None
        return {"apart": "rule not checked: consistent", "apart variation": "rule not checked: no shape",
                "apart reversed": "new variation"}[kind]
    if kind in ("variation", "bn variation", "real", "severe"):
        if parent:  # bnlearn and CaDrift draw a new rule: the link may vary, vanish or appear -> any change of rule
            return "new variation" if kind == "variation" else "rule changed (severe)" if kind == "severe" else "rule changed"
        return "values" if kid else None
    if kind in ("relationship", "bn relationship"):
        return "new relationship" if o == par else None
    if kind in ("lost", "bn lost"):
        return "lost relationship" if o == par else None
    return None


def correct(truth, label, step4):
    if truth.startswith("rule changed"):
        return rule_changed_ours(label, step4)
    if truth == "values":
        return label in VALUES
    if truth.startswith("rule not checked"):
        want = truth.split(": ")[1]
        return label == "new region, rule not checked" and (step4.startswith("consistent:") if want == "consistent" else step4 == "consistent with no shape")
    return label == truth


def rule_changed_truth(truth):
    return truth in RULE or truth == "rule not checked: no shape" or truth.startswith("rule changed")


def rule_changed_ours(label, step4):
    return label in RULE or (label == "new region, rule not checked" and step4 == "consistent with no shape")


# ---------------------------------------------------------------- the cases

def bn_dag(name):
    sys.path.insert(0, str(HERE))
    import e1
    return [[a, b] for a, b in e1.bn_load(name).edges()]


def cases():
    for kind in SYN_KINDS:
        for rep in range(6):
            q, t, meta = syn_case(kind, rep)
            yield f"syn_{kind.replace(' ', '_')}_{rep}", q, t, meta
    dags = {}
    for d in sorted(CASES.glob("bn_*")):
        meta = json.load(open(d / "meta.json"))
        net = meta["base"][3:]
        dags.setdefault(net, bn_dag(net))
        kind = meta["candidates"]["t"]
        q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / "t.csv")
        nodes = meta["nodes"]
        v, par = (nodes[0], nodes[1]) if kind == "relationship" else (nodes[0], None)
        base = dict(source="bnlearn", v=v, par=par, child=None, dag=dags[net])
        yield d.name, q, t, {**base, "kind": "none" if kind == "none" else "same" if kind == "same" else f"bn {kind}"}
        if kind == "relationship":
            yield d.name + "_lost", t, q, {**base, "kind": "bn lost"}
        if kind == "same" and meta["seed"] == 0:
            yield d.name + "_copy", q, q.sample(frac=1, random_state=0).reset_index(drop=True), {**base, "kind": "same dataset"}
    for d in sorted(CASES.glob("cadrift_*")):
        if d.name in INERT:
            continue
        meta = json.load(open(d / "meta.json"))
        q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / "t.csv")
        kind = {"none": "cadrift none"}.get(meta["drift"], meta["drift"])
        v = meta["nodes"][0] if meta["nodes"] else None
        yield d.name, q, t, dict(source="cadrift", kind=kind, v=v, par=None, child=None, dag=meta["dag"])


def dci_changed(q, t):
    import dci_tests
    cols = [c for c in q.columns if pd.concat([q[c], t[c]]).std() > 0]
    adj = dci_tests.run_dci(q[cols].astype(float), t[cols].astype(float), alpha_ug=0.1, alpha_skeleton=0.1)
    return {tuple(sorted((cols[i], cols[j]))) for i in range(len(cols)) for j in range(len(cols)) if adj[i, j] != 0}


def run(out_csv):
    rows, tables = [], []
    for name, q, t, meta in cases():
        g = nx.DiGraph([tuple(e) for e in meta["dag"]]); g.add_nodes_from(q.columns)
        const_q = {c for c in q.columns if q[c].nunique() == 1}
        t0 = time.time()
        res = {fl: U.characterise(q, t, floor=fl) for fl in ("diada", "share")}
        secs = time.time() - t0
        dci, dci_s = None, None
        if meta["source"] != "bnlearn" and res["diada"]["links"]:
            t1 = time.time()
            try:
                dci = dci_changed(q, t)
            except Exception as e:
                print(name, "DCI failed", repr(e)[:100])
            dci_s = time.time() - t1
        table_truth = {"none": "no information", "same dataset": "same dataset"}.get(meta["kind"],
                                                                                 "same information" if meta["kind"] in ("same", "cadrift none") else "-")
        tables.append(dict(case=name, source=meta["source"], kind=meta["kind"], truth=table_truth, ours=res["diada"]["table"],
                           graphs_only="no information" if res["diada"]["t_links"] == 0 else "-", seconds=round(secs / 2, 2),
                           dci_seconds=None if dci_s is None else round(dci_s, 2)))
        share_by_link = {(l["a"], l["b"]): l["label"] for l in res["share"]["links"]}
        for l in res["diada"]["links"]:
            truth = truth_for(meta["kind"], l["a"], l["b"], meta["v"], meta["par"], meta["child"], g, const_q)
            go = ("new relationship" if l["score_t"] > U.HIGH and l["score_q"] < U.LOW else
                  "lost relationship" if l["score_q"] > U.HIGH and l["score_t"] < U.LOW else "same information")
            rows.append(dict(case=name, source=meta["source"], kind=meta["kind"], a=l["a"], b=l["b"], truth=truth,
                             ours=l["label"], step4=l.get("step4", ""), ours_share=share_by_link.get((l["a"], l["b"])),
                             graphs_only=go, dci=None if dci is None else ((l["a"], l["b"]) in dci),
                             designed=meta["v"] in (l["a"], l["b"]) and (g.has_edge(l["a"], l["b"]) or g.has_edge(l["b"], l["a"]))))
        print(name, len(res["diada"]["links"]), "links", round(secs, 1), "s", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        pd.DataFrame(tables).to_csv(str(out_csv).replace(".csv", "_tables.csv"), index=False)


# ---------------------------------------------------------------- scores

def analyse(out_csv):
    pd.set_option("display.width", 220, "display.max_rows", 200)
    d = pd.read_csv(out_csv)
    d["step4"] = d.step4.fillna("")
    s = d[d.truth.notna()].copy()
    s["ours_ok"] = [correct(t, l, st) for t, l, st in zip(s.truth, s.ours, s.step4)]
    s["share_ok"] = [correct(t, l, "") if not t.startswith("rule") else ok for t, l, ok in zip(s.truth, s.ours_share, s.ours_ok)]
    s["graphs_ok"] = [correct(t, l, "") for t, l in zip(s.truth, s.graphs_only)]
    print("\n=== right label, per true label (links scored):\n")
    print(s.groupby(["truth"]).agg(links=("ours_ok", "size"), ours=("ours_ok", "mean"), ours_share_floor=("share_ok", "mean"),
                                   graphs_only=("graphs_ok", "mean")).round(2).to_string())
    print("\n=== per source:\n")
    print(s.groupby(["source"]).agg(links=("ours_ok", "size"), ours=("ours_ok", "mean"), graphs_only=("graphs_ok", "mean")).round(2).to_string())
    print("\n=== what ours says, per true label:\n")
    lab = np.where(s.ours == "new region, rule not checked", "rule not checked: " + s.step4.str.replace(":.*", "", regex=True), s.ours)
    print(pd.crosstab(s.truth, lab).to_string())
    print("\n=== did the rule change? (links scored; numeric sources for DCI)\n")
    s["t_rule"] = s.truth.map(rule_changed_truth)
    s["o_rule"] = [rule_changed_ours(l, st) for l, st in zip(s.ours, s.step4)]
    s["g_rule"] = s.graphs_only.isin(RULE)
    out = []
    for src, x in [("all", s), ("numeric (synthetic + cadrift)", s[s.source != "bnlearn"])]:
        for m, col in (("ours", "o_rule"), ("graphs only", "g_rule"), ("DCI", "dci")):
            if m == "DCI":
                x = x[x.dci.notna()]
                if src == "all":
                    continue
            p = x[col].astype(bool)
            tp, fp, fn = int((p & x.t_rule).sum()), int((p & ~x.t_rule).sum()), int((~p & x.t_rule).sum())
            out.append(dict(links=src, method=m, n=len(x), changed=int(x.t_rule.sum()), precision=round(tp / max(tp + fp, 1), 2),
                            recall=round(tp / max(tp + fn, 1), 2), false_alarms=f"{fp} of {int((~x.t_rule).sum())}"))
    print(pd.DataFrame(out).to_string(index=False))
    tb = pd.read_csv(str(out_csv).replace(".csv", "_tables.csv"))
    print("\n=== table labels:\n")
    tt = tb[tb.truth != "-"]
    print(pd.crosstab(tt.truth, tt.ours).to_string())
    print("\nseconds per candidate (ours): median", tb.seconds.median(), " max", tb.seconds.max(),
          "| DCI median", tb.dci_seconds.median())
    print("unscored links (ambiguous by construction):", int(d.truth.isna().sum()), "of", len(d))


if __name__ == "__main__":
    {"run": run, "analyse": analyse}[sys.argv[1]](sys.argv[2])
