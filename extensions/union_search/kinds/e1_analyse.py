"""
E1 scores. Each method's own labels are mapped to our kinds (MAPPING, also written to label_mapping.csv), then scored on
three questions:
  detect      did it say something changed, when something did?  (false alarms: on candidates where nothing did)
  group       same, values or relations?  DCI cannot tell same from values (it compares covariances), so for DCI "no
              relation change" is right on either; its group score answers an easier question, and is marked.
  kind        the exact kind; only ours names all of them. "relation kind" = the right relation kind among candidates whose
              truth is a relation kind, which DCI also names.
Truths: our tables as built (unit changes left out); CaDrift none = same, virtual = values, real and severe = relations, the
two severe drifts with no effect left out; bnlearn as built.

Run with:  python e1_analyse.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).parent / "results"
E1 = RES / "e1"
INERT = {"cadrift_severe_13", "cadrift_severe_15"}

MAPPING = [  # method, its label, our group, our kind, what the label means in the method's own terms
    ("ours", "same", "same", "same", "no difference"),
    ("ours", "mix", "values", "mix", ""),
    ("ours", "region", "values", "region", ""),
    ("ours", "region_unverifiable", "values", "region_unverifiable", "not comparable"),
    ("ours", "variation", "relations", "variation", ""),
    ("ours", "relationship", "relations", "relationship", ""),
    ("ours", "none", "relations", "none", ""),
    ("webb", "same", "same", None, "no column or pair drifts beyond chance"),
    ("webb", "values", "values", None, "a column drifts, no pair drifts beyond its columns"),
    ("webb", "relation", "relations", None, "a pair drifts beyond its columns"),
    ("cdnod", "same", "same", None, "the source has no neighbour"),
    ("cdnod", "values", "values", None, "only nodes without parents change: exogenous drift"),
    ("cdnod", "relation", "relations", None, "a node with parents changes: endogenous drift"),
    ("dowhy", "same", "same", None, "no mechanism changed"),
    ("dowhy", "values", "values", None, "only root mechanisms changed: exogenous drift"),
    ("dowhy", "relation", "relations", None, "a non-root mechanism changed: endogenous drift"),
    ("dci", "no_relation_change", "same or values", None, "no edge weight differs"),
    ("dci", "variation", "relations", "variation", "an edge differs that holds in both"),
    ("dci", "relationship", "relations", "relationship", "an edge differs that holds only in T"),
    ("dci", "none", "relations", "none", "every differing edge holds only in Q"),
    ("c2st", "same", "same", None, "the classifier cannot tell the tables apart"),
    ("c2st", "differs", "differs", None, "it can"),
]
TRUTH_GROUP = dict(same="same", region="values", region_unverifiable="values", mix="values", variation="relations",
                   relationship="relations", none="relations", virtual="values", real="relations", severe="relations")
TRUTH_KIND = dict(virtual=None, real=None, severe=None)
NAMES = dict(ours3="Ours, v3", ours4="Ours, v4", webb="Rule on Webb's pair drift", cdnod="CD-NOD", dci="DCI",
             dowhy="DoWhy, learned graph", c2st="Classifier two-sample test")


def load():
    d = pd.concat([pd.read_csv(f) for f in sorted(E1.glob("run_*.csv"))], ignore_index=True)
    d = d[(d.truth != "unit") & ~d.case.isin(INERT)].copy()
    d.loc[(d.source == "cadrift") & (d.truth == "none"), "truth"] = "same"
    fam = d.method.str.replace(r"\d$", "", regex=True)
    m = pd.DataFrame(MAPPING, columns=["family", "answer", "group", "kind", "meaning"])
    d = d.assign(family=fam).merge(m[["family", "answer", "group", "kind"]], on=["family", "answer"], how="left")
    d["truth_group"] = d.truth.map(TRUTH_GROUP)
    d["truth_kind"] = d.truth.map(lambda t: TRUTH_KIND.get(t, t))
    return d


def same_kind(a, t):
    return a == t or {a, t} == {"region", "region_unverifiable"}


def score(g):
    ok = g[g.answer != "error"]
    fam = ok.family.iloc[0]
    row = dict(answered=len(ok), of=len(g))
    if fam != "dci":
        row["detect"] = ((ok.answer != "same") == (ok.truth_group != "same")).mean()
    same = ok[ok.truth_group == "same"]
    row["false_alarms"] = f"{int((same.group != 'same').sum()) if fam != 'dci' else int((same.group == 'relations').sum())} of {len(same)}"
    if fam not in ("c2st",):
        hit = np.where(ok.group == "same or values", ok.truth_group.isin(["same", "values"]), ok.group == ok.truth_group)
        row["group"] = hit.mean()
    rel = ok[(ok.truth_group == "relations") & ok.truth_kind.notna()]
    if fam in ("ours", "dci") and len(rel):
        row["relation_kind"] = np.mean([same_kind(a, t) for a, t in zip(rel.answer, rel.truth_kind)])
    known = ok[ok.truth_kind.notna()]
    if fam == "ours" and len(known):
        row["kind"] = np.mean([same_kind(a, t) for a, t in zip(known.answer, known.truth_kind)])
    row["median_s"] = ok.seconds.median()
    return row


def main():
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
    pd.DataFrame(MAPPING, columns=["method", "label", "our group", "our kind", "meaning"]).to_csv(E1 / "label_mapping.csv", index=False)
    d = load()
    out = pd.DataFrame([dict(source=k[0], method=k[1], **score(g)) for k, g in d.groupby(["source", "method"])])
    out["method"] = out.method.map(NAMES)
    out.to_csv(E1 / "summary.csv", index=False)
    for src in ("holdout", "cadrift", "bnlearn"):
        print(f"\n=== {src}\n", out[out.source == src].drop(columns="source").sort_values("group", ascending=False).round(2).to_string(index=False))
    print("\n=== ours v3 against v4, right kind per truth")
    o = d[d.family == "ours"].copy()
    o["right"] = [same_kind(a, t) if isinstance(t, str) else g == tg for a, t, g, tg in zip(o.answer, o.truth_kind, o.group, o.truth_group)]
    print(o.pivot_table(index=["source", "truth"], columns="method", values="right", aggfunc="mean").round(2).to_string())
    print("\n=== answers per truth, all methods")
    for src in ("holdout", "cadrift", "bnlearn"):
        x = d[d.source == src]
        print(f"\n{src}\n", x.pivot_table(index="truth", columns="method", values="group", aggfunc=lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().items())).to_string())


if __name__ == "__main__":
    main()
