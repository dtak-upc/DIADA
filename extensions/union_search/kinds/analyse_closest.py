"""
The closest systems from the drift literature, on two kinds of data.

  Hold-out tables   our own benchmark, seed 0, scored as in analyse_others.py.
  CaDrift streams   a generator we did not write, with the drifted column known. Q is before an abrupt drift, T after.
                    clean: rows independent. original: each column remembers earlier rows, so windows differ with no drift.
                    Truth: none = same, virtual (a root column) = values, real (a non-root column) and severe (the label) = relation.
                    A severe drift whose label is predicted as well after it as before had no effect, and is left out.

Run with:  python extensions/union_search/kinds/analyse_closest.py
Writes extensions/union_search/kinds/results/closest/{summary_holdout.csv, summary_cadrift.csv}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analyse_others import CAN_DETECT, GROUP, HOLDOUT, READ_NATURE, grade

RES = Path(__file__).parent / "results"
CL = RES / "closest"
OLD = ["ours", "corr", "cdnod", "c2st", "ks", "dci"]
DETECT = CAN_DETECT | {"cdm", "salesforce", "stablerca", "dowhy", "transport"}
NATURE = {"ours", "cdm", "salesforce", "dowhy", "corr", "cdnod", "dci", "contrast"}
ONLY_Y = {"T3_level", "T3_slope", "T3_flip", "T3_weak", "T4_blend", "T4_add", "T4_swap", "T_form"}
TRUTH = dict(none="same", virtual="values", real="relation", severe="relation")
READ = {**READ_NATURE, "same": "same", "no_relation_change": "values"}


def names(v):
    return set(v.split("+")) if isinstance(v, str) and v else set()


def holdout():
    a = pd.concat([pd.read_csv(CL / f) for f in ("closest_holdout.csv", "closest_rest.csv")], ignore_index=True)
    e = pd.read_csv(CL / "ext_holdout.csv")
    o = pd.concat([pd.read_csv(f) for m in OLD for b in HOLDOUT for f in RES.glob(f"others/{m}_{b}_0.csv")], ignore_index=True)
    d = pd.concat([a, e[~e.base.str.startswith("cadrift")], o], ignore_index=True)
    d = d[d.base.isin(HOLDOUT) & (d.truth != "unit")]
    rows = []
    for m, g in d.groupby("method"):
        ok = g[~g.answer.isin(["error", "timeout", "score"])]
        grades = ok.apply(lambda r: grade(r.answer, r.truth), axis=1)
        y = ok[ok.candidate.isin(ONLY_Y)]
        rows.append(dict(method=m, answered=len(ok), of=len(g),
                         detect=((ok.answer != "same") == (ok.truth != "same")).mean() if m in DETECT else np.nan,
                         nature=(ok.answer.map(READ_NATURE) == ok.truth.map(GROUP).replace("same", "values")).mean() if m in NATURE else np.nan,
                         kind=(grades == "yes").mean(), wrong=(grades == "no").mean(),
                         y_named=np.mean([r.y in names(r.columns) for r in y.itertuples()]) if len(y) else np.nan,
                         columns_named=np.mean([len(names(v)) for v in y["columns"]]) if len(y) else np.nan,
                         seconds=g.seconds.median()))
    return pd.DataFrame(rows).sort_values("kind", ascending=False), d


def streams(*files):
    """Rows of the CaDrift runs with the same stream name, whichever script wrote them."""
    out = []
    for f in files:
        d = pd.read_csv(CL / f)
        if "stream" not in d:
            d = d[d.base.str.startswith("cadrift")]
            d = d.assign(stream=d.base + "_" + d.seed.astype(str), drift=d.truth)
        out.append(d.assign(stream=d.stream.str.replace("cadrift_", "")))
    return pd.concat(out, ignore_index=True)


def score(d, nodes):
    rows = []
    for m, g in d.groupby("method"):
        ok = g[~g.answer.isin(["error", "timeout"])]
        none, drifted = ok[ok.drift == "none"], ok[ok.drift != "none"]
        row = dict(method=m, answered=len(ok), of=len(g))
        if m in DETECT:
            row["false_alarm"] = (none.answer != "same").mean()
            row["detected"] = (drifted.answer != "same").mean()
        if m in NATURE:
            for k in ("virtual", "real", "severe"):
                x = drifted[drifted.drift == k]
                row[k] = (x.answer.map(READ) == TRUTH[k]).mean()
            row["nature"] = (drifted.answer.map(READ) == drifted.drift.map(TRUTH)).mean()
        row["node_named"] = np.mean([nodes.get(r.stream) in names(r.columns) for r in drifted.itertuples()]) if nodes else np.nan
        row["columns_named"] = np.mean([len(names(v)) for v in drifted["columns"]])
        row["seconds"] = g.seconds.median()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["nature", "detected"], ascending=False)


def main():
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 300)
    h, d = holdout()
    h.to_csv(CL / "summary_holdout.csv", index=False)
    print("=== hold-out tables, seed 0\n", h.round(2).to_string(index=False))
    ok = d[~d.answer.isin(["error", "timeout"]) & d.method.isin(["ours", "cdm", "salesforce", "stablerca", "dowhy", "transport"])].copy()
    ok["grade"] = ok.apply(lambda r: grade(r.answer, r.truth), axis=1)
    print("\nwrong conclusions per candidate, hold-out:\n", ok.pivot_table(index=["truth", "candidate"], columns="method", values="grade", aggfunc=lambda s: (s == "no").mean()).round(2).to_string())
    print("\ntimeouts and errors:", d[d.answer.isin(["timeout", "error"])].groupby(["method", "base", "answer"]).size().to_dict())
    answered = d[(d.method == "salesforce") & (d.answer != "timeout")][["base", "candidate"]]
    o = d[d.method == "ours"].merge(answered, on=["base", "candidate"])
    print("ours on what Salesforce answered: nature", round((o.answer.map(READ_NATURE) == o.truth.map(GROUP).replace("same", "values")).mean(), 2),
          "kind", round(np.mean([grade(a, t) == "yes" for a, t in zip(o.answer, o.truth)]), 2), "wrong", round(np.mean([grade(a, t) == "no" for a, t in zip(o.answer, o.truth)]), 2))

    c = pd.read_csv(CL / "iid_drift_check.csv")
    c["stream"] = c.stream.str.replace("cadrift_", "")
    nodes = dict(zip(c.stream, c.node))
    inert = set(c[(c.drift == "severe") & (c.err_ratio < 1.2)].stream)
    print("\nsevere drifts with no effect, left out:", sorted(inert))
    clean = streams("cadrift_iid_all.csv", "ext_iid.csv")
    if (CL / "salesforce_iid.csv").exists():
        clean = pd.concat([clean[clean.method != "salesforce"], streams("salesforce_iid.csv")], ignore_index=True)
    clean = clean[~clean.stream.isin(inert)]
    s = score(clean, nodes)
    s.to_csv(CL / "summary_cadrift.csv", index=False)
    print("\n=== CaDrift clean\n", s.round(2).to_string(index=False))
    print("\n=== CaDrift original, rows remember earlier rows\n", score(streams("cadrift_all.csv", "ext_holdout.csv"), {}).drop(columns=["node_named", "columns_named"]).round(2).to_string(index=False))
    for m in ("ours", "cdm", "salesforce", "dowhy"):
        print(f"\nanswers of {m}, clean:\n", clean[clean.method == m].groupby(["drift", "answer"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
