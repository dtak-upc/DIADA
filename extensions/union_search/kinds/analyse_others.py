"""
All methods on the same candidates, scored on what each can actually answer.

Three questions, from easy to hard:
  detect     does T differ from Q at all?
  nature     is it the values (same, region, mix) or the relations (variation, relationship, none)?
  kind       which kind by name?
A method that cannot answer a question is left blank there, not marked wrong. Per candidate kind:
  yes     the right kind by name
  partly  true but coarser (differs; values for a region or mix; relation for a variation, relationship or none)
  no      a wrong conclusion

DISDE gives numbers; its threshold is the one with the best nature score on the tuning tables, applied to the others.
U_unit is outside the kinds and reported apart.

Run with:  python extensions/union_search/kinds/analyse_others.py
Writes extensions/union_search/kinds/results/{others_summary.csv, others_grid.csv, others_columns.csv, others_runtime.csv}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).parent / "results"
HOLDOUT = ["drive_diagnosis", "jannis", "mice_protein", "miniboone", "students"]
GROUP = {"same": "same", "region": "values", "region_unverifiable": "values", "mix": "values",
         "variation": "relation", "relationship": "relation", "none": "relation"}
READ_NATURE = {"same": "values", "values": "values", "region": "values", "mix": "values", "region_or_mix": "values",
               "region_unverifiable": "values", "no_relation_change": "values", "relation": "relation", "variation": "relation",
               "relationship": "relation", "none": "relation"}
CAN_DETECT = {"ours", "ks", "mmd", "c2st", "fsd", "cdnod", "corr", "disde", "datadiff", "contrast"}
CAN_NATURE = {"ours", "cdnod", "dci", "corr", "icp", "disde", "contrast", "proxy"}
NAMES_KINDS = {"ours", "dci", "corr", "datadiff"}
LABELS = dict(ours="Ours", ks="KS per column", mmd="Joint MMD", c2st="Classifier two-sample", fsd="Feature shift detection",
              cdnod="CD-NOD", dci="DCI", corr="Correlation per pair (EMM stand-in)", icp="ICP (y given)", disde="DISDE (y given)",
              datadiff="Data Diff (simple)", contrast="Contrast sets", proxy="Kitana-style proxy (y given)")


def load():
    d = pd.concat([pd.read_csv(f) for f in RES.glob("others/*.csv")], ignore_index=True)
    d["split"] = np.where(d.base.isin(HOLDOUT), "holdout", "seen")
    return d


def disde_threshold(d):
    seen = d[(d.method == "disde") & (d.split == "seen") & (d.truth != "unit")]
    best, best_score = 0.25, -1
    for th in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
        answers = seen.apply(lambda r: disde_answer(r, th), axis=1).map(lambda a: READ_NATURE[a])
        score = (answers == seen.truth.map(GROUP).replace("same", "values")).mean()
        if score > best_score:
            best, best_score = th, score
    return best


def disde_answer(r, th):
    return "relation" if r.yx > th else "values" if r.xterm > th else "same"


def grade(answer, truth):
    if answer in ("error", "score") or pd.isna(answer):
        return None
    if answer == truth or (truth == "region_unverifiable" and answer == "region") or (truth == "region" and answer == "region_unverifiable"):
        return "yes"
    if truth == "same":
        return "yes" if answer in ("no_relation_change",) else "no"
    if answer == "differs":
        return "partly"
    group = GROUP[truth]
    if group == "values" and answer in ("values", "region_or_mix", "no_relation_change", "region", "mix", "region_unverifiable"):
        return "partly"
    if group == "relation" and answer in ("relation", "variation", "relationship", "none"):
        return "partly"
    return "no"


def summarise(d):
    rows = []
    for (split, m), g in d.groupby(["split", "method"]):
        g = g[g.truth != "unit"]
        ok = g[~g.answer.isin(["error", "score"])]
        row = dict(split=split, method=LABELS.get(m, m), candidates=len(g), errors=int((g.answer == "error").sum()), tables=g.base.nunique())
        if m in CAN_DETECT:
            row["detect"] = ((ok.answer != "same") == (ok.truth != "same")).mean()
        if m in CAN_NATURE:
            x = ok[ok.truth != "same"] if m in ("dci", "icp", "proxy") else ok
            row["nature"] = (x.answer.map(READ_NATURE) == x.truth.map(GROUP).replace("same", "values")).mean()
        grades = ok.apply(lambda r: grade(r.answer, r.truth), axis=1)
        row["kind_yes"], row["kind_partly"], row["kind_no"] = (grades == "yes").mean(), (grades == "partly").mean(), (grades == "no").mean()
        rows.append(row)
    return pd.DataFrame(rows)


def grid(d):
    out = d[(d.truth != "unit") & ~d.answer.isin(["error", "score"])].copy()
    out["kind"] = out.truth.replace({"region_unverifiable": "region"})
    out["grade"] = out.apply(lambda r: grade(r.answer, r.truth), axis=1)
    return out.groupby(["split", "method", "candidate", "truth"]).grade.agg(
        yes=lambda s: (s == "yes").mean(), partly=lambda s: (s == "partly").mean(), no=lambda s: (s == "no").mean()).reset_index()


def column_scores(d):
    """Which columns does T change? Known by construction for the candidates that touch only y."""
    only_y = {"T3_level", "T3_slope", "T3_flip", "T3_weak", "T4_blend", "T4_add", "T4_swap", "T_form", "U_unit"}
    rows = []
    for (split, m), g in d[d.candidate.isin(only_y)].groupby(["split", "method"]):
        if m in ("nts", "disde", "proxy"):
            continue
        g = g[g.answer != "error"]
        names = g.apply(lambda r: set(str(r["columns"]).split("+")) if isinstance(r["columns"], str) else set(), axis=1)
        hit = np.array([r.y in n for r, n in zip(g.itertuples(), names)])
        size = np.array([len(n) for n in names])
        rows.append(dict(split=split, method=LABELS.get(m, m), y_named=hit.mean(), columns_named=size.mean()))
    return pd.DataFrame(rows)


def main():
    d = load()
    th = disde_threshold(d) if (d.method == "disde").any() else 0.25
    mask = d.method == "disde"
    d.loc[mask, "answer"] = d[mask].apply(lambda r: "error" if pd.isna(r.yx) else disde_answer(r, th), axis=1)
    print("DISDE threshold from the tuning tables:", th)
    s = summarise(d)
    s.to_csv(RES / "others_summary.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 300, "display.max_colwidth", 42)
    for split in ("holdout", "seen"):
        print(f"\n=== {split}")
        print(s[s.split == split].drop(columns="split").sort_values("kind_yes", ascending=False).round(2).to_string(index=False))
    g = grid(d)
    g.to_csv(RES / "others_grid.csv", index=False)
    h = g[g.split == "holdout"]
    print("\nshare of hold-out runs with the right kind by name:")
    print(h.pivot_table(index=["truth", "candidate"], columns="method", values="yes").round(2).to_string())
    print("\nshare of hold-out runs with a wrong conclusion:")
    print(h.pivot_table(index=["truth", "candidate"], columns="method", values="no").round(2).to_string())
    c = column_scores(d)
    c.to_csv(RES / "others_columns.csv", index=False)
    print("\nthe column that changed (y) is named; how many columns are named:")
    print(c[c.split == "holdout"].drop(columns="split").round(2).to_string(index=False))
    u = d[d.candidate == "U_unit"]
    print("\nunit change:")
    print(u.pivot_table(index="method", columns="answer", values="seed", aggfunc="count").fillna(0).astype(int).to_string())
    t = d.groupby("method").seconds.agg(["median", "max"]).round(2)
    t["runs_to_cover_all_targets"] = ["columns" if m in ("icp", "disde", "proxy") else "1" for m in t.index]
    t.to_csv(RES / "others_runtime.csv")
    print("\nseconds per candidate:")
    print(t.to_string())
    nts = d[d.method == "nts"].pivot_table(index=["base", "seed"], columns="candidate", values="score")
    if len(nts):
        print("\nNTS: AUC of the score for each kind against a fresh sample (0.5 = no separation):")
        print({c: round(float(((nts[c] > nts["T1"]) + 0.5 * (nts[c] == nts["T1"])).mean()), 2) for c in nts.columns})


if __name__ == "__main__":
    main()
