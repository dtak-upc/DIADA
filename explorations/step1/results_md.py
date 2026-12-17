"""Writes explorations/step1/RESULTS.md: every step 1-3 result on the Kitana lake so far, from the result files."""
import json, sys, pathlib
import pandas as pd
D = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(__file__).parent / "RESULTS.md"
V = ["containment_key", "freyja_key", "warpgate_key", "freyja_all", "containment_all"]; B = [v + "_base" for v in V[:3]]
name = {"containment_key": "Containment, key columns", "freyja_key": "FREYJA, key columns", "warpgate_key": "WarpGate, key columns",
        "freyja_all": "FREYJA, all pairs", "containment_all": "Containment, all pairs", "none": "Query table only"}
def nm(v): return name.get(v, name.get(v.removesuffix("_base"), v) + (", base-table pairs" if v.endswith("_base") else ""))
def table(df): return df.to_markdown(index=False, floatfmt=",.1f")
L = ["# Step 1-3 results on the Kitana lake", "", "309 tables, 8,175 columns; 10 targets (test_targets in serve.py). Accuracy: error reduction over the query table alone",
     "(1 - RMSE / RMSE of the query table), 5-fold, averaged over targets. Leak-free protocol (serve_clean, runs_clean.csv).", ""]
# discovery
ref = pd.read_csv(D / "joins_dbn.csv") if (D / "joins_dbn.csv").exists() else None
rows = []
for v in V:
    sc, tr = v.split("_"); t = json.load(open(D / f"times_discovery_{sc}.json")); j = pd.read_csv(D / f"joins_{v}.csv"); c = j[j.chosen]
    rows.append({"Variant": nm(v), "Prepare s": t.get("prepare_s", 0) + (t.get("filter_s", 0) if tr == "key" else 0), "Search s": t[tr]["search_s"], "Comparisons (M)": t[tr]["comparisons"] / 1e6,
                 "Joins chosen": len(c), "Tables per base (median)": c.groupby("base").size().median()})
L += ["## Step 1: discovery", "", table(pd.DataFrame(rows)), ""]
# step 2
rows = []
for v in V + B:
    w = pd.read_csv(D / f"wide_{v}.csv"); s = w[["join_s", "code_s", "critical_s", "test_s", "merge_s"]].sum()
    rows.append({"Variant": nm(v), "Pairs tested (M)": w.pairs.sum() / 1e6, "Links (M)": w.links.sum() / 1e6, "Test s": s.test_s, "Join + code + critical + merge s": s.sum() - s.test_s, "Total min": s.sum() / 60})
L += ["## Step 2: G-test", "", table(pd.DataFrame(rows)), ""]
# accuracy
r = pd.read_csv(D / "runs_clean.csv"); k = pd.read_csv(D.parent / "results" / "mk_runs.csv").set_index("query"); T7 = [t for t in k.index if t in set(r.table) and t != "t105"]
rows = []
for v in ["none"] + V + B:
    s = r[r.variant == v]
    if s.empty: continue
    f = lambda m: s[s.model == m].set_index("table").improvement
    rows.append({"Variant": nm(v), "Columns sent": s[s.model == "rf"].served.mean(), "Random forest %": f("rf").mean(), "Gradient boosting %": f("gbm").mean(),
                 "RF, 7 targets shared with Matryoshka %": f("rf").loc[T7].mean(), "Boosting train s": s[s.model == "gbm"].model_s.mean()})
rows.append({"Variant": "Matryoshka (earlier run, random forest only)", "Columns sent": k.loc[T7].added.mean(), "RF, 7 targets shared with Matryoshka %": k.loc[T7].improvement.mean()})
L += ["## Step 3: accuracy (every direct link served)", "", table(pd.DataFrame(rows)), "", "Per target, error reduction %:", ""]
for m, t in (("rf", "Random forest"), ("gbm", "Gradient boosting")):
    p = r[(r.model == m) & r.variant.isin(V + B)].pivot(index="table", columns="variant", values="improvement")[V + B].rename(columns=nm).reset_index()
    L += [f"**{t}**", "", table(p), ""]
# selection options
P = "containment_key_base"; MODES = {"top20": "Top 20", "top50": "Top 50", "elbow": "Elbow", "cov50": "Coverage >= 50%", "keylevel": "Re-test on one row per key",
        "nonred": "Non-redundant (triples)", "combo": "Coverage + non-redundant + elbow", "combo_key": "Coverage + one row per key + non-redundant + elbow"}
R3 = ["t154", "t089", "t225"]; rows = []
for m in [None] + list(MODES):
    v = P if m is None else f"{P}+{m}"; s = r[r.variant == v]
    if s.empty: continue
    f = lambda mo: s[s.model == mo].set_index("table").improvement
    sel = pd.read_csv(D / "serve_clean" / f"{v}.csv").seconds.mean() if m else 0.0
    rows.append({"Option": "Everything" if m is None else MODES[m], "Columns sent": s[s.model == "rf"].served.mean(), "Random forest %": f("rf").mean(), "Gradient boosting %": f("gbm").mean(),
                 "RF, 7 targets shared with Matryoshka %": f("rf").loc[T7].mean(), "RF, 3 targets with repeated keys %": f("rf").loc[R3].mean(),
                 "Boosting, 3 targets with repeated keys %": f("gbm").loc[R3].mean(), "Selection s per target": sel})
L += ["## Step 3: selection options (containment, key columns, base-table pairs)", "", "select_features.py; copies of the target (|correlation| > 0.99) removed before every option.", "", table(pd.DataFrame(rows)), ""]
for m, t in (("rf", "Random forest"), ("gbm", "Gradient boosting")):
    vs = [P] + [f"{P}+{x}" for x in MODES]; p = r[(r.model == m) & r.variant.isin(vs)].pivot(index="table", columns="variant", values="improvement")
    p = p[[v for v in vs if v in p]].rename(columns=lambda v: "Everything" if v == P else MODES[v.split("+")[1]]).reset_index(); L += [f"**{t}**", "", table(p), ""]
L += ["## Notes", "", "- First run (serve/, runs.csv) leaked the target through joins on hidden numeric columns or on a copy of the target table (t190 = t143); serve.py now excludes those joins.",
      "- t105: its CITYWIDE total row (99.8% of the target's variance) is dropped in models.py.",
      "- Matryoshka's runs used the same query tables and random forest, earlier (results/mk_runs.csv); its baseline RMSE differs slightly."]
OUT.write_text("\n".join(L), encoding="utf-8"); print(OUT)
