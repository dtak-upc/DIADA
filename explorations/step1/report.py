"""Step 1 ablation: accuracy of each discovery variant from step1/runs_clean.csv, next to Matryoshka's earlier runs."""
import pandas as pd, sys
R = sys.argv[1]; pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
r = pd.read_csv(f"{R}/step1/runs_clean.csv"); o = ["none", "freyja_key", "freyja_all", "containment_key", "containment_all", "warpgate_key"]; o += [v for v in r.variant.unique() if v not in o]
for m in ("rf", "gbm"):
    s = r[r.model == m]; p = lambda c: s.pivot(index="table", columns="variant", values=c)[o]
    print("\n", m, "improvement %\n", p("improvement").round(1)); print(p("r2").round(3))
    print(pd.DataFrame({"mean": p("improvement").mean(), "median": p("improvement").median(), "r2": p("r2").mean(), "r2_med": p("r2").median(), "best": (p("rmse").eq(p("rmse").min(axis=1), axis=0)).sum(),
        "within2%": p("rmse").le(1.02 * p("rmse").min(axis=1), axis=0).sum(), "worse than none": (p("improvement") < 0).sum(), "model_s": p("model_s").mean(), "served": p("served").mean()}).round(3))
print(r[r.model == "rf"].pivot(index="table", columns="variant", values="leaky")[o]); print(r.drop_duplicates("table")[["table", "target", "rows", "query_columns"]])
k = pd.read_csv(f"{R}/results/mk_runs.csv"); print(k[k["query"].isin(r.table)])
