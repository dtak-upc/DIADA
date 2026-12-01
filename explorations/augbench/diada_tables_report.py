"""
The DIADA paper's noisy tables (diada_* lakes) scored by organize_eval.py, split by task:
  classification   accuracy
  regression       R^2 and the mean squared error, recovered per split as MSE = (1 - R^2) * Var_test(y)
                   (test_target_var.py); MSE ratio = the configuration's MSE / the whole table's (below 1 is better),
                   averaged over the lakes (MSEs themselves are in the targets' units, so only per lake)
Per configuration: lakes, mean score and difference from the whole table, columns sent, injected noise sent (and its
share of the columns sent), and the lakes within 0.005 of the whole table.
Writes results/augbench/organize_eval/diada_by_task.csv and diada_regression_mse.csv.
Run with:  python explorations/augbench/diada_tables_report.py [lakes to leave out, without diada_]
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results/augbench/organize_eval"
SHOW = ["whole", "neighbours", "base 1-hop", "components", "pruned top-20", "system: AutoFeat", "system: Kitana",
        "system: Matryoshka", "system: QCR", "system: ARDA", "system: METAM", "system: COCOA"]
NAMES = {"neighbours": "ours: direct links", "base 1-hop": "ours: 1-hop", "components": "ours: component",
         "pruned top-20": "ours: broken triangles, top-20"}
SYSTEM_FILES = {"QCR": ["QCR", "QCR (0-1 target)"]}


def times(lake: str, config: str) -> tuple[float, float]:
    """(built once, per target) seconds. Ours: DIADA's graph (+ organizing for 1-hop, + triangle breaking for the
    pruned rule), serving is a lookup; whole table: nothing. Systems: their index or LSH discovery (offline_s), and
    their run for the target (elapsed wall_s, else online + materialize: METAM, Matryoshka)"""
    import json
    tm = pd.read_csv(OUT / "timings.csv").set_index("lake")
    if config == "whole":
        return 0.0, 0.0
    if not config.startswith("system: "):
        t = tm.loc[lake]
        once = t.diada_s + {"base 1-hop": t.organize_s, "pruned top-20": t.prune_s}.get(config, 0.0)
        serve = t.get(f"serve_{config}", 0.0)
        return float(once), float(0.0 if pd.isna(serve) else serve)
    name = config[8:]
    for n in SYSTEM_FILES.get(name, [name]):
        f = OUT.parent / lake / f"{n}.json"
        if f.exists():
            rec = json.loads(f.read_text())
            per = rec.get("wall_s") or rec.get("online_s", 0.0) + rec.get("materialize_s", 0.0)
            return float(rec.get("offline_s", 0.0)), float(per)
    return float("nan"), float("nan")


def main() -> None:
    import sys
    skip = {f"diada_{n}" for n in sys.argv[1:]}  # lakes to leave out, e.g. one waiting to be re-scored
    runs = pd.read_csv(OUT / "runs.csv")
    runs = runs[runs.lake.str.startswith("diada_") & ~runs.lake.isin(skip)].copy()
    runs["config"] = runs.config.str.replace(" (0-1 target)", "", regex=False)
    runs = runs[runs.config.isin(SHOW)]
    var = pd.read_csv(OUT / "test_target_var.csv")
    runs = runs.merge(var, on=["lake", "split"], how="left")
    reg = runs.task.eq("regression")
    runs.loc[reg, "mse"] = (1 - runs.loc[reg, "score"]) * runs.loc[reg, "var"]
    whole = runs[runs.config == "whole"].set_index(["lake", "split"])
    key = runs.set_index(["lake", "split"]).index
    runs["vs_whole"] = runs.score.values - whole.score.reindex(key).values
    runs["mse_ratio"] = runs.mse.values / whole.mse.reindex(key).values
    per_lake = runs.groupby(["task", "lake", "config"]).agg(score=("score", "mean"), mse=("mse", "mean"),
                                                            mse_ratio=("mse_ratio", "mean"), vs_whole=("vs_whole", "mean"),
                                                            features=("features", "mean"), injected=("injected", "mean"))
    per_lake = per_lake.reset_index()
    t = [times(lake, c) for lake, c in zip(per_lake.lake, per_lake.config)]
    per_lake["once_s"], per_lake["per_target_s"] = [x[0] for x in t], [x[1] for x in t]
    per_lake["noise_share"] = per_lake.injected / per_lake.features.clip(lower=1)
    per_lake["close"] = per_lake.vs_whole >= -0.005
    out = []
    for task, d in per_lake.groupby("task"):
        agg = dict(lakes=("lake", "nunique"), score=("score", "mean"), vs_whole=("vs_whole", "mean"),
                   features=("features", "mean"), injected=("injected", "mean"), noise_share=("noise_share", "mean"),
                   close=("close", "sum"), once_s=("once_s", "mean"), per_target_s=("per_target_s", "mean"))
        if task == "regression":
            agg["mse_ratio"] = ("mse_ratio", "mean")
        g = d.groupby("config").agg(**agg).reindex(SHOW).rename(index=NAMES)
        g.insert(0, "task", task)
        out.append(g)
        print(f"\n== {task} ({d.lake.nunique()} lakes: {', '.join(sorted(l[6:] for l in d.lake.unique()))})")
        print(g.drop(columns="task").round(3).to_string())
    pd.concat(out).to_csv(OUT / "diada_by_task.csv")
    r = per_lake[per_lake.task == "regression"]
    mse = r.pivot(index="config", columns="lake", values="mse").reindex(SHOW).rename(index=NAMES)
    mse.columns = [c[6:] for c in mse.columns]
    r2 = r.pivot(index="config", columns="lake", values="score").reindex(SHOW).rename(index=NAMES)
    r2.columns = [c[6:] for c in r2.columns]
    mse.to_csv(OUT / "diada_regression_mse.csv")
    print("\n== regression, MSE per lake (R^2 below)\n" + mse.to_string(float_format=lambda v: f"{v:.4g}"))
    print("\n" + r2.round(3).to_string())


if __name__ == "__main__":
    main()
