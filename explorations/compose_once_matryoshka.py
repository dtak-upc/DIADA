"""
Matryoshka (Turchenko et al., PVLDB 19(11), 2026; github.com/D2IP-TUB/Matryoshka) as the per-target
augmentation competitor in the compose-once pilot (explorations/compose_once_pilot.py).

Setting: every column of a dataset is a lake table of its own, (Key, x), so Matryoshka may pick any
subset of columns. For each target, the query table is (Key, target) on the TRAINING rows of the
pilot's split; the target's own table is excluded. Matryoshka's offline index is built once per
dataset (its one-time cost, the counterpart of DIADA's composition); its online augmentation runs
per target. Its picks are mapped back to columns and scored by the pilot's LightGBM on the same split.

Matryoshka settings: those of the paper's AutoFeat-lake runs (benchmarks/paper/settings.json):
conditional criteria (conditional_mahalanobis / conditional_gcv, tol 0.05), no correlation pruning,
1 hop, budget 1000 s per target; top_k = every table (instead of 20) so no column is out of reach;
n_jobs 1 and 1 index worker (DIADA runs single-threaded too).

Three steps (two Python environments; Matryoshka needs Python >= 3.11 and PostgreSQL):
  python explorations/compose_once_matryoshka.py export --datasets jannis miniboone       (DIADA env)
  <matryoshka env python> explorations/compose_once_matryoshka.py select --datasets ...  (Matryoshka env,
        MATRYOSHKA_DSN set, e.g. postgresql://postgres:matryoshka@localhost:5432/matryoshka)
  python explorations/compose_once_matryoshka.py evaluate --datasets ...                 (DIADA env)
Writes results/compose_once/matryoshka/<dataset>/{lake/, query_train.csv, meta.json, selected.json}
and adds the "Matryoshka" rows to results/compose_once/<dataset>_scores.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE.parent / "results" / "compose_once"


def export(name: str) -> None:
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(HERE))
    from compose_once_pilot import classification, load_split
    label, df, train, test, rng, train_idx = load_split(name)
    d = OUT / "matryoshka" / name
    (d / "lake").mkdir(parents=True, exist_ok=True)
    keys = np.array([f"k{i}" for i in range(len(df))])  # row position in the cleaned dataset
    tables, tasks = {}, {}
    for i, c in enumerate(df.columns):
        x = df[c].cat.codes.astype(float) if isinstance(df[c].dtype, pd.CategoricalDtype) else df[c].astype(float)
        f = f"c_{i}.csv"
        pd.DataFrame({"Key": keys, "x": x.values}).to_csv(d / "lake" / f, index=False)
        tables[f] = c
        tasks[c] = "classification" if classification(df[c], c == label) else "regression"
    q = df.iloc[train_idx].copy()
    for c in q.columns:
        if isinstance(q[c].dtype, pd.CategoricalDtype):
            q[c] = q[c].cat.codes
    q.insert(0, "Key", keys[train_idx])
    q.to_csv(d / "query_train.csv", index=False)
    others = [c for c in df.columns if c != label]
    (d / "meta.json").write_text(json.dumps(dict(tables=tables, tasks=tasks, targets=[label] + others), indent=1))
    print(f"{name}: lake of {len(tables)} one-column tables, {len(df)} rows; query on {len(q)} training rows")


def select(name: str, budget: float, only: list | None) -> None:
    import polars as pl
    import matryoshka as mk
    d = OUT / "matryoshka" / name
    meta = json.loads((d / "meta.json").read_text())
    col_table = {c: f for f, c in meta["tables"].items()}
    index = mk.LakeIndex(f"co_{name}")
    sel_path = d / "selected.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    if not index.exists():
        t = time.perf_counter()
        index.build(d / "lake", max_workers=1)
        sel["_index_seconds"] = time.perf_counter() - t
        sel_path.write_text(json.dumps(sel, indent=1))
    st = index.stats()
    print(f"{name}: index {st.rows:,} rows over {st.tables_indexed} tables, {st.total_size}, "
          f"built in {sel.get('_index_seconds', float('nan')):.0f} s", flush=True)
    raw = pl.read_csv(d / "query_train.csv")
    for target in meta["targets"]:
        if (only and target not in only) or target in sel:
            continue
        task = meta["tasks"][target]
        query = mk.prepare_query_table(raw.select("Key", target), key="Key", target=target, task=task)
        aug = mk.Augmenter(index, task=task, top_k=len(meta["tables"]), corr_threshold=None, n_jobs=1,
                           budget_seconds=budget, exclude_tables=[col_table[target]], params={"n_hops": 1})
        res = aug.augment(query, key="Key", target=target)
        plan = [str(p) for p in res.plan]
        cols = []
        for p in plan:  # "c_<i>.csv.x_<aggregate>[__suffix]" -> the column of table c_<i>.csv
            f = p.split(".csv")[0] + ".csv"
            c = meta["tables"].get(f)
            if c is not None and c != target and c not in cols:
                cols.append(c)
        sel[target] = dict(task=task, plan=plan, columns=cols, seconds=res.runtime_seconds)
        sel_path.write_text(json.dumps(sel, indent=1))
        print(f"  {target:>14} [{task[:3]}] {len(cols):>2} columns in {res.runtime_seconds:6.1f} s: {cols}", flush=True)


def evaluate(name: str) -> None:
    import pandas as pd
    sys.path.insert(0, str(HERE))
    from compose_once_pilot import classification, fit_score, load_split
    label, df, train, test, _, _ = load_split(name)
    sel = json.loads((OUT / "matryoshka" / name / "selected.json").read_text())
    f = OUT / f"{name}_scores.csv"
    scores = pd.read_csv(f)
    scores = scores[scores.method != "Matryoshka"]
    rows = []
    for target, s in sel.items():
        if target.startswith("_"):
            continue
        clf = classification(df[target], target == label)
        score, _, _ = fit_score(train, test, target, s["columns"], clf)
        rows.append(dict(dataset=name, target=target, task="clf" if clf else "reg", method="Matryoshka",
                         score=score, n_features=len(s["columns"]), fit_seconds=s["seconds"]))
    pd.concat([scores, pd.DataFrame(rows)]).to_csv(f, index=False)
    print(f"{name}: {len(rows)} Matryoshka rows added to {f.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "select", "evaluate"])
    ap.add_argument("--datasets", nargs="+", default=["jannis"])
    ap.add_argument("--budget", type=float, default=1000.0)
    ap.add_argument("--targets", nargs="*", default=None, help="select: only these targets")
    a = ap.parse_args()
    for name in a.datasets:
        if a.step == "export":
            export(name)
        elif a.step == "select":
            select(name, a.budget, a.targets)
        else:
            evaluate(name)


if __name__ == "__main__":
    main()
