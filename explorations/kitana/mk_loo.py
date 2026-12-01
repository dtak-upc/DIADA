"""
Matryoshka on the Kitana leave-one-out queries of e2.py, with the paper's settings (benchmarks/paper/settings.json,
kitana_loo: top_k 20, n_hops 1, IncrementalRegressionFGS, metric mse, tol 0.01, corr_threshold 0.1) and the same
query preparation and scoring as e2.py (so the base RMSE is the same). Run in the augbench image (see run.sh):
    python /diada/explorations/kitana/mk_loo.py [n_queries] [n_jobs]

  lake    /kitana/mk_lake/<id>.csv: the raw tables (Matryoshka aggregates per key itself), indexed once
          (index name kitana_loo; tables over 100 columns skipped, its default and the paper's setup), with the key
          given to the index as in explorations/augbench/run_baselines.py (DBN)
  query   leave-one-out: the query's own table is excluded from retrieval (Augmenter exclude_tables), as the paper's
          "removed from the index before the query"
Writes /kitana/results/mk_runs.csv (query, base and augmented RMSE, improvement, columns added, time) and
mk_index.json (build time, tables indexed, size).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from e2 import KEY, OUT, ROOT, Lake, evaluate, query_table, test_queries  # noqa: E402

INDEX = "kitana_loo"


def build(lake: Lake) -> dict:
    import matryoshka as mk
    from run_baselines import _give_matryoshka_the_key, _patch_matryoshka_memory_tier
    from prepare import read
    d = ROOT / "mk_lake"
    if not d.exists():
        d.mkdir()
        for i in lake.ids:
            read(ROOT / "tables" / lake.meta[i]["file"]).to_csv(d / f"{i}.csv", index=False)
    index = mk.LakeIndex(INDEX)
    if index.exists():
        return json.loads((OUT / "mk_index.json").read_text())
    _give_matryoshka_the_key(KEY)
    _patch_matryoshka_memory_tier()
    t = time.perf_counter()
    index.build(str(d), max_workers=1)
    rec = dict(build_s=time.perf_counter() - t, tables=int(index.indexed_tables().height), size=index.stats().total_size)
    (OUT / "mk_index.json").write_text(json.dumps(rec, indent=1))
    return rec


def main() -> None:
    import matryoshka as mk
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None  # rerun these queries, merged into mk_runs.csv
    OUT.mkdir(exist_ok=True)
    lake = Lake()
    rec = build(lake)
    print(f"index: {rec}", flush=True)
    index = mk.LakeIndex(INDEX)
    runs = []
    if only and (OUT / "mk_runs.csv").exists():
        runs = [r for r in pd.read_csv(OUT / "mk_runs.csv").to_dict("records") if r["query"] not in only]
    for t in test_queries(lake, n):
        if only and t not in only:
            continue
        target = lake.meta[t]["target"]
        q = query_table(lake, t)
        base = evaluate(q, None, target)
        aug = mk.Augmenter(index, task="regression", top_k=20, metric="mse", tol=0.01, model="IncrementalRegressionFGS",
                           corr_threshold=0.1, n_jobs=jobs, exclude_tables=[f"{t}.csv"], params={"n_hops": 1})
        # Matryoshka names its log file after the target: a '/' in it ('Regents w/o ...') breaks the path, so the
        # target is renamed while it runs (the name plays no other role) and back for scoring
        alias = "target__" + "".join(ch if ch.isalnum() else "_" for ch in target)
        t0 = time.perf_counter()
        try:
            res = aug.augment(q.rename({target: alias}), key=KEY, target=alias)
            sec, table, err = time.perf_counter() - t0, res.table.rename({alias: target}), ""
        except Exception as e:  # recorded, not hidden
            sec, table, err = time.perf_counter() - t0, q, f"{type(e).__name__}: {e}"
        added = [c for c in table.columns if c not in q.columns]
        import polars as pl
        r = evaluate(table if isinstance(table, pl.DataFrame) else pl.from_pandas(table), None, target) if added else base
        imp = (base["rmse"] - r["rmse"]) / base["rmse"] * 100
        runs.append(dict(query=t, target=target, base_rmse=base["rmse"], rmse=r["rmse"], improvement=imp,
                         added=len(added), augment_s=sec, error=err))
        print(f"[{t}] Matryoshka: {len(added)} columns, RMSE {r['rmse']:.4g} ({imp:+.1f}%), {sec:.1f} s {err}", flush=True)
        pd.DataFrame(runs).to_csv(OUT / "mk_runs.csv", index=False)


if __name__ == "__main__":
    main()
