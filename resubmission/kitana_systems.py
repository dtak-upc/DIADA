"""
The augmentation systems on the Kitana leave-one-out targets, so that kitana.py models --systems scores their columns
with the same protocol as DIADA's (both models). Run in the augbench image.

    python /diada/resubmission/kitana_systems.py matryoshka [--targets N] [--jobs 8]
    python /diada/resubmission/kitana_systems.py layout     [--targets N]       then, on the host, for each target:
    sh explorations/augbench/run_all.sh "kitana_t012 kitana_t089 ..." "prepare lsh arda autofeat kitana index_qcr qcr index_cocoa cocoa metam"

  matryoshka  one index of the whole lake (index kitana_loo, as explorations/kitana/mk_loo.py: tables over 100 columns
              skipped, DBN given as the key), each target with its own table excluded (exclude_tables); the paper's
              Kitana settings (top_k 20, n_hops 1, IncrementalRegressionFGS, mse, tol 0.01, corr 0.1). Writes
              RES/kitana_<t>/Matryoshka.parquet (prepared query key + added columns) and .json (seconds, plan); the index
              build time and size: RES/kitana/_index_matryoshka.json
  layout      the other systems need a lake per target: /aug/lakes/kitana_<t>/ = every lake table but t (symlinks to
              /aug/kitana_lake/, copied there once from /kitana/mk_lake), /aug/q/kitana_<t>/<t>.csv (key + the query's
              features + target), splits.json; the specs go to resubmission/augbench_queries.json, which
              explorations/augbench/common.py specs() reads. Each target then costs one LSH index, one COCOA and one
              QCR index and every system (each <= 6 min): up to about an hour per target
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from resub_common import AUG, KITANA, REPO, RES  # noqa: E402
from kitana import KEY, query_table, targets  # noqa: E402

SPEC_FILE = HERE / "augbench_queries.json"


def cmd_matryoshka(n, jobs):
    import matryoshka as mk
    import polars as pl
    sys.path.insert(0, str(REPO / "explorations" / "kitana"))
    sys.path.insert(0, str(REPO / "explorations" / "augbench"))
    from e2 import Lake
    from mk_loo import INDEX, build
    rec = build(Lake())
    (RES / "kitana").mkdir(parents=True, exist_ok=True)
    (RES / "kitana" / "_index_matryoshka.json").write_text(json.dumps(rec, indent=1, default=str))
    index = mk.LakeIndex(INDEX)
    ts, meta = targets(n)
    for t in ts:
        out = RES / f"kitana_{t}"
        if (out / "Matryoshka.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        target = meta[t]["target"]
        q, _ = query_table(t, meta[t])
        q = pl.from_pandas(q)
        aug = mk.Augmenter(index, task="regression", top_k=20, metric="mse", tol=0.01, model="IncrementalRegressionFGS",
                           corr_threshold=0.1, n_jobs=jobs, exclude_tables=[f"{t}.csv"], params={"n_hops": 1})
        alias = "target__" + "".join(ch if ch.isalnum() else "_" for ch in target)  # '/' in a target breaks its log path
        t0 = time.perf_counter()
        try:
            res = aug.augment(q.rename({target: alias}), key=KEY, target=alias)
            table, err, plan = res.table.rename({alias: target}), "", [str(p) for p in res.plan]
        except Exception as e:  # noqa: BLE001  recorded, not hidden
            table, err, plan = q, f"{type(e).__name__}: {e}", []
        sec = time.perf_counter() - t0
        table = table.to_pandas() if hasattr(table, "to_pandas") else table
        added = [c for c in table.columns if c not in q.columns]
        if len(table) != q.height:
            err = err or f"rows changed: {q.height} -> {len(table)}"
        table[[KEY] + added].to_parquet(out / "Matryoshka.parquet", index=False)
        (out / "Matryoshka.json").write_text(json.dumps(dict(online_s=sec, n_added=len(added), added_columns=added,
                                                             plan=plan, error=err), indent=1))
        print(f"[{t}] Matryoshka: {len(added)} columns in {sec:.1f} s {err}", flush=True)


def cmd_layout(n):
    from diada.lake.io import read_table
    src = AUG / "kitana_lake"
    if not src.exists():
        src.mkdir(parents=True)
        for f in sorted((KITANA / "mk_lake").glob("*.csv")):
            os.link(f, src / f.name) if f.stat().st_dev == src.stat().st_dev else __import__("shutil").copy2(f, src / f.name)
    ts, meta = targets(n)
    specs = json.loads(SPEC_FILE.read_text())["queries"] if SPEC_FILE.exists() else []
    specs = {s["name"]: s for s in specs}
    for t in ts:
        m, lake = meta[t], f"kitana_{t}"
        ld, qd = AUG / "lakes" / lake, AUG / "q" / lake
        ld.mkdir(parents=True, exist_ok=True)
        qd.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.csv")):
            if f.stem != t and not (ld / f.name).exists():
                (ld / f.name).symlink_to(f)
        raw = read_table(src / f"{t}.csv")
        feats = [c for c in m["features"] if c in raw.columns and c != m["target"]]
        cat = [c for c in feats if not pd.api.types.is_numeric_dtype(raw[c]) or c == KEY]
        num = [c for c in feats if c not in cat]
        raw[list(dict.fromkeys([KEY] + feats + [m["target"]]))].to_csv(qd / f"{t}.csv", index=False)
        (qd / "splits.json").write_text(json.dumps([dict(features=[c for c in [KEY] + cat if c != m["target"]],
                                                         target=m["target"], target_type="regression",
                                                         categorical_features=list(dict.fromkeys([KEY] + cat)),
                                                         numeric_features=num, query_col=KEY)], indent=1))
        specs[lake] = dict(name=lake, dataset=t, lake=lake, task="regression", query_table=f"{t}.csv", key=KEY,
                           target=m["target"], categorical_features=list(dict.fromkeys([KEY] + cat)), numeric_features=num)
        print(f"[{lake}] {len(list(ld.glob('*.csv')))} lake tables, query {raw.shape}", flush=True)
    SPEC_FILE.write_text(json.dumps(dict(description="Kitana leave-one-out targets as AugBench-layout lakes "
                                                     "(resubmission/kitana_systems.py layout)", queries=list(specs.values())), indent=1))
    print("lakes: " + " ".join(f"kitana_{t}" for t in ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["matryoshka", "layout"])
    ap.add_argument("--targets", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    cmd_matryoshka(a.targets, a.jobs) if a.cmd == "matryoshka" else cmd_layout(a.targets)


if __name__ == "__main__":
    main()
