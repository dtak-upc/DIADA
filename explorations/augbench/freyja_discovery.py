"""
Join discovery with FREYJA (github.com/dtim-upc/FREYJA) for DIADA and the G-test (run in the freyja-runner image).

Configuration (FREYJA ranks candidate joins; turning a ranking into joins is ours, FREYJA has no acceptance rule):
  profiling   FREYJA's profiler over every column of the lake's tables (varchar_only=False: the AutoFeat lakes'
              keys are integers, which FREYJA's default, text only, would skip) and the query table's key column
              (the query table given to FREYJA holds its key only: like every other system's discovery, which
              queries the key, the target and features are never join columns), 4 workers
  ranking     FREYJA's pre-trained model (gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl), top TOP_K = 10
              candidate columns per query column
  search      breadth-first from the query table, up to HOPS = 4 rounds (the depth of the deepest AutoFeat lake):
              hop 1 queries the query key; later hops query every non-float column (keys are never floats) of the
              tables reached in the previous hop, except the column each was joined on
  joins       a table not reached yet is joined on its best-ranked candidate column (the first in FREYJA's ranking
              that belongs to an unreached table); materialize.py makes it many-to-one (unique column: a plain left
              join; otherwise the table is first aggregated per key value)
Writes /res/<lake>/_freyja.json: the joins with their FREYJA rank and score, profiling and query times.

Run with (freyja-runner):  python freyja_discovery.py --lakes credit steel ...
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

FREYJA = Path("/freyja")
TOP_K, HOPS, WORKERS, CAND_K = 10, 4, 4, 50
QUERIES = json.loads(Path("/mk_queries.json").read_text())["queries"] if Path("/mk_queries.json").exists() else None


def query_name(lake: str) -> str:
    return f"query_{lake}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(FREYJA))
    import joblib
    from app.core.distances.compute_distances import ComputeDistances, ComputeDistancesConfig
    from app.core.model.evaluate_benchmark_performance import ModelExecution
    from app.core.profiling.profiler import DataProfiler, ProfilerConfig
    model = joblib.load(FREYJA / "app" / "core" / "model" / "gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl")
    specs = {q["name"]: q for q in QUERIES}
    for lake in a.lakes:
        spec = specs[lake]
        work = Path("/tmp/freyja") / lake
        if work.exists():
            shutil.rmtree(work)
        (work / "lake").mkdir(parents=True)
        for f in Path(f"/lakes/{lake}").glob("*.csv"):
            shutil.copy2(f, work / "lake" / f.name)
        base = query_name(lake)
        pd.read_csv(Path(f"/q/{lake}/raw_{spec['query_table']}"), usecols=[spec["key"]], dtype=str)             .to_csv(work / "lake" / f"{base}.csv", index=False)
        t = time.perf_counter()
        DataProfiler(ProfilerConfig(datalake_path=work / "lake", output_profiles_path=work / "profiles.csv",
                                    max_workers=WORKERS, varchar_only=False)).generate_profiles_for_datalake()
        profile_sec = time.perf_counter() - t
        profiles = pd.read_pickle(work / "profiles_normalized.pkl")
        unique, floats = {}, set()
        for f in (work / "lake").glob("*.csv"):
            d = pd.read_csv(f, low_memory=False)
            unique.update({(f.stem, c): bool(d[c].dropna().is_unique) for c in d.columns})
            floats.update((f.stem, c) for c in d.columns if pd.api.types.is_float_dtype(d[c]))
        joined_on = {}
        dist = ComputeDistances(ComputeDistancesConfig(profiles_file_path=work / "profiles_normalized.pkl",
                                                       ground_truth_path=None, output_distances_path=work / "distances"))
        reached, frontier, joins, queries, online = {base}, [base], [], 0, 0.0
        for hop in range(1, HOPS + 1):
            nxt = []
            for table in frontier:
                for col in profiles.loc[profiles.dataset_name == table, "attribute_name"]:
                    if (table, col) in floats or joined_on.get(table) == col:
                        continue
                    dist.query_dataset, dist.query_attribute = table, col
                    t = time.perf_counter()
                    ComputeDistances.compute_distances_for_query(dist)
                    safe = f"{table}_{col}".replace("/", "_").replace("\\", "_")
                    ranking = ModelExecution.obtain_ranking(model, work / "distances" / f"distances_{safe}.csv",
                                                            TOP_K + 1, print_results=False)
                    online += time.perf_counter() - t
                    queries += 1
                    ranking = ranking[ranking.target_ds != table].head(TOP_K).reset_index(drop=True)
                    for rank, r in ranking.iterrows():
                        if r.target_ds in reached:
                            continue
                        joins.append(dict(hop=hop, left_table=table, left_column=col, right_table=r.target_ds,
                                          right_column=r.target_attr, rank=int(rank) + 1,
                                          score=float(r.normalized_score),
                                          right_unique=unique.get((r.target_ds, r.target_attr), False)))
                        reached.add(r.target_ds)
                        joined_on[r.target_ds] = r.target_attr
                        nxt.append(r.target_ds)
            frontier = nxt
            if not frontier:
                break
        # every candidate, for the target-guided join resolution (guided_joins.py): each non-float column of
        # every table (the query key included) queried once, FREYJA's top CAND_K kept with their scores
        cands, cand_sec = {}, 0.0
        for (table, col) in profiles[["dataset_name", "attribute_name"]].itertuples(index=False):
            if (table, col) in floats:
                continue
            dist.query_dataset, dist.query_attribute = table, col
            t = time.perf_counter()
            ComputeDistances.compute_distances_for_query(dist)
            safe = f"{table}_{col}".replace("/", "_").replace("\\", "_")
            ranking = ModelExecution.obtain_ranking(model, work / "distances" / f"distances_{safe}.csv",
                                                    CAND_K + 1, print_results=False)
            cand_sec += time.perf_counter() - t
            ranking = ranking[ranking.target_ds != table].head(CAND_K)
            cands[f"{table}\t{col}"] = [[r.target_ds, r.target_attr, float(r.normalized_score)]
                                         for r in ranking.itertuples()]
        out = Path("/res") / lake
        out.mkdir(parents=True, exist_ok=True)
        (out / "_freyja_candidates.json").write_text(json.dumps(dict(
            profile_s=profile_sec, online_s=cand_sec, queries=len(cands), top_k=CAND_K, candidates=cands,
            unique={f"{t}\t{c}": u for (t, c), u in unique.items()})))
        print(f"[{lake}] candidates: {len(cands)} queries, {cand_sec:.1f} s", flush=True)
        n_tables = len(list((work / "lake").glob("*.csv"))) - 1
        rec = dict(lake=lake, profile_s=profile_sec, online_s=online, queries=queries, tables=n_tables,
                   reached=len(reached) - 1, joins=joins,
                   config=dict(top_k=TOP_K, hops=HOPS, workers=WORKERS, varchar_only=False, query_table="key only",
                               query_columns="non-float, not the join column",
                               model="gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl"))
        out = Path("/res") / lake
        out.mkdir(parents=True, exist_ok=True)
        (out / "_freyja.json").write_text(json.dumps(rec, indent=1))
        print(f"[{lake}] FREYJA: profiles {profile_sec:.1f} s, {queries} queries {online:.1f} s; "
              f"reached {len(reached) - 1}/{n_tables} tables", flush=True)
        for j in joins:
            print(f"  hop {j['hop']}: {j['left_table']}.{j['left_column']} = {j['right_table']}.{j['right_column']} "
                  f"(rank {j['rank']}, score {j['score']:.3f}, unique {j['right_unique']})", flush=True)


if __name__ == "__main__":
    main()
