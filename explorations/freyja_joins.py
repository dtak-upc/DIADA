"""
Join discovery with FREYJA (Maynou et al., github.com/dtim-upc/FREYJA, main branch) before DIADA, instead of
handing DIADA the lake's declared join graph. Run in FREYJA's environment (Python 3.9, its requirements).

FREYJA: (1) profile every text column of the lake (offline, once), (2) the profile distances from a query
column to every other column, (3) its pre-trained model ranks the candidates by predicted join quality.
FREYJA ranks; turning rankings into joins is ours (FREYJA has no acceptance rule):
  starting from the base table (table_0_0.csv), up to --hops rounds: for every text column of every table
  reached so far, its top --top-k candidates in FREYJA's ranking; a table not yet reached is joined on its
  best-ranked candidate column, if that column is unique in its table (a many-to-one join, so the base
  table's rows are kept; Matryoshka aggregates instead, DIADA's paper pre-aggregates).
Writes results/compose_once/autofeat/<lake>_freyja.json: the joins, their FREYJA rank and score, times.

Run with (FREYJA env):  python explorations/freyja_joins.py --lakes credit steel eyemove --out <lakes dir>
        --freyja <FREYJA repo> [--hops 3] [--top-k 10]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RES = HERE.parent / "results" / "compose_once" / "autofeat"
BASE = "table_0_0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", default=["credit", "steel", "eyemove"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--freyja", type=Path, required=True)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=10)
    a = ap.parse_args()
    sys.path.insert(0, str(a.freyja))
    import joblib
    from app.core.distances.compute_distances import ComputeDistances, ComputeDistancesConfig
    from app.core.model.evaluate_benchmark_performance import ModelExecution
    from app.core.profiling.profiler import DataProfiler, ProfilerConfig
    model = joblib.load(a.freyja / "app" / "core" / "model" / "gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl")
    for lake in a.lakes:
        work = a.out.parent / "freyja_work" / lake
        if work.exists():
            shutil.rmtree(work)
        (work / "lake").mkdir(parents=True)
        for f in (a.out / lake).glob("table_*.csv"):  # the tables only (not _metadata/)
            shutil.copy2(f, work / "lake" / f.name)
        t = time.perf_counter()
        DataProfiler(ProfilerConfig(datalake_path=work / "lake", output_profiles_path=work / "profiles.csv",
                                    max_workers=4, varchar_only=True)).generate_profiles_for_datalake()
        profile_sec = time.perf_counter() - t
        profiles = pd.read_pickle(work / "profiles_normalized.pkl")
        unique = {}
        for f in (work / "lake").glob("table_*.csv"):
            d = pd.read_csv(f, dtype=str)
            unique.update({(f.stem, c): bool(d[c].is_unique) for c in d.columns})
        dist = ComputeDistances(ComputeDistancesConfig(profiles_file_path=work / "profiles_normalized.pkl",
                                                       ground_truth_path=None, output_distances_path=work / "distances"))
        reached, frontier, joins, queries, online = {BASE}, [BASE], [], 0, 0.0
        for hop in range(1, a.hops + 1):
            nxt = []
            for table in frontier:
                for col in profiles.loc[profiles.dataset_name == table, "attribute_name"]:
                    dist.query_dataset, dist.query_attribute = table, col
                    t = time.perf_counter()
                    ComputeDistances.compute_distances_for_query(dist)
                    safe = f"{table}_{col}".replace("/", "_").replace("\\", "_")
                    path = work / "distances" / f"distances_{safe}.csv"
                    ranking = ModelExecution.obtain_ranking(model, path, a.top_k + 1, print_results=False)
                    online += time.perf_counter() - t
                    queries += 1
                    ranking = ranking[ranking.target_ds != table].head(a.top_k).reset_index(drop=True)
                    for rank, r in ranking.iterrows():
                        if r.target_ds in reached or not unique.get((r.target_ds, r.target_attr), False):
                            continue
                        joins.append(dict(hop=hop, left_table=f"{table}.csv", left_column=col,
                                          right_table=f"{r.target_ds}.csv", right_column=r.target_attr,
                                          rank=int(rank) + 1, score=float(r.normalized_score)))
                        reached.add(r.target_ds)
                        nxt.append(r.target_ds)
            frontier = nxt
            if not frontier:
                break
        n_tables = len(list((work / "lake").glob("table_*.csv")))
        rec = dict(lake=lake, profile_seconds=profile_sec, online_seconds=online, queries=queries,
                   tables=n_tables, reached=len(reached), joins=joins, hops=a.hops, top_k=a.top_k)
        RES.mkdir(parents=True, exist_ok=True)
        (RES / f"{lake}_freyja.json").write_text(json.dumps(rec, indent=1))
        print(f"{lake}: profiles {profile_sec:.1f} s, {queries} queries {online:.1f} s; reached {len(reached)}/{n_tables} tables", flush=True)
        for j in joins:
            print(f"  hop {j['hop']}: {j['left_table']}.{j['left_column']} = {j['right_table']}.{j['right_column']} "
                  f"(rank {j['rank']}, score {j['score']:.3f})", flush=True)


if __name__ == "__main__":
    main()
