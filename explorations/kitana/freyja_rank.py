"""
Freyja's join-quality score for every ordered pair of Kitana tables (run in the freyja-runner image, see run.sh):
Freyja's profiler over /kitana/freyja_lake (each table's distinct keys, one column DBN), then for each table its key
column is the query and Freyja's pre-trained model ranks every other table's key column.
Writes /kitana/freyja_scores.csv (query, candidate, rank, score) and /kitana/freyja_times.json.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

FREYJA = Path("/freyja")
ROOT = Path("/kitana")
WORK = Path("/tmp/freyja_kitana")


def main() -> None:
    sys.path.insert(0, str(FREYJA))
    import joblib
    from app.core.distances.compute_distances import ComputeDistances, ComputeDistancesConfig
    from app.core.model.evaluate_benchmark_performance import ModelExecution
    from app.core.profiling.profiler import DataProfiler, ProfilerConfig
    model = joblib.load(FREYJA / "app" / "core" / "model" / "gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl")
    if WORK.exists():
        shutil.rmtree(WORK)
    shutil.copytree(ROOT / "freyja_lake", WORK / "lake")
    n = len(list((WORK / "lake").glob("*.csv")))
    t = time.perf_counter()
    DataProfiler(ProfilerConfig(datalake_path=WORK / "lake", output_profiles_path=WORK / "profiles.csv",
                                max_workers=4, varchar_only=False)).generate_profiles_for_datalake()
    profile_s = time.perf_counter() - t
    profiles = pd.read_pickle(WORK / "profiles_normalized.pkl")
    dist = ComputeDistances(ComputeDistancesConfig(profiles_file_path=WORK / "profiles_normalized.pkl",
                                                   ground_truth_path=None, output_distances_path=WORK / "distances"))
    rows, t = [], time.perf_counter()
    for table, col in profiles[["dataset_name", "attribute_name"]].itertuples(index=False):
        dist.query_dataset, dist.query_attribute = table, col
        ComputeDistances.compute_distances_for_query(dist)
        ranking = ModelExecution.obtain_ranking(model, WORK / "distances" / f"distances_{table}_{col}.csv", n + 1,
                                                print_results=False)
        ranking = ranking[ranking.target_ds != table].reset_index(drop=True)
        rows += [dict(query=table, candidate=r.target_ds, rank=i + 1, score=float(r.normalized_score))
                 for i, r in enumerate(ranking.itertuples())]
    query_s = time.perf_counter() - t
    pd.DataFrame(rows).to_csv(ROOT / "freyja_scores.csv", index=False)
    (ROOT / "freyja_times.json").write_text(json.dumps(dict(profile_s=profile_s, query_s=query_s, tables=n)))
    print(f"Freyja: {n} tables profiled in {profile_s:.1f} s, {n} queries ranked in {query_s:.1f} s", flush=True)


if __name__ == "__main__":
    main()
