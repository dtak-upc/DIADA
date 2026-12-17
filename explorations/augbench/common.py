"""
Side-by-side benchmark of feature-augmentation systems on the eight AutoFeat lakes of the Matryoshka paper
(PVLDB 19(11), Section 7.2; lakes: Zenodo 10.5281/zenodo.23663494).

Layout (inside the containers; the Docker volume `augdata` holds /aug):
  /aug/lakes/<lake>/      the lake's tables (the archive's copies of the query table removed, see README.md)
  /aug/q/<lake>/          the query table (<lake>.csv, prepared), raw_<lake>.csv, splits.json; join paths go here
  /aug/lsh/<lake>/        LSH Ensemble index (the baselines' discovery, as in the paper)
  /res/<lake>/<system>.parquet / .json   the added columns (keyed by the query key) and the run record
Symlinks /q -> /aug/q, /lakes -> /aug/lakes, /augmentation/Aurum/graphs -> /aug/lsh (the adapters' paths).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

AUG = Path("/aug")
Q = Path("/q")
LAKES = Path("/lakes")
LSH = AUG / "lsh"
RES = Path("/res")
ORDER = ["credit", "steel", "eyemove", "bioresponse", "school", "jannis", "miniboone", "covertype"]  # by size on disk


def specs() -> dict:
    qs = json.loads(Path("/mk/benchmarks/paper/autofeat_queries.json").read_text())["queries"]
    out = {q["name"]: q for q in qs}
    out.update({f"{n}_tj": q for n, q in list(out.items())})  # the true-join lakes (build_tj.py): same queries
    local = Path(__file__).parent / "diada_queries.json"  # the DIADA paper's noisy tables as one-table lakes (build_diada.py)
    if local.exists():
        out.update({q["name"]: q for q in json.loads(local.read_text())["queries"]})
    resub = Path(__file__).parent.parent.parent / "resubmission" / "augbench_queries.json"  # kitana_systems.py layout
    if resub.exists():
        out.update({q["name"]: q for q in json.loads(resub.read_text())["queries"]})
    return out


def features(spec: dict) -> list:
    return [c for c in spec["categorical_features"] + spec["numeric_features"] if c != spec["key"]]


def save(lake: str, system: str, added, rec: dict) -> None:
    """added: a polars/pandas frame with the query key (normalized) first and the added columns"""
    import pandas as pd
    out = RES / lake
    out.mkdir(parents=True, exist_ok=True)
    if added is not None:
        if not isinstance(added, pd.DataFrame):
            added = added.to_pandas()
        added.columns = [str(c) for c in added.columns]
        added.to_parquet(out / f"{system}.parquet", index=False)
        rec["n_added"] = added.shape[1] - 1
        rec["added_columns"] = list(added.columns[1:])
    (out / f"{system}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"[{lake}] {system}: {rec.get('n_added', 0)} added columns; " +
          ", ".join(f"{k} {v:.1f}" for k, v in rec.items() if k.endswith("_s") and isinstance(v, float)), flush=True)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
