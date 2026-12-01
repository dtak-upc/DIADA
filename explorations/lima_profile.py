"""
Where does LIMA's time go? Its two steps, timed separately:
  1 count_predicates  the single predicates on batches of sampled pairs
  2 search            the depth-first growth of predicate sets
with DIADA's default predicates (C: 10 buckets, {=, !=}) and the ordered ones (D: the same buckets,
{=, !=, >, <=, <, >=}), on jannis (the compose-once pilot's training rows) and on superconductivity's
first 50 / 100 columns (the dense case where the graph slowed down). Optionally the same for an engine
class given by --engine module:Class (e.g. the parallel one), checking its matrix equals LIMA's.

Run with:  python explorations/lima_profile.py [--cases jannis super50 super100] [--engine mod:Class]
Writes results/compose_once/lima_profile.csv
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from compose_once_pilot import OUT, load_split  # noqa: E402
from compose_once_predicates import dataset  # noqa: E402

SETTINGS = {"C": "C buckets, unordered", "D": "D buckets, ordered", "E": "E buckets, paper's"}


def frame(case: str) -> pd.DataFrame:
    if case == "jannis":
        return load_split("jannis")[2]
    n = int(case.replace("super", ""))
    df = pd.read_csv(ROOT / "data" / "base_datasets" / "superconductivity.csv")
    return df.iloc[:, :n]


def timed(engine, ds) -> tuple[dict, np.ndarray]:
    e = engine(ds, seed=42)
    t0 = time.perf_counter()
    e.count_predicates()
    t1 = time.perf_counter()
    order = sorted(range(len(e.preds)), key=lambda i: -e.node[frozenset([e.preds[i]])].mlo)
    e.order = [e.preds[i] for i in order]
    if hasattr(e, "search_all"):
        e.search_all()
    else:
        for i in range(len(e.order)):
            e.search(frozenset([e.order[i]]), i)
    t2 = time.perf_counter()
    return dict(count_s=t1 - t0, search_s=t2 - t1, total_s=t2 - t0, predicates=len(e.preds),
                patterns=e.stats["patterns"], pairs=e.stats["pairs_sampled"]), e.matrix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["jannis", "super50", "super100"])
    ap.add_argument("--settings", nargs="+", default=["C", "D"])
    ap.add_argument("--engine", default=None, help="module:Class of an alternative engine (checked against LIMA)")
    ap.add_argument("--skip-base", action="store_true", help="time the alternative engine only (needs saved matrices)")
    a = ap.parse_args()
    from diada.core.LIMA import LIMA
    engines = [] if a.skip_base else [("LIMA", LIMA)]
    if a.engine:
        mod, cls = a.engine.split(":")
        engines.append((cls, getattr(importlib.import_module(mod), cls)))
    out = OUT / "lima_profile.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    cache = OUT / "lima_profile_matrices"
    cache.mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        df = frame(case)
        for s in a.settings:
            ds = dataset(df, SETTINGS[s])
            ref_path = cache / f"{case}_{s}.npy"
            for name, engine in engines:
                r, m = timed(engine, ds)
                if name == "LIMA":
                    np.save(ref_path, m)
                    same = True
                else:
                    same = bool(np.array_equal(np.load(ref_path), m)) if ref_path.exists() else None
                r = dict(case=case, columns=df.shape[1], rows=len(df), setting=s, engine=name, identical_to_LIMA=same, **r)
                rows = [x for x in rows if not (x["case"] == case and x["setting"] == s and x["engine"] == name)] + [r]
                print(f"{case:>9} {s} {name:>12}: count {r['count_s']:7.1f} s  search {r['search_s']:7.1f} s  "
                      f"({r['predicates']} predicates, {r['patterns']:,} patterns)  identical={same}", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()


class CompiledLIMA12:
    """CompiledLIMA with 12 threads (for --engine lima_profile:CompiledLIMA12)"""
    def __new__(cls, ds, seed=42):
        from diada.core.LIMA.compiled import CompiledLIMA
        return CompiledLIMA(ds, seed=seed, n_jobs=12)
