"""
Capping LIMA's pattern size (CompiledLIMA(max_size=s)): time, patterns, and how DIADA's graph changes
(edges = column pairs with soundness > 4, both directions merged) against the uncapped run (LIMA's
matrices saved by explorations/lima_profile.py in results/compose_once/lima_profile_matrices).

Run with:  python explorations/lima_max_size.py [--cases jannis super50 super100] [--sizes 2 3 4 5 6]
Writes results/compose_once/lima_max_size.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from lima_profile import OUT, SETTINGS, dataset, frame  # noqa: E402


def edges(m: np.ndarray) -> set:
    s = np.maximum(m, m.T)
    return {(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(s > 4, 1)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["jannis", "super50", "super100"])
    ap.add_argument("--settings", nargs="+", default=["C", "D"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[2, 3, 4, 5, 6])
    a = ap.parse_args()
    from diada.core.LIMA.compiled import CompiledLIMA
    rows = []
    for case in a.cases:
        df = frame(case)
        for st in a.settings:
            ds = dataset(df, SETTINGS[st])
            full = np.load(OUT / "lima_profile_matrices" / f"{case}_{st}.npy")
            ef = edges(full)
            for size in a.sizes:
                e = CompiledLIMA(ds, seed=42, max_size=size)
                t = time.perf_counter()
                m = e.run()
                sec = time.perf_counter() - t
                ec = edges(m)
                r = dict(case=case, setting=st, max_size=size, seconds=sec, patterns=e.stats["patterns"],
                         edges_full=len(ef), edges=len(ec), lost=len(ef - ec), gained=len(ec - ef),
                         cells_changed=int((~np.isclose(m, full)).sum()))
                rows.append(r)
                print(f"{case:>9} {st} max_size {size}: {sec:6.1f} s, {r['patterns']:>9,} patterns, edges {len(ec)}/{len(ef)} "
                      f"(lost {r['lost']}, gained {r['gained']}), matrix cells changed {r['cells_changed']}", flush=True)
                pd.DataFrame(rows).to_csv(OUT / "lima_max_size.csv", index=False)


if __name__ == "__main__":
    main()
