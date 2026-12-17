"""
Step 2 ablation, sampling: how many links each way of reading rows finds, how many of them are "false", and what it
costs (seconds, rows read). Two settings:

  Kitana (real data, no truth)   the builds of kitana.py (same step 1 joins, base pairs), compared with the reference
                                 rows_all (every row, one look, the G-test of MI <= delta):
                                   (i)   rows_all                      every row
                                   (ii)  rows_1000 / 5000 / 20000      a fixed number of rows (random, seed 0)
                                         share_0.01 / 0.05 / 0.1 / 0.2 a fixed share of the rows
                                   (iii) threshold_all                 estimated MI >= delta on every row, no test
                                   (iv)  main                          the sequential test: batches of 1,000, 2,000,
                                                                       ... rows until decided, at most 128,000 (DIADA)
                                         sequential_all                the same with no row cap
                                 false = a link the reference does not have; missed = a reference link not found
  bnlearn (truth known)          tests_known.py with --methods "DIADA" "DIADA all rows" "DIADA 1000 rows" ... (the
                                 sampled variants of SAMPLED below): false = a link between independent columns

    python resubmission/kitana.py build rows_all rows_1000 rows_5000 rows_20000 share_0.01 share_0.05 share_0.1 \\
                                        share_0.2 threshold_all sequential_all main
    python resubmission/sampling.py kitana          -> OUT/sampling/kitana.csv
    python resubmission/tests_known.py run --methods DIADA "DIADA all rows" "DIADA 1000 rows" "DIADA 5000 rows" \\
           "DIADA 10% rows" "DIADA threshold"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from resub_common import OUT  # noqa: E402

D = OUT / "sampling"
KITANA = ["rows_all", "rows_1000", "rows_5000", "rows_20000", "share_0.01", "share_0.05", "share_0.1", "share_0.2",
          "threshold_all", "main", "sequential_all"]


def pairs_of(build: Path) -> pd.Series:
    """the merged graph: (a, b) -> largest MI"""
    e = pd.read_parquet(build / "edges.parquet")
    return e.groupby(["a", "b"]).mi.max()


def cmd_kitana(configs=KITANA, ref="rows_all"):
    root = OUT / "kitana"
    R = pairs_of(root / ref)
    rk = set(R.index)
    rows = []
    for c in configs:
        b = root / c
        if not (b / "edges.parquet").exists():
            print(f"[{c}] not built: python resubmission/kitana.py build {c}")
            continue
        P = pairs_of(b)
        pk = set(P.index)
        meta = json.loads((b / "build.json").read_text())
        w = pd.read_csv(b / "wide.csv")
        weak = R[R < 2 * meta["settings"]["delta"]]  # reference links close to delta (the hard ones)
        rows.append(dict(config=c, links=len(pk), reference=len(rk), false=len(pk - rk), missed=len(rk - pk),
                         false_share=len(pk - rk) / max(len(pk), 1), recall=len(pk & rk) / max(len(rk), 1),
                         missed_weak=len(set(weak.index) - pk), step2_s=meta["step2_s"], test_s=meta["step2"]["test_s"],
                         rows_tested=int(w.rows_tested.sum()), rows_read_per_pair=float((w.rows_read * w.pairs).sum() / w.pairs.sum())))
    t = pd.DataFrame(rows)
    D.mkdir(parents=True, exist_ok=True)
    t.to_csv(D / "kitana.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    cmd_kitana(sys.argv[2:] or KITANA) if sys.argv[1:2] == ["kitana"] else print(__doc__)
