"""
V2/V3 with full counts (explorations/v2_exact.py) vs the fixed sample (explorations/v3_split.py),
on the same V1 graphs, for the synthetic benchmarks (seeds 42, 0-4; groups against the expected
ones) and the old benchmarks (diamonds, bank, house_sales, bank_mn; seeds 42, 0, 1).
The sequential version's results for the same runs are in results/sequential/runs.csv.

Run with:  python explorations/exact_experiment.py
Writes results/v2_exact/{runs.csv, tests.csv}
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

from diada import paths
from diada.core.dataset_builder import build_soundness_graph

sys.path.insert(0, str(Path(__file__).parent))
import v2_exact  # noqa: E402
import v3_split  # noqa: E402
from synthetic_triads import EXPECTED  # noqa: E402
from v1_experiment import EXPECTED_GROUPS, OLD  # noqa: E402
from v1_two_sided import run  # noqa: E402
from v2_split import target_dataset  # noqa: E402
from v3_split_experiment import grouping_text  # noqa: E402

OUT = paths.RESULTS_DIR / "v2_exact"


def one(benchmark: str, df: pd.DataFrame, seed: int, target=None, expected=None):
    r = run(df, two_sided=True, seed=seed)
    g = build_soundness_graph(r["soundness"], threshold=4)
    runs, tests = [], []
    for method in ("fixed", "exact"):
        start = time.perf_counter()
        v = v3_split.run_v2_v3(r["lima"], g) if method == "fixed" else v2_exact.run_v2_v3(r["lima"], g)
        seconds = time.perf_counter() - start
        all_tests = v["v3"]["tests"] + v["v3"]["open_tests"]
        row = dict(benchmark=benchmark, seed=seed, method=method, edges=g.number_of_edges(),
                   triangle_tests=len(v["v3"]["tests"]), open_tests=len(v["v3"]["open_tests"]),
                   unsure=sum(t.get("decision") == "unsure" for t in all_tests), v2_splits=len(v["v3"]["splits"]),
                   v3_separated=len(v["v3"]["separated"]), seconds=round(seconds, 3), v1_seconds=round(r["seconds"], 3))
        if expected is not None:
            got = grouping_text(v["v3"]["groups"], "ABC")
            row.update(groups_v2=grouping_text(v["v2"]["groups"], "ABC"), groups_v3=got, expected=expected,
                       ok=None if expected == "n/a" else got == expected)
        else:
            row.update(mn_v2=len(target_dataset(v["v2"]["groups"], target)), mn_v3=len(target_dataset(v["v3"]["groups"], target)))
        runs.append(row)
        for t in all_tests:
            kind = "triangle" if "explained" in t else "open"
            tests.append(dict(benchmark=benchmark, seed=seed, method=method, kind=kind, a=t["a"], b=t["b"], c=t["c"],
                              small=t["explained"] if kind == "triangle" else t["unrelated"],
                              decision=t.get("decision"), share_upper=t["share_upper"]))
    return runs, tests


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs, tests = [], []
    for name in EXPECTED:
        df = pd.read_csv(paths.RESULTS_DIR / "synthetic_triads" / "data" / f"{name}.csv")
        for seed in (42, 0, 1, 2, 3, 4):
            r, t = one(name, df, seed, expected=EXPECTED_GROUPS[name])
            runs += r
            tests += t
        print(f"{name} done", flush=True)
    for name, (rel, target) in OLD.items():
        df = pd.read_csv(paths.DATA_DIR / rel)
        for seed in (42, 0, 1):
            r, t = one(name, df, seed, target=target)
            runs += r
            tests += t
        pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
        print(f"{name} done", flush=True)
    pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "tests.csv", index=False)


if __name__ == "__main__":
    main()
