"""
Fixed vs sequential V2/V3 tests on the same V1 graphs.

  fixed       explorations/v3_split.py: every test on one fixed sample of 2^20 fresh pairs
  sequential  explorations/sequential_split.py: each test takes LIMA's stream of pairs (LIMA's
              own pairs first) until its decision is certain, up to 26.2 million pairs
  seq-give-up the sequential test with the early give-up rule (sequential_split.GIVE_UP_FROM)
  seq-fresh   the sequential test on an independent stream, to see whether reusing LIMA's pairs
              matters (without giving up)

Per run: V2 splits, V3 separations, groups (synthetic: against the expected ones) or the target's
MN dataset (old benchmarks), number of tests, undecided tests, pairs drawn, pairs per test, time.
Per test: the fixed and the sequential decision side by side.

Synthetic: seeds 42, 0-4. Old benchmarks: diamonds, bank, house_sales, bank_mn, seeds 42, 0, 1.

Run with:  python explorations/sequential_experiment.py [--part A B]
Writes results/sequential/{runs.csv, tests.csv}
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from diada import paths
from diada.core.dataset_builder import build_soundness_graph

sys.path.insert(0, str(Path(__file__).parent))
import sequential_split  # noqa: E402
import v3_split  # noqa: E402
from synthetic_triads import EXPECTED  # noqa: E402
from v1_experiment import EXPECTED_GROUPS, OLD  # noqa: E402
from v1_two_sided import run  # noqa: E402
from v2_split import N_PAIRS, target_dataset  # noqa: E402
from v3_split_experiment import grouping_text  # noqa: E402

OUT = paths.RESULTS_DIR / "sequential"
SYNTH_SEEDS, OLD_SEEDS = (42, 0, 1, 2, 3, 4), (42, 0, 1)


def key(t: dict) -> tuple:
    return ("triangle" if "explained" in t else "open", t["b"]) + tuple(sorted((t["a"], t["c"])))


def compare(benchmark: str, df: pd.DataFrame, seed: int, target, expected=None):
    r = run(df, two_sided=True, seed=seed)
    g = build_soundness_graph(r["soundness"], threshold=4)
    runs, per_test = [], {}
    for method in ("fixed", "sequential", "seq-give-up", "seq-fresh"):
        start = time.perf_counter()
        if method == "fixed":
            v = v3_split.run_v2_v3(r["lima"], g)
            drawn = N_PAIRS
        else:
            v = sequential_split.run_v2_v3(r["lima"], g, fresh=method == "seq-fresh", give_up=method == "seq-give-up")
            drawn = v["v3"]["pairs_drawn"]
        seconds = time.perf_counter() - start
        tests = v["v3"]["tests"] + v["v3"]["open_tests"]
        for t in tests:
            d = t.get("decision") or ("small" if t.get("explained", t.get("unrelated")) else "keep")
            per_test.setdefault(key(t), {})[method] = d
            if method == "sequential":
                per_test[key(t)]["pairs"] = t["pairs"]
                per_test[key(t)]["share_upper"] = t["share_upper"]
                per_test[key(t)]["share_lower"] = t["share_lower"]
            if method == "seq-give-up":
                per_test[key(t)]["give_up_pairs"] = t["pairs"]
                per_test[key(t)]["gave_up"] = t["gave_up"]
            if method == "fixed":
                per_test[key(t)]["fixed_share_upper"] = t["share_upper"]
        pairs = [t["pairs"] for t in tests] if method != "fixed" else [N_PAIRS] * len(tests)
        row = dict(benchmark=benchmark, seed=seed, method=method, edges=g.number_of_edges(),
                   triangle_tests=len(v["v3"]["tests"]), open_tests=len(v["v3"]["open_tests"]),
                   undecided=sum(t.get("decision") == "unsure" for t in tests), gave_up=sum(bool(t.get("gave_up")) for t in tests),
                   v2_splits=" ".join(sorted(f"{t['a']}-{t['c']}" for t in v["v3"]["splits"])),
                   v3_separated=" ".join(sorted(f"{t['a']}-{t['c']}" for t in v["v3"]["separated"])),
                   pairs_drawn=drawn, median_pairs_per_test=int(np.median(pairs)) if pairs else 0,
                   max_pairs_per_test=max(pairs, default=0), seconds=round(seconds, 2))
        if expected is not None:
            got = grouping_text(v["v3"]["groups"], "ABC")
            row.update(groups_v2=grouping_text(v["v2"]["groups"], "ABC"), groups_v3=got, expected=expected,
                       ok=None if expected == "n/a" else got == expected)
        else:
            row.update(mn_v2=len(target_dataset(v["v2"]["groups"], target)), mn_v3=len(target_dataset(v["v3"]["groups"], target)),
                       groups_v3=len(v["v3"]["groups"]))
        runs.append(row)
    tests = [dict(benchmark=benchmark, seed=seed, kind=k[0], test=f"{k[2]}-{k[3]} | {k[1]}", **d) for k, d in per_test.items()]
    return runs, tests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", nargs="+", default=["A", "B"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs, tests = [], []
    if "A" in args.part:
        for name in EXPECTED:
            df = pd.read_csv(paths.RESULTS_DIR / "synthetic_triads" / "data" / f"{name}.csv")
            for seed in SYNTH_SEEDS:
                r, t = compare(name, df, seed, None, EXPECTED_GROUPS[name])
                runs += r
                tests += t
            print(f"A: {name} done", flush=True)
    if "B" in args.part:
        for name, (rel, target) in OLD.items():
            df = pd.read_csv(paths.DATA_DIR / rel)
            for seed in OLD_SEEDS:
                r, t = compare(name, df, seed, target)
                runs += r
                tests += t
                pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
                print(f"B: {name} seed {seed} done", flush=True)
    pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "tests.csv", index=False)


if __name__ == "__main__":
    main()
