"""
Step 2 ablation, choice of test: which dependencies each test finds on networks whose structure is known (bnlearn),
DIADA's test (the step 2 G-test of MI <= delta, as information.py runs it on a wide table) against the families of
explorations/e3_known.py (plain G-test, MI and Cramer's V thresholds, Pearson / Spearman, correlation sketches,
CORDS, approximate FDs, PC-stable, Chow-Liu). The old LIMA variants of e3_known ("DIADA default" ...) are not run.

    python resubmission/tests_known.py run [--networks asia alarm ecoli70 ...] [--rows 2000 20000 200000] [--methods ...]
    python resubmission/tests_known.py tables          table 1: links and errors per method; table 2: which pairs

  DIADA          diada.lake.information.table_pairs: codes as step 2 (10 buckets, top 19 values), sequential test,
                 delta 0.005, alpha 0.01 over the pairs, at most 128,000 rows read; score = MI of the link
  DIADA delta 0  the same test with delta = 0 (any dependence, sequential)
  DIADA all rows one look at every row (no growing batches, no row cap), delta 0.005
Data: data/benchmarks/bnlearn (BIF networks + pairs.csv truths in results/ground_truth/bnlearn) and
data/benchmarks/bnlearn_gaussian/networks.pkl (not in git: copy data/ to the other machine).
Writes OUT/tests/runs.csv (one row per network, rows, method: links, false-link rate, precision / recall, seconds) and
OUT/tests/pairs/<network>_<rows>.parquet (every pair: truths, each method's link and score).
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
from resub_common import OUT, REPO  # noqa: E402

sys.path.insert(0, str(REPO / "explorations"))
sys.path.insert(0, str(REPO / "explorations" / "augbench"))
import e3_known as E  # noqa: E402

from diada.lake import Settings  # noqa: E402
from diada.lake.information import table_pairs, warm_up  # noqa: E402

D = OUT / "tests"
NEW = {"DIADA": Settings(), "DIADA delta 0": Settings(delta=0.0), "DIADA all rows": Settings(max_rows=None, sequential=False),
       # the sampling ablation (sampling.py): fixed samples, one look; the threshold rule; the sequential test uncapped
       "DIADA 1000 rows": Settings(sample=1000, sequential=False), "DIADA 5000 rows": Settings(sample=5000, sequential=False),
       "DIADA 20000 rows": Settings(sample=20000, sequential=False), "DIADA 1% rows": Settings(sample=0.01, sequential=False),
       "DIADA 10% rows": Settings(sample=0.1, sequential=False), "DIADA threshold": Settings(max_rows=None, decision="threshold"),
       "DIADA sequential uncapped": Settings(max_rows=None)}
DEFAULT_NEW = ["DIADA", "DIADA delta 0", "DIADA all rows"]
OTHERS = ["G-test", "MI >= 0.01", "MI >= 0.05", "Cramer's V >= 0.1", "Pearson", "Spearman", "correlation sketch",
          "CORDS", "AFD 5%", "AFD 10%", "PC-stable", "Chow-Liu"]
METHODS = DEFAULT_NEW + OTHERS


def run_case(name, rows, methods):
    E.OUT = D  # e3_known writes its pairs file here
    old = [m for m in methods if m not in NEW]
    base = E.run_case(name, rows, old) if old else pd.DataFrame()
    pf = D / "pairs" / f"{name}_{rows}.parquet"
    if old:
        pairs = pd.read_parquet(pf)
    else:
        _, pairs = E.load_case(name, rows)
    df, _ = E.load_case(name, rows)
    out = []
    for m in [m for m in methods if m in NEW]:
        t = time.perf_counter()
        links = table_pairs(df, NEW[m], categorical=[c for c in df.columns if not E.numeric(df, c)])
        sec = time.perf_counter() - t
        found = {frozenset((a, b)): v for a, b, v in zip(links.a, links.b, links.mi)}
        keys = [frozenset((a, b)) for a, b in zip(pairs.a, pairs.b)]
        pairs[f"{m}|link"] = [k in found for k in keys]
        pairs[f"{m}|score"] = [found.get(k, 0.0) for k in keys]
        out.append(dict(network=name, family=E.family(name), rows=rows, method=m, seconds=sec, timeout=False,
                        **E.metrics(pairs, m)))
        print(f"[{name} {rows}] {m}: {len(links)} links, {sec:.1f} s", flush=True)
    pf.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(pf, index=False)
    return pd.concat([base, pd.DataFrame(out)], ignore_index=True)


def cmd_run(networks, rows_list, methods):
    D.mkdir(parents=True, exist_ok=True)
    E.warm_up() if any(m.startswith("DIADA default") for m in methods) else None
    warm_up()
    toy = pd.DataFrame({"a": np.arange(300) % 5, "b": np.arange(300) % 3})
    for m in [m for m in methods if m in NEW]:  # critical values once per setting, as a lake build computes them once
        table_pairs(toy, NEW[m])               # (uncapped settings depend on the rows: computed in their timed run)
    path = D / "runs.csv"
    for name in networks:
        for rows in rows_list:
            if name in E.DISCRETE[6:] and rows != 20000:
                continue
            r = run_case(name, rows, methods)
            if path.exists():
                old = pd.read_csv(path)
                old = old[~((old.network == name) & (old.rows == rows) & old.method.isin(r.method))]
                r = pd.concat([old, r], ignore_index=True)
            r.to_csv(path, index=False)


def cmd_tables():
    """table 1: per method and family, mean links, false-link rate, dependence precision / recall, strong recall,
    seconds. Table 2: per kind of pair (independent, dependent not adjacent, adjacent weak, adjacent strong), the share
    each method links, over every case"""
    r = pd.read_csv(D / "runs.csv")
    t1 = r.groupby(["family", "method"])[["links", "false_rate", "dep_precision", "dep_recall", "strong_recall", "seconds"]].mean()
    print(t1.round(3).to_string())
    rows = []
    for f in sorted((D / "pairs").glob("*.parquet")):
        p = pd.read_parquet(f)
        kind = np.where(~p.dependent, "independent", np.where(~p.adjacent, "dependent, not adjacent",
                                                                   np.where(p.strong, "adjacent, strong", "adjacent, weak")))
        for c in [c for c in p.columns if c.endswith("|link")]:
            for k in np.unique(kind):
                rows.append(dict(case=f.stem, method=c[:-5], kind=k, found=float(p[c][kind == k].mean())))
    t2 = pd.DataFrame(rows).groupby(["method", "kind"]).found.mean().unstack()
    print(t2.round(3).to_string())
    t1.to_csv(D / "table_links.csv")
    t2.to_csv(D / "table_which.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "tables"])
    ap.add_argument("--networks", nargs="*", default=E.NETWORKS)
    ap.add_argument("--rows", nargs="*", type=int, default=E.ROWS)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    a = ap.parse_args()
    cmd_run(a.networks, a.rows, a.methods) if a.cmd == "run" else cmd_tables()


if __name__ == "__main__":
    main()
