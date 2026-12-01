"""
Matryoshka's covertype example (examples/covertype/run_example.py) with --sample, run in the Matryoshka
environment, recording what run_example.py does not save: the sampled query keys, the train/test keys
and the plan, so that explorations/compose_once_covertype.py scores DIADA on exactly the same rows.
The calls are run_example.py's: prepare_query_table, train_test_split_by_key(0.2, seed), Augmenter
(defaults, top_k 20, exclude the query table), augment on the whole (sampled) query table.
The index must exist (run_example.py builds it).

Run with (Matryoshka env):  python explorations/compose_once_covertype_mk.py --data <lake> [--sample 50000] [--jobs 2]
Writes results/compose_once/covertype/matryoshka_sample<N>.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl

import matryoshka as mk

OUT = Path(__file__).parent.parent / "results" / "compose_once" / "covertype"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=50000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hops", type=int, default=1, help="Matryoshka's n_hops (run_example.py: 1)")
    a = ap.parse_args()
    index = mk.LakeIndex("covertype")
    st = index.stats()
    print(f"index {st.rows:,} rows over {st.tables_indexed} tables, {st.total_size}", flush=True)
    raw = pl.read_csv(Path(a.data) / "table_0_0.csv")
    raw = raw.sample(n=min(a.sample, raw.height), seed=a.seed)
    query = mk.prepare_query_table(raw, key="Key_0_0", target="class", task="classification")
    train, test = mk.train_test_split_by_key(query, test_fraction=0.2, seed=a.seed)
    aug = mk.Augmenter(index, task="classification", top_k=20, n_jobs=a.jobs, exclude_tables=["table_0_0.csv"],
                       params={"n_hops": a.hops})
    t = time.perf_counter()
    res = aug.augment(query, key="Key_0_0", target="class", debug=True)
    sec = time.perf_counter() - t
    plan = [str(p) for p in res.plan]
    print(f"{len(plan)} features selected in {sec:.0f} s (runtime_seconds {res.runtime_seconds:.0f})", flush=True)
    for p in plan:
        print("   ", p, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (f"matryoshka_sample{a.sample}" + ("" if a.hops == 1 else f"_hops{a.hops}") + ".json")).write_text(json.dumps(dict(
        sample=a.sample, jobs=a.jobs, seconds=sec, plan=plan, index_rows=st.rows, index_tables=st.tables_indexed,
        train_keys=train["Key_0_0"].to_list(), test_keys=test["Key_0_0"].to_list()), indent=0))


if __name__ == "__main__":
    main()
