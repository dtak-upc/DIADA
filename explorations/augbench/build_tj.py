"""
True-join lakes: every system given the correct joins (run in the augbench image).

In the synthetic AutoFeat lakes the correct join links two key columns of the same name (Key_<hop>_<id>); a table
two hops away is reached through the table that holds both its key and a key nearer the query. <lake>_tj holds one
table per table reachable that way, re-keyed to the query key (Key_0_0) through its path, with every other key
column dropped: the only join left is the correct one, direct, one-to-one. The same idea as Kitana's multi-hop mode
(N-hop chains materialised as single-hop sellers). Every system then runs unchanged on <lake>_tj, discovery
included; the query table, its preparation and the splits are the original lake's.

Run with:  python build_tj.py --lakes credit steel eyemove bioresponse jannis miniboone
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import LAKES, Q, specs  # noqa: E402

SPECS = specs()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", required=True)
    a = ap.parse_args()
    for lake in a.lakes:
        key = SPECS[lake]["key"]
        tables = {f.stem: pd.read_csv(f, dtype=str, low_memory=False) for f in sorted((LAKES / lake).glob("*.csv"))}
        # map[k] = a frame (key, k): the query key for every value of key column k, built breadth-first
        maps = {key: None}
        frontier, done, log = [key], set(), []
        while frontier:
            nxt = []
            for k in frontier:
                for t, d in tables.items():
                    if t in done or k not in d.columns:
                        continue
                    done.add(t)
                    if maps[k] is None:
                        rekeyed = d
                    else:
                        assert d[k].dropna().is_unique and maps[k][k].dropna().is_unique, (lake, t, k)
                        rekeyed = maps[k].merge(d, on=k, how="inner")
                    keys = [c for c in d.columns if c.startswith("Key_")]
                    for c in keys:
                        if c not in maps:
                            maps[c] = rekeyed[[key, c]].dropna()
                            nxt.append(c)
                    out = rekeyed[[key] + [c for c in d.columns if not c.startswith("Key_")]]
                    assert out[key].is_unique, (lake, t)
                    tables[t] = out  # written below
                    log.append(dict(table=t, via=k, rows=len(out), columns=out.shape[1] - 1))
            frontier = nxt
        dst = LAKES / f"{lake}_tj"
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for t in done:
            tables[t].to_csv(dst / f"{t}.csv", index=False)
        qd = Q / f"{lake}_tj"
        if qd.exists():
            shutil.rmtree(qd)
        qd.mkdir(parents=True)
        for f in (Q / lake).iterdir():
            if f.is_file() and not f.name.startswith(("jp_", "tmp_")):
                shutil.copy2(f, qd / f.name)
        (dst.parent.parent / "q" / f"{lake}_tj" / "_tj.json").write_text(json.dumps(log, indent=1))
        print(f"[{lake}_tj] {len(done)}/{len(tables)} tables re-keyed to {key}, "
              f"{sum(r['columns'] for r in log)} feature columns", flush=True)


if __name__ == "__main__":
    main()
