"""
The Kitana leave-one-out lake (Matryoshka's benchmarks/paper/kitana_loo_benchmark.json; tables from
github.com/zachary62/Kitana-Experiment), prepared once for joining (run in the augbench image, see run.sh):

  tables     /kitana/tables/<file> (309 NYC open-data tables, every one joins on DBN, the school code)
  ids        t000 ... t308, in the benchmark's order
  key        DBN normalised with Matryoshka's process_key (as every system's join does); rows without a key dropped
  per key    /kitana/agg/<id>.parquet: one row per key, the table's other columns aggregated (numbers: mean, the rest:
             most frequent value), named <id>__<column>; constant and empty columns dropped. A join is then
             many-to-one: a wide table never gains rows
  Freyja     /kitana/freyja_lake/<id>.csv: the table's distinct keys (one column, DBN), for Freyja's profiler
  meta       /kitana/meta.json: per table its file, target, rows, keys, aggregated columns, query status
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/kitana")
KEY = "DBN"
DROPPED = {"disc.csv", "datamart.socrata.data-cityofnewyork-us.t5qg-w9sq"}  # the paper's two corrupted queries


def read(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(path)


def safe(c: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(c)).strip("_")[:60] or "col"


def aggregate(df: pd.DataFrame, tid: str) -> pd.DataFrame:
    """one row per key: numbers averaged, other columns their most frequent value"""
    out = {}
    g = df.groupby(KEY, sort=True)
    keys = pd.Index(sorted(df[KEY].unique()), name=KEY)
    for c in df.columns:
        if c == KEY:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(float)
        if pd.api.types.is_numeric_dtype(s):
            v = df.assign(_v=s).groupby(KEY)["_v"].mean()
        else:
            d = pd.DataFrame({KEY: df[KEY], "_v": s.astype("string")}).dropna()
            if d.empty:
                continue
            cnt = d.groupby([KEY, "_v"]).size().reset_index(name="n").sort_values([KEY, "n"], ascending=[True, False])
            v = cnt.drop_duplicates(KEY).set_index(KEY)["_v"].astype(object)
        v = v.reindex(keys)
        if v.notna().sum() == 0 or v.nunique(dropna=True) <= 1:
            continue
        name = f"{tid}__{safe(c)}"
        while name in out:
            name += "_"
        out[name] = v
    return pd.DataFrame(out, index=keys).reset_index()


def main() -> None:
    sys.path.insert(0, "/mk/src")
    from matryoshka.utils.common import process_key
    bench = json.loads((ROOT / "kitana_loo_benchmark.json").read_text())["tables"]
    (ROOT / "agg").mkdir(exist_ok=True)
    (ROOT / "freyja_lake").mkdir(exist_ok=True)
    meta = []
    t0 = time.perf_counter()
    for i, t in enumerate(bench):
        tid = f"t{i:03d}"
        df = read(ROOT / "tables" / t["file"])
        df = df[df[KEY].notna()].copy()
        df[KEY] = df[KEY].astype(str).map(process_key)
        df = df[df[KEY].astype(bool)]
        agg = aggregate(df, tid)
        agg.to_parquet(ROOT / "agg" / f"{tid}.parquet", index=False)
        pd.DataFrame({KEY: agg[KEY]}).to_csv(ROOT / "freyja_lake" / f"{tid}.csv", index=False)
        target = t.get("target")
        query = bool(target) and not t.get("skip") and t["file"] not in DROPPED
        meta.append(dict(id=tid, file=t["file"], target=target, query=query, rows=len(df), keys=int(agg[KEY].nunique()),
                         agg_columns=agg.shape[1] - 1, target_column=f"{tid}__{safe(target)}" if target else None,
                         features=t.get("features", [])))
        if i % 25 == 0:
            print(f"[{i}/{len(bench)}] {tid} {t['file'][:50]}: {len(df)} rows, {meta[-1]['keys']} keys, "
                  f"{meta[-1]['agg_columns']} columns ({time.perf_counter() - t0:.0f} s)", flush=True)
    (ROOT / "meta.json").write_text(json.dumps(meta, indent=1))
    m = pd.DataFrame(meta)
    print(f"done in {time.perf_counter() - t0:.0f} s: {len(m)} tables, {m['query'].sum()} queries; keys median "
          f"{m['keys'].median():.0f} max {m['keys'].max()}; aggregated columns median {m.agg_columns.median():.0f} "
          f"max {m.agg_columns.max()}", flush=True)


if __name__ == "__main__":
    main()
