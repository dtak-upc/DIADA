"""
AugBench with the original table reconstructed: every system (DIADA included) starts from the same single table.
Run in the augbench image (resubmission/run.sh), after build_tj.py and the systems' prepare step on the source lake:

    python /diada/resubmission/build_one.py credit steel eyemove bioresponse jannis miniboone covertype

  source   <lake>_tj (explorations/augbench/build_tj.py: every table re-keyed to the query key Key_0_0, one row per
           key), or <lake> itself when all its tables already hold the query key; a lake with neither (school: no
           true joins) is skipped
  lake     /aug/lakes/<lake>_one/<lake>_rest.csv: every source table left-joined to the query's keys on Key_0_0, in
           one table (a column name used by two tables gets the table's name in front)
  query    /aug/q/<lake>_one/: the original lake's query files (raw query, splits.json), unchanged
  spec     <lake>_one in resubmission/augbench_queries.json: the original query's spec
Then: sh explorations/augbench/run_all.sh "credit_one steel_one ..." and bench.py build / eval on the same names.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from resub_common import AUG, REPO  # noqa: E402

SPEC_FILE = HERE / "augbench_queries.json"


def augbench_specs() -> dict:
    m = importlib.util.spec_from_file_location("augbench_common", REPO / "explorations" / "augbench" / "common.py")
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return mod.specs()


def main(lakes):
    S = augbench_specs()
    specs = {q["name"]: q for q in (json.loads(SPEC_FILE.read_text())["queries"] if SPEC_FILE.exists() else [])}
    for lake in lakes:
        s, key = S[lake], S[lake]["key"]
        src = AUG / "lakes" / f"{lake}_tj"
        files = sorted(src.glob("*.csv")) if src.exists() else []
        if not files:
            files = sorted((AUG / "lakes" / lake).glob("*.csv"))
            if not all(key in pd.read_csv(f, nrows=0).columns for f in files):
                print(f"[{lake}] skipped: no {lake}_tj and not every table holds {key} (no true joins)")
                continue
        raw = AUG / "q" / lake / f"raw_{s['query_table']}"
        if not raw.exists():
            sys.exit(f"{raw}: run the systems' prepare step on {lake} first (run_all.sh '{lake}' prepare)")
        q = pd.read_csv(raw, dtype={key: str}, low_memory=False)
        wide = q[[key]].drop_duplicates()
        used = set(q.columns)
        for f in files:
            d = pd.read_csv(f, dtype={key: str}, low_memory=False).drop_duplicates(subset=[key])
            d = d.rename(columns={c: (f"{f.stem}_{c}" if c in used else c) for c in d.columns if c != key})
            used |= set(d.columns)
            wide = wide.merge(d, on=key, how="left")
        name = f"{lake}_one"
        ld, qd = AUG / "lakes" / name, AUG / "q" / name
        for d in (ld, qd):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        wide.to_csv(ld / f"{lake}_rest.csv", index=False)
        for f in (AUG / "q" / lake).iterdir():
            if f.is_file() and not f.name.startswith(("jp_", "tmp_")):
                shutil.copy2(f, qd / f.name)
        specs[name] = {**s, "name": name, "lake": name}
        print(f"[{name}] one table: {len(wide)} rows, {wide.shape[1] - 1} columns from {len(files)} tables", flush=True)
    SPEC_FILE.write_text(json.dumps(dict(description="AugBench-layout lakes for the resubmission's systems runs",
                                         queries=list(specs.values())), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
