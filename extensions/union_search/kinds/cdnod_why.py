"""
Why CD-NOD answers same on a relation change that keeps the values: PC drops the edge between S and y the first time they test as
independent, which happens with no condition, so the test given x never runs. Also ours on the same 500 rows the kernel test had.
Run with:  python cdnod_why.py <data_dir> <out_csv>
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

import others
from cdnod_tests import EXT, HARD, prepare
from generate import edges

sys.path.append(str(EXT / "pydeps"))
sys.modules.setdefault("momentchi2", types.SimpleNamespace(hbe=None, lpb4=None, sw=None, wf=None))
from causallearn.utils.cit import CIT


def main(data, out_csv):
    rows = []
    for table in ("students", "jannis", "drive_diagnosis"):
        d = Path(data) / f"{table}_0"
        meta = json.load(open(d / "meta.json"))
        x, y = meta["x"], meta["y"]
        for name in HARD:
            q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            for test, n in (("gsq", 10 ** 6), ("kci", 500)):
                v, s, keep = prepare(q, t, test, n)
                c = CIT(np.hstack([v, s]), test)
                iy, ix, si = keep.index(y), keep.index(x), len(keep)
                rows.append(dict(table=table, candidate=name, truth=meta["candidates"][name], test=test, rows=len(v), p_alone=c(si, iy, []), p_given_x=c(si, iy, [ix])))
            a, b = q.sample(min(250, len(q)), random_state=0), t.sample(min(250, len(t)), random_state=0)
            res = others.m_ours(a.reset_index(drop=True), b.reset_index(drop=True), dict(rng=np.random.default_rng(0), y=y, q_edges=lambda z: edges(z)))
            rows.append(dict(table=table, candidate=name, truth=meta["candidates"][name], test="ours_500", rows=len(a) + len(b), answer=res["answer"], columns="+".join(res.get("columns", []))))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(table, name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
