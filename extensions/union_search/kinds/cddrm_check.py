"""
Is cddrm.py a fair version of the paper? Its Table 2 and section 4.1.2 on STAGGER: 500 rows from each of two modes, 100 repeats.
Published detection: modes 1-2 1.00, 1-3 0.73, 2-3 1.00. Published type accuracy: 94%, 86%, 100%. Also the edge threshold, on our hold-out tables.

Run with:  python cddrm_check.py stagger <out_csv>
           python cddrm_check.py threshold <data_dir> <out_csv> <value>
"""
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import cddrm

MODES = {1: lambda s, h, c: (s == 0) & (c == 0), 2: lambda s, h, c: (c == 2) | (h == 0), 3: lambda s, h, c: (s == 1) | (s == 2)}
CAUSES = {1: {"size", "colour"}, 2: {"shape", "colour"}, 3: {"size"}}


def batch(mode, n, rng):
    s, h, c = rng.integers(0, 3, n), rng.integers(0, 3, n), rng.integers(0, 3, n)
    return pd.DataFrame(dict(size=s, shape=h, colour=c, y=MODES[mode](s, h, c).astype(float))).astype(float)


def stagger(out_csv, reps=40):
    rows = []
    base = cddrm.notears
    for thresh, scale in ((0.0, True), (0.0, False)):
        cddrm.notears = partial(base, thresh=thresh)
        for a, b in ((1, 2), (1, 3), (2, 3)):
            hits, right = 0, 0
            for rep in range(reps):
                rng = np.random.default_rng(rep)
                res = cddrm.cddrm(batch(a, 500, rng), batch(b, 500, rng), "y", seed=rep, scale=scale)
                t1, t2 = set(str(res["type1"]).split("+")) - {"", "nan"}, set(str(res["type2"]).split("+")) - {"", "nan"}
                hits += res["drift"]
                right += res["drift"] and t1 == CAUSES[a] - CAUSES[b] and t2 == CAUSES[b] - CAUSES[a]
            rows.append(dict(thresh=thresh, scale=scale, modes=f"{a}-{b}", detected=hits / reps, types_exact=right / reps))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)


def threshold(data, out_csv, value):
    cddrm.notears = partial(cddrm.notears, thresh=value)
    rows = []
    for b in ("drive_diagnosis", "jannis", "mice_protein", "miniboone", "students"):
        d = Path(data) / f"{b}_0"
        meta = json.load(open(d / "meta.json"))
        for name, truth in meta["candidates"].items():
            if truth == "unit":
                continue
            own = d / f"q_{name}.csv"
            q, t = pd.read_csv(own if own.exists() else d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            t0 = time.time()
            res = cddrm.cddrm(q, t, meta["y"])
            rows.append(dict(base=b, candidate=name, truth=truth, y=meta["y"], x=meta["x"], w=meta["w"], thresh=value, seconds=round(time.time() - t0, 2), **res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(b, flush=True)


if __name__ == "__main__":
    stagger(sys.argv[2]) if sys.argv[1] == "stagger" else threshold(sys.argv[2], sys.argv[3], float(sys.argv[4]))
