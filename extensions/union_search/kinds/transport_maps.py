"""
The authors' k-sparse and k-cluster maps (Kulinski and Inouye, BaseTransport from their notebooks/utils.py) on our candidates.
They give a description of how points move and no verdict, so this only prints what a person would read.

Run in union_ext:  python transport_maps.py <data_dir> <out_csv> [tables] [rows]
PercentExplained = 100 * (1 - W2(T(X), Y) / W2(X, Y)). Columns are standardised on both tables together, as the distances need.
The k-sparse active set is the k columns with the largest difference of means, as in their Algorithm 1.
"""

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import ot
import pandas as pd

sys.modules.setdefault("torch", types.SimpleNamespace(Tensor=type("Tensor", (), {})))  # only a type check in their utils
sys.path.insert(0, str(Path(__file__).parent.parent / "external" / "explaining-distribution-shifts" / "notebooks"))
from utils import BaseTransport, W2_dist

CANDS = ["T1", "T2", "T3_level", "T3_flip", "T4_blend", "T5"]


def explained(z, x_y, y):
    return 100 * (1 - W2_dist(z, y) / x_y) if x_y > 0 else 0.0


def describe(q, t, n, seed=0):
    u = pd.concat([q, t], ignore_index=True)
    code = pd.DataFrame({c: (u[c] if pd.api.types.is_numeric_dtype(u[c]) else pd.factorize(u[c])[0]) for c in u.columns}).astype(float).fillna(0)
    sd = code.std().replace(0, 1)
    cols = list(code.columns)
    a, b = (code.iloc[: len(q)] / sd).sample(min(n, len(q)), random_state=seed).values, (code.iloc[len(q):] / sd).sample(min(n, len(t)), random_state=seed).values
    tr = BaseTransport(a, b, rng=seed)
    z = tr.forward(a)
    base = W2_dist(a, b)
    moved = z - a
    order = np.argsort(np.abs(a.mean(0) - b.mean(0)))[::-1]
    biggest = np.argsort((moved ** 2).mean(0))[::-1]
    out = dict(w2=round(base, 3), full=round(explained(z, base, b), 1))
    out["sparse"] = {k: round(explained(tr.feature_forward(a, list(order[:k]), unconstrained_Z=z), base, b), 1) for k in (1, 2, 3)}
    out["active"] = [cols[j] for j in order[:3]]
    out["top"] = [(cols[j], round(float(moved[:, j].mean() * sd.iloc[j]), 2), round(float((moved[:, j] ** 2).mean() / max((moved ** 2).mean(0).sum(), 1e-12)), 2)) for j in biggest[:3]]
    zc, labels = tr.cluster_forward(a, 3, unconstrained_Z=z, return_labels=True)
    out["cluster_explained"] = round(explained(zc, base, b), 1)
    out["clusters"] = [dict(share=round(float((labels == c).mean()), 2), move={cols[j]: round(float(moved[labels == c, j].mean() * sd.iloc[j]), 2) for j in np.argsort(np.abs(moved[labels == c].mean(0)))[::-1][:2]}) for c in np.unique(labels)]
    return out, cols


def main(data, out_csv, tables, n):
    rows = []
    for table in tables:
        d = Path(data) / f"{table}_0"
        meta = json.load(open(d / "meta.json"))
        for name in CANDS:
            t0 = time.time()
            res, _ = describe(pd.read_csv(d / "q.csv"), pd.read_csv(d / f"{name}.csv"), n)
            rows.append(dict(table=table, candidate=name, truth=meta["candidates"][name], x=meta["x"], y=meta["y"], seconds=round(time.time() - t0, 1), **{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in res.items()}))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(table, name, res, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else ["students", "jannis"], int(sys.argv[4]) if len(sys.argv) > 4 else 1000)
