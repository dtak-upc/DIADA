"""
No shared values: Q has flats of 40-100 m2, T of 120-200 m2. The test across tables cannot run (no pair of rows from
different tables shares a size bucket). What can still be compared is how price follows size *inside* each table,
with DIADA's edges computed on Q and on T separately (pairs drawn with LIMA's schedule, buckets equal-width over Q and T
together so both tables use the same widths):

  strength   {size_EQ} -> price_EQ   among pairs in the same size bucket, the share also in the same price bucket
  direction  {size_GT} -> price_GT   among pairs where the first flat is bigger, the share where it is also dearer

Each edge is a Beta; Q's and T's are compared with LIMA's normDist (|d| >= 2 = they differ).

Run with:  python step2b_apart.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from diada.core.LIMA.lima import Beta, norm_dist  # noqa: E402

MIN_GRAD = float(np.float32(1e-6)) * 0.01
rng = np.random.default_rng(2)
N = 1000


def flats(lo, hi, price, noise=20000):
    size = rng.uniform(lo, hi, N)
    return pd.DataFrame(dict(size=size, price=price(size) + rng.normal(0, noise, N)))


line = lambda s: 3000 * s
CASES = {  # name: (Q, T, what T is)
    "region": (flats(40, 100, line), flats(120, 200, line), "same rule: 3,000 per m2"),
    "dearer per m2": (flats(40, 100, line), flats(120, 200, lambda s: 3600 * s), "3,600 per m2"),
    "reversed": (flats(40, 100, line), flats(120, 200, lambda s: 900000 - 3000 * s), "bigger flats are cheaper"),
    "noisier": (flats(40, 100, line), flats(120, 200, line, noise=60000), "price less tied to size"),
    "premium": (flats(40, 100, line), flats(120, 200, lambda s: 3000 * s + 100000), "3,000 per m2 + 100,000 each"),
    "curved, same rule": (flats(40, 100, lambda s: 30 * s * s), flats(120, 200, lambda s: 30 * s * s),
                          "price = 30 * size^2 in both"),
}


def edges(df, size_b, price_b):
    """LIMA's schedule on one table: growing batches until the four predicates are precise enough."""
    rows, total, b = len(df), 0, 0
    cap = 0.0325 * rows * rows
    acc = dict(sE=0, sEpE=0, sG=0, sGpG=0)
    s, p = df["size"].values, df["price"].values
    while total < cap:
        n = 100 * (1 << min(b, 20))
        x = rng.integers(0, rows, n)
        y = (x + rng.integers(1, rows, n)) % rows
        se, pe, sg, pg = size_b[x] == size_b[y], price_b[x] == price_b[y], s[x] > s[y], p[x] > p[y]
        acc["sE"] += int(se.sum()); acc["sEpE"] += int((se & pe).sum())
        acc["sG"] += int(sg.sum()); acc["sGpG"] += int((sg & pg).sum())
        total, b = total + n, b + 1
        if all(Beta(1 + c, 1 + total - c).grad <= MIN_GRAD for c in (acc["sE"], acc["sG"])):
            break
    return (Beta(1 + acc["sEpE"], 1 + acc["sE"] - acc["sEpE"]), Beta(1 + acc["sGpG"], 1 + acc["sG"] - acc["sGpG"]), total)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for k in (10, 30):
        rows = []
        for name, (q, t, what) in CASES.items():
            u = pd.concat([q, t], ignore_index=True)
            sb, pb = pd.cut(u["size"], k, labels=False).values, pd.cut(u["price"], k, labels=False).values
            (qs, qd, nq), (ts, td, nt) = edges(q, sb[:N], pb[:N]), edges(t, sb[N:], pb[N:])
            share = lambda e: round(e.a / (e.a + e.b), 2)
            rows.append(dict(case=name, T=what, **{"strength Q": share(qs), "strength T": share(ts), "d strength": round(norm_dist(qs, ts), 1),
                                                   "direction Q": share(qd), "direction T": share(td), "d direction": round(norm_dist(qd, td), 1),
                                                   "pairs Q/T": f"{nq}/{nt}"}))
        print(f"\n=== {k} equal-width buckets; shares within each table, d = LIMA normDist Q vs T (|d| >= 2 = differ)\n")
        print(pd.DataFrame(rows).to_string(index=False))
