"""
Step 2b with DIADA's framework instead of the bucket test of step2b_examples.py, on the same flats examples.

Q and T are stacked with S (0 = Q, 1 = T). Columns are cut into equal-width buckets as DIADA does (pd.cut on Q and T
together). Pairs of rows are drawn as LIMA draws them: batches of 100 * 2^b pairs, until every predicate's Beta is
precise enough (grad <= approx * 0.01, approx = 1e-6, DIADA's) or until 0.0325 * rows^2 pairs. This is the
"natural threshold on the amount of data": the number of pairs depends on how precise the estimates must be, not on
the size of the tables. One simplification: all patterns are counted on one common pool of pairs (LIMA keeps a pool
per root predicate).

Predicates on a pair: size_EQ (same size bucket), price_EQ, S_NE (the two rows come from different tables).
Edges, as in LIMA (Beta of the share of S_NE among the pairs that match the pattern):
  E0   = {}               -> S_NE
  Es   = {size_EQ}        -> S_NE
  Ep   = {price_EQ}       -> S_NE
  Esp  = {size_EQ, price_EQ} -> S_NE
Tests, each LIMA's normDist(lower, upper); "linked" if >= 2 (LIMA's explore threshold):
  S~size        normDist(E0, Es)     pairs of the same size are from different tables less often than pairs overall
  S~price       normDist(E0, Ep)
  price|size    normDist(Es, Esp)    among pairs of the same size, also sharing the price lowers that share
  size|price    normDist(Ep, Esp)
Variation = LIMA's judge on the edge Esp: every comparison >= 2, i.e. both directions.
Support = pairs from different tables that share the size bucket ({size_EQ, S_NE}), and the price bucket.

Run with:  python step2b_diada.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from diada.core.LIMA.lima import Beta, norm_dist  # noqa: E402

import step2b_examples as B  # noqa: E402

MIN_GRAD = float(np.float32(1e-6)) * 0.01
rng = np.random.default_rng(1)


def cases(n):
    f = B.flats
    return {
        "same": (f(n, 40, 120), f(n, 40, 120)),
        "mix": (f(n, 40, 120), f(n, 40, 120, shape=(3, 1))),
        "region, shared": (f(n, 40, 120), f(n, 80, 160)),
        "region, apart": (f(n, 40, 100), f(n, 120, 200)),
        "variation, shared": (f(n, 40, 120), f(n, 40, 120, rate=3600)),
        "variation, apart": (f(n, 40, 100), f(n, 120, 200, rate=3600)),
        "noisier rule": (f(n, 40, 120), f(n, 40, 120, noise=60000)),
        "tiny variation (1%)": (f(n, 40, 120), f(n, 40, 120, rate=3030)),
    }


def sample_pairs(rows, preds):
    """LIMA's schedule: growing batches while any predicate's Beta is still imprecise, up to 0.0325 * rows^2."""
    cap, total, xs, ys, b = 0.0325 * rows * rows, 0, [], [], 0
    counts = {k: 0 for k in preds}
    while total < cap:
        n = 100 * (1 << min(b, 20))
        x = rng.integers(0, rows, n)
        y = (x + rng.integers(1, rows, n)) % rows  # y != x
        xs.append(x), ys.append(y)
        total, b = total + n, b + 1
        for k, v in preds.items():
            counts[k] += int((v[x] == v[y]).sum()) if k != "S_NE" else int((v[x] != v[y]).sum())
        if all(Beta(1 + c, 1 + total - c).grad <= MIN_GRAD for c in counts.values()):
            break
    return np.concatenate(xs), np.concatenate(ys)


def diada_tests(q, t, k):
    u = pd.concat([q, t], ignore_index=True)
    s = np.r_[np.zeros(len(q), int), np.ones(len(t), int)]
    size = pd.cut(u["size"], k, labels=False).values
    price = pd.cut(u["price"], k, labels=False).values
    x, y = sample_pairs(len(u), dict(size_EQ=size, price_EQ=price, S_NE=s))
    se, pe, sn = size[x] == size[y], price[x] == price[y], s[x] != s[y]

    def edge(m):
        return Beta(1 + int((m & sn).sum()), 1 + int(m.sum()) - int((m & sn).sum()))

    e0, es, ep, esp = edge(np.ones(len(x), bool)), edge(se), edge(pe), edge(se & pe)
    return {"pairs": len(x), "S~size": norm_dist(e0, es), "S~price": norm_dist(e0, ep),
            "price|size": norm_dist(es, esp), "size|price": norm_dist(ep, esp),
            "support size": int((se & sn).sum()), "support price": int((pe & sn).sum())}


def verdict(r):
    if min(r["price|size"], r["size|price"]) >= 2:
        return "variation"
    if r["support size"] == 0 or r["support price"] == 0:  # a direction with no pairs to compare was not tested
        return "rule not tested"
    return "same rule, values differ" if max(r["S~size"], r["S~price"]) >= 2 else "same rule, same values"


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for n in (1000, 20000):
        for k in (10, 30):
            rows = []
            for name, (q, t) in cases(n).items():
                r = diada_tests(q, t, k)
                rows.append(dict(case=name, **{c: (round(v, 1) if isinstance(v, float) else v) for c, v in r.items()}, verdict=verdict(r)))
            print(f"\n=== {n} rows per table, {k} equal-width buckets; normDist (>= 2 = linked)\n")
            print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== for contrast, the bucket test (all rows, 100 shuffles) at 20,000 rows, 10 quantile buckets; p-values")
    B.REPS = 100
    for name in ("same", "tiny variation (1%)"):
        q, t = cases(20000)[name]
        u = pd.concat([q, t], ignore_index=True)
        s = np.r_[np.zeros(len(q), int), np.ones(len(t), int)]
        a, b = B.buckets(u["size"], 10).values, B.buckets(u["price"], 10).values
        print(f"{name:22s} price|size p = {B.test(s, b, a):.3f}   size|price p = {B.test(s, a, b):.3f}")
