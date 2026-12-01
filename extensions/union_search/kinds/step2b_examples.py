"""
Step 2b on small flats examples: price = rate * size + noise. For each pair (Q, T) we run four tests on the stacked
table with S (0 = Q, 1 = T):
  S~size, S~price                    do the values differ?
  S~price|size, S~size|price         does the rule differ, seen from each end?
"given X" = among rows in the same bucket of X (quantile buckets of X over Q and T together).
Each test: conditional mutual information against 200 shuffles of S within the buckets; p-value reported.
Also reported: the share of rows whose size bucket holds rows of both tables ("shared").

Run with:  python step2b_examples.py
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
N, REPS = 1000, 200


def flats(n, lo, hi, rate=3000, noise=20000, shape=None):
    size = rng.uniform(lo, hi, n) if shape is None else lo + (hi - lo) * rng.beta(*shape, n)
    return pd.DataFrame(dict(size=size, price=rate * size + rng.normal(0, noise, n)))


CASES = {  # name: (Q, T, what it is)
    "same": (flats(N, 40, 120), flats(N, 40, 120), "T1: same flats"),
    "mix": (flats(N, 40, 120), flats(N, 40, 120, shape=(3, 1)), "more large flats, same range"),
    "region, shared": (flats(N, 40, 120), flats(N, 80, 160), "bigger flats, half the range shared"),
    "region, apart": (flats(N, 40, 100), flats(N, 120, 200), "bigger flats, no size shared"),
    "variation, shared": (flats(N, 40, 120), flats(N, 40, 120, rate=3600), "same flats, dearer per m2"),
    "variation, apart": (flats(N, 40, 100), flats(N, 120, 200, rate=3600), "bigger AND dearer per m2, no size shared"),
    "noisier rule": (flats(N, 40, 120), flats(N, 40, 120, noise=60000), "same flats, price less tied to size"),
}


def buckets(x, k):
    return pd.qcut(x, k, labels=False, duplicates="drop")


def cmi(s, b, z):
    """I(S;B|Z) from counts, in bits."""
    t = pd.crosstab([z, b], s).values.astype(float)
    zb = pd.crosstab(z, s)
    total = t.sum()
    out = 0.0
    idx = pd.MultiIndex.from_frame(pd.DataFrame(dict(z=z, b=b))).unique().sort_values()
    for (zi, _), row in zip(idx, t):
        pz = zb.loc[zi].values.astype(float)
        nz, nzb = pz.sum(), row.sum()
        for j in range(2):
            if row[j] > 0:
                out += row[j] / total * np.log2(row[j] * nz / (nzb * pz[j]))
    return out


def test(s, b, z):
    """p-value of S~B|Z (Z=None: S~B), shuffling S within each bucket of Z."""
    z = np.zeros(len(s), dtype=int) if z is None else z
    v = cmi(s, b, z)
    null = []
    for _ in range(REPS):
        sh = s.copy()
        for g in np.unique(z):
            m = z == g
            sh[m] = rng.permutation(sh[m])
        null.append(cmi(sh, b, z))
    return (1 + sum(n >= v for n in null)) / (REPS + 1)


def run(k):
    rows = []
    for name, (q, t, what) in CASES.items():
        u = pd.concat([q, t], ignore_index=True)
        s = np.r_[np.zeros(len(q), int), np.ones(len(t), int)]
        size, price = buckets(u["size"], k).values, buckets(u["price"], k).values
        both = pd.crosstab(size, s).min(axis=1) > 0
        rows.append(dict(case=name, what=what,
                         **{"S~size": test(s, size, None), "S~price": test(s, price, None),
                            "S~price|size": test(s, price, size), "S~size|price": test(s, size, price)},
                         shared=round(float(both.loc[size].mean()), 2)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for k in (10, 4):
        print(f"\n=== {k} buckets per column; p-values (below 0.05 = linked)\n")
        print(run(k).round(3).to_string(index=False))
