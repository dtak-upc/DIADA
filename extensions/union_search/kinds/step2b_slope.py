"""
A pair predicate on differences, tried on the no-overlap examples of step2b_apart.py (Q 40-100 m2, T 120-200 m2).

For a pair of flats ordered so that x is the bigger one, the predicate is
    STEEP:  price_x - price_y  >  r * (size_x - size_y)
"the pair's price rises faster than r per m2", with r = Q's typical rate (the median of Q's pairwise slopes, as in
Theil-Sen). Within Q about half the pairs are STEEP by construction. If T follows the same straight line, half of
T's pairs, and half of the pairs made of a Q flat and a T flat, are STEEP too; no shared sizes are needed. The shares
are Betas, compared with LIMA's normDist (|d| >= 2 = they differ).

The predicate builds in an assumption: that the rule is a straight line (the same rate everywhere).

Run with:  python step2b_slope.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from diada.core.LIMA.lima import Beta, norm_dist  # noqa: E402

import step2b_apart as A  # noqa: E402

rng = np.random.default_rng(3)
PAIRS = 25500


def pairs(a, b, same):
    i = rng.integers(0, len(a), PAIRS)
    j = (i + rng.integers(1, len(b), PAIRS)) % len(b) if same else rng.integers(0, len(b), PAIRS)
    return a.iloc[i].reset_index(drop=True), b.iloc[j].reset_index(drop=True)


def steep(x, y, r):
    big = x["size"].values >= y["size"].values
    ds = np.where(big, x["size"] - y["size"], y["size"] - x["size"])
    dp = np.where(big, x["price"] - y["price"], y["price"] - x["price"])
    m = dp > r * ds
    return Beta(1 + int(m.sum()), 1 + len(m) - int(m.sum()))


if __name__ == "__main__":
    rows = []
    for name, (q, t, what) in A.CASES.items():
        x, y = pairs(q, q, True)
        keep = (x["size"] - y["size"]).abs() > 1e-9
        r = float(np.median((x["price"] - y["price"])[keep] / (x["size"] - y["size"])[keep]))
        qq, tt, qt = steep(x, y, r), steep(*pairs(t, t, True), r), steep(*pairs(q, t, False), r)
        share = lambda e: round(e.a / (e.a + e.b), 2)
        rows.append(dict(case=name, T=what, **{"Q's rate": round(r), "steep Q-Q": share(qq), "steep T-T": share(tt),
                                               "d T-T": round(norm_dist(tt, qq), 1), "steep Q-T": share(qt),
                                               "d Q-T": round(norm_dist(qt, qq), 1)}))
    pd.set_option("display.width", 220)
    print("\nShare of pairs whose price rises faster than Q's rate; d = LIMA normDist against Q-Q (|d| >= 2 = differ)\n")
    print(pd.DataFrame(rows).to_string(index=False))
