"""
Rabel et al.'s distinction on tables: a link that appears or vanishes because of the values a table holds, against a real change of mechanism.
Their example: y depends on x only above 0 (a hinge). Q holds one part of x, T another. All tables have 3 unrelated columns as well.

Answer wanted on the same mechanism: region, or not comparable when there is no overlap. On a changed mechanism: a relation kind.
Other methods are run for reference, read as in others.py. 5 seeds.

Run with:  python support_tests.py <out_csv>
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

import others
import webb_measures as W
from dci_tests import answer, run_dci
from generate import edges

N = 3000
HINGE = lambda x, z, e: 1.5 * np.clip(x, 0, None) + 0.3 * e
FLAT = lambda x, z, e: 0.3 * e
RISE = lambda x, z, e: 1.5 * x + 0.3 * e
GATE = lambda x, z, e: 1.5 * x * z + 0.3 * e


def make(rng, f, lo, hi, gate=0.5):
    x = rng.uniform(lo, hi, N)
    z = (rng.random(N) < gate).astype(float)
    return pd.DataFrame(dict(x=x, y=f(x, z, rng.normal(size=N)), z=z, u1=rng.normal(size=N), u2=rng.normal(size=N), u3=rng.normal(size=N)))


CASES = {  # name: same mechanism?, Q rule and range, T rule and range
    "hinge, no overlap, link appears": (True, (HINGE, -2, 0, .5), (HINGE, 0, 2, .5)),
    "hinge, no overlap, link vanishes": (True, (HINGE, 0, 2, .5), (HINGE, -2, 0, .5)),
    "hinge, some overlap, link appears": (True, (HINGE, -2, 0.7, .5), (HINGE, -0.7, 2, .5)),
    "hinge, some overlap, link vanishes": (True, (HINGE, -0.7, 2, .5), (HINGE, -2, 0.7, .5)),
    "gate, Q closed, T open": (True, (GATE, -2, 2, 0.0), (GATE, -2, 2, 1.0)),
    "gate, mostly closed, mostly open": (True, (GATE, -2, 2, 0.1), (GATE, -2, 2, 0.9)),
    "changed, same range, link appears": (False, (FLAT, -2, 2, .5), (RISE, -2, 2, .5)),
    "changed, same range, link vanishes": (False, (RISE, -2, 2, .5), (FLAT, -2, 2, .5)),
    "changed, some overlap, link appears": (False, (FLAT, -2, 0.7, .5), (RISE, -0.7, 2, .5)),
    "same table": (True, (HINGE, -2, 2, .5), (HINGE, -2, 2, .5)),
}


def main(out_csv):
    rows = []
    for seed in range(5):
        for k, (name, (same, qs, ts)) in enumerate(CASES.items()):
            rng = np.random.default_rng(100 * seed + k)
            q, t = make(rng, *qs), make(rng, *ts)
            ctx = dict(rng=np.random.default_rng(seed), q_edges=lambda z: edges(z))
            out = dict(ours=lambda: others.m_ours(q, t, ctx)["answer"], cdnod=lambda: others.m_cdnod(q, t, ctx)["answer"],
                       dci=lambda: answer(run_dci(*others.usable(q, t), alpha_ug=0.1), q, t)[0], webb_rule=lambda: W.rule(q, t, np.random.default_rng(seed))[0])
            for m, f in out.items():
                try:
                    res = f()
                except Exception as e:
                    res = "error"
                rows.append(dict(case=name, same_mechanism=same, seed=seed, method=m, answer=res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(seed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
