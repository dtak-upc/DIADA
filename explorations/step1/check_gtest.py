"""information._gtest against diada_st's DIADA-G on the same codes (no missing values), same alpha"""
import sys, numpy as np, pandas as pd, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import information as I, diada_st as D
rng = np.random.default_rng(3); xl = np.arange(I.MAX_ROWS + 2, dtype=float); xl[1:] *= np.log(xl[1:]); crit = I.Critical()
for n in (800, 3000, 20000, 100000):
    z = rng.normal(size=(n, 6)); X = np.array([z[:, i % 6] * rng.uniform(0, .6) + rng.normal(size=n) for i in range(40)]); k0 = rng.integers(2, 11, 40)
    C = np.array([np.searchsorted(np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]), x) for x, k in zip(X, k0)]) + 1
    d = pd.DataFrame(C.T, columns=[f"c{i}" for i in range(40)]); P = D.prepare(d, set(d.columns), {c: d[c].to_numpy() for c in d}); pairs = 780; lk = I.looks_for(n)
    a = I.ALPHA / (2.0 ** 10 * len(lk)); r = D.graph(P, "G", I.DELTA, True, 2, alpha=a).pairs
    S = np.zeros((40, 40), np.float32); nr = np.zeros(40, np.int64); h, l = crit.get(pairs, len(lk))
    I._gtest(np.ascontiguousarray((P.C + 1).T.astype(np.int8)), P.k.astype(np.int64), lk, xl, crit.grid, h, l, S, nr, 40)
    u = np.triu_indices(40, 1); mine = S[u] > 0; ref = r.link.to_numpy()
    print(n, "links ref", ref.sum(), "mine", mine.sum(), "different", (mine != ref).sum(), "max MI diff", np.abs(S[u] - r.effect)[mine & ref].max() if (mine & ref).any() else 0, "rows read ref", r.rows.sum(), "mine", nr.sum())
