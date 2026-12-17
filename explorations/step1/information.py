"""
Step 2 (compute information): join every base table's chosen tables into its wide table, G-test on every pair of its
columns, one merged graph per discovery variant.

    python information.py <lake dir> <step1 dir> <variant: containment_key ...>[_base] [max wide tables, for a trial]

  _base    test only the pairs with a column of the base table; two added columns are tested where one of them is the base

  join     left join on the discovered column pair; the added table first reduced to one row per value of its join column
           (numbers: mean, the rest: most frequent value), so a wide table never gains rows
  codes    DIADA's labels: numbers in 10 buckets (equal width, or quantiles when |kurtosis| > 2), whole numbers of at
           most 30 values as categories; categories keep their 19 most frequent values, the rest are one value
  test     diada_st's DIADA-G on pairs (no triples): rows read in one random order in growing batches (1,000, then
           doubling); after each batch link if MI <= DELTA is ruled out (alpha = 0.01 / (pairs x batches)), no link if
           MI >= DELTA is ruled out (0.05 / batches), else read on; no early decision under 5 rows per cell; undecided
           after the last row: no link. Differences: a row where either value is missing is not counted for that pair (a
           missing value is no evidence); at most MAX_ROWS rows are read (reading on only settles pairs at almost
           exactly DELTA); pairs in alpha rounded up to a power of two, so critical values are shared between tables
  merge    nodes = the lake's columns; a pair linked in any wide table is linked; strength = the largest MI
Writes graph_<variant>.npz (strength, number of wide tables with the link, base of the strongest), links_<variant>.parquet
(every link of the 256 possible targets, per wide table), wide_<variant>.csv (per wide table: size, pairs, links, seconds).
"""
import json, sys, time, pathlib
import numpy as np, pandas as pd
from numba import njit, prange
from scipy.stats import ncx2, kurtosis
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from discover import norm

DELTA, ALPHA, BETA, FIRST, MIN_CELL, BUCKETS, TOP, MAX_ROWS, SEED = 0.005, 0.01, 0.05, 1000, 5, 10, 20, 128_000, 0
K = TOP + 1  # codes 1..TOP, 0 = missing


class Table:
    """one lake table, compact: numbers as float32, the rest as integer codes"""
    def __init__(self, path, join_columns):
        d = pd.read_csv(path, low_memory=False); d = d.loc[:, d.notna().any()]
        self.cols, self.n = list(d.columns), len(d); self.num = np.zeros(len(self.cols), bool); self.v = []; self.key = {}
        for i, c in enumerate(d.columns):
            s = d[c]
            if pd.api.types.is_numeric_dtype(s):
                self.num[i] = True; x = s.to_numpy(np.float64, na_value=np.nan).copy(); x[~np.isfinite(x)] = np.nan; self.v.append(x.astype(np.float32))
            else:
                self.v.append(pd.factorize(s.astype(str).where(s.notna()))[0].astype(np.int32))
            if c in join_columns:
                g, u = pd.factorize(norm(s)); r = np.full(len(d), -1, np.int32); r[s.notna().to_numpy()] = g
                self.key[c] = (r, pd.Index(u))
        self.agg = {}

    def per_key(self, c):
        """the table's other columns, one row per value of column c"""
        if c in self.agg: return self.agg[c]
        g, u = self.key[c]; m = len(u); out = []; keep = []
        unique = np.bincount(g[g >= 0], minlength=m).max() == 1
        if unique: pos = np.empty(m, np.int64); pos[g[g >= 0]] = np.flatnonzero(g >= 0)
        for i, x in enumerate(self.v):
            if self.cols[i] == c: continue
            if unique: y = x[pos]
            elif self.num[i]:
                o = (g >= 0) & np.isfinite(x); n = np.bincount(g[o], minlength=m)
                with np.errstate(all="ignore"): y = (np.bincount(g[o], x[o].astype(np.float64), m) / n).astype(np.float32)
            else:
                o = (g >= 0) & (x >= 0); q = x.max() + 1; y = np.full(m, -1, np.int32)
                w, n = np.unique(g[o].astype(np.int64) * q + x[o], return_counts=True)
                s = np.lexsort((-n, w // q)); w = w[s]; k, f = np.unique(w // q, return_index=True); y[k] = w[f] % q
            out.append(y); keep.append(i)
        self.agg[c] = (keep, out); return self.agg[c]


@njit(cache=True)
def _bucket(x, buckets, few):
    """codes 1..: DIADA's labels for a numeric column; 0 = missing; a constant column gives a single code"""
    n = len(x); out = np.zeros(n, np.int8); y = x[~np.isnan(x)].astype(np.float64); m = len(y)
    if m < 2: return out
    y = np.sort(y); whole = True; u = 1
    for i in range(m):
        if whole and y[i] != np.floor(y[i]): whole = False
        if i and y[i] != y[i - 1]: u += 1
    if u < 2: return out
    if whole and u <= few:
        vals = np.empty(u); cnt = np.zeros(u, np.int64); k = -1
        for i in range(m):
            if i == 0 or y[i] != y[i - 1]: k += 1; vals[k] = y[i]
            cnt[k] += 1
        code = np.full(u, TOP, np.int8)
        if u <= TOP:
            for i in range(u): code[i] = i + 1
        else:
            o = np.argsort(-cnt)
            for i in range(TOP - 1): code[o[i]] = i + 1
        for i in range(n):
            if not np.isnan(x[i]): out[i] = code[np.searchsorted(vals, np.float64(x[i]))]
        return out
    mean = y.mean(); d = y - mean; s2 = (d * d).sum() / m
    if s2 <= 0: return out
    kurt = (d ** 4).sum() / m / (s2 * s2) - 3
    if abs(kurt) > KURT:
        e = np.empty(buckets - 1)
        for b in range(1, buckets):
            h = (m - 1) * b / buckets; l = int(h); e[b - 1] = y[l] + (h - l) * (y[min(l + 1, m - 1)] - y[l])
        for i in range(n):
            if not np.isnan(x[i]): out[i] = np.searchsorted(e, np.float64(x[i])) + 1
    else:
        w = (y[-1] - y[0]) / buckets
        for i in range(n):
            if not np.isnan(x[i]): out[i] = min(buckets, max(1, int(np.ceil((np.float64(x[i]) - y[0]) / w))))
    return out


KURT = 2.0  # diada_tool.KURTOSIS_SENSIBILITY


@njit(cache=True)
def _category(x):
    n = len(x); out = np.zeros(n, np.int8); m = x.max() + 1
    if m < 1: return out
    cnt = np.zeros(m, np.int64)
    for i in range(n):
        if x[i] >= 0: cnt[x[i]] += 1
    if (cnt > 0).sum() < 2: return out
    code = np.full(m, TOP, np.int8); o = np.argsort(-cnt, kind="mergesort"); lim = m if (cnt > 0).sum() <= TOP else TOP - 1
    for i in range(min(lim, TOP)): code[o[i]] = i + 1
    for i in range(n):
        if x[i] >= 0: out[i] = code[x[i]]
    return out


@njit(parallel=True, cache=True)
def _encode(N, C, out, nn, nc, src):
    """column j of the wide table: src[j] = (numeric?, position)"""
    for j in prange(src.shape[0]):
        out[j] = _bucket(N[src[j, 1]], BUCKETS, 30) if src[j, 0] else _category(C[src[j, 1]])


@njit(parallel=True, cache=True)
def _gtest(C, k, looks, xlogx, grid, hi, lo, S, nrows, first):
    """C: columns x rows. S[i, j] (i < j) = MI (bias-corrected) if linked, else 0; nrows = rows read per first column"""
    p = C.shape[0]; L = len(looks)  # only pairs whose first column is one of the `first` first (the base's, or all)
    order = np.empty(first, np.int64)  # long and short rows of the triangle interleaved, for an even load
    for i in range(first): order[i] = i // 2 if i % 2 == 0 else first - 1 - i // 2
    for q in prange(first):
        i = order[q]; cnt = np.zeros((K, K), np.int64); read = 0
        for j in range(i + 1, p):
            ki, kj = k[i] + 1, k[j] + 1
            for a in range(ki):
                for b in range(kj): cnt[a, b] = 0
            r0 = 0
            for l in range(L):
                r1 = looks[l]
                for r in range(r0, r1): cnt[C[i, r], C[j, r]] += 1
                r0 = r1; n = 0; g = 0.0; nr = 0; nc = 0
                for a in range(1, ki):
                    s = 0
                    for b in range(1, kj): c = cnt[a, b]; s += c; g += xlogx[c]
                    if s: nr += 1; n += s; g -= xlogx[s]
                for b in range(1, kj):
                    s = 0
                    for a in range(1, ki): s += cnt[a, b]
                    if s: nc += 1; g -= xlogx[s]
                g = 2 * (g + xlogx[n]); df = (nr - 1) * (nc - 1); last = l == L - 1
                if df < 1 or n < grid[0]:
                    continue
                if not last and n < MIN_CELL * k[i] * k[j]: continue
                h = np.searchsorted(grid, n, side="right") - 1
                if h >= len(grid) - 1: h = len(grid) - 2
                w = (n - grid[h]) / (grid[h + 1] - grid[h])
                if g > hi[df, h] * (1 - w) + hi[df, h + 1] * w:
                    S[i, j] = max(g - df, 1e-6) / (2 * n); break
                if g < lo[df, h] * (1 - w) + lo[df, h + 1] * w: break
            read += r0
        nrows[i] = read


class Critical:
    """critical values of G (noncentral chi-square, noncentrality 2 n DELTA), per degrees of freedom and n"""
    def __init__(self):
        self.grid = np.unique(np.round(np.geomspace(20, MAX_ROWS + 1, 90))).astype(np.float64); self.t = {}
        self.dfs = np.array(sorted({a * b for a in range(1, TOP) for b in range(1, TOP)}))

    def solve(self, level, upper):
        d, n = np.meshgrid(self.dfs, self.grid, indexing="ij"); lam = 2 * n * DELTA
        a = np.zeros_like(lam); b = d + lam + 60 * np.sqrt(2 * (d + 2 * lam)) + 400
        for _ in range(60):
            m = (a + b) / 2
            up = (ncx2.sf(m, d, lam) > level) if upper else (ncx2.cdf(m, d, lam) < level)
            a, b = np.where(up, m, a), np.where(up, b, m)
        out = np.full((TOP * TOP, len(self.grid)), np.inf if upper else -np.inf); out[self.dfs] = (a + b) / 2; return out

    def get(self, pairs, looks):
        k = (int(np.ceil(np.log2(max(pairs, 1)))), looks)
        if k not in self.t: self.t[k] = (self.solve(ALPHA / (2.0 ** k[0] * looks), True), self.solve(BETA / looks, False))
        return self.t[k]


def looks_for(n):
    out, m = [], FIRST
    while m < n: out.append(m); m *= 2
    return np.array(out + [n], np.int64)


def wide_codes(T, base, joins, rows, chunk=256):
    """codes of the wide table (columns x rows) and its nodes; seconds spent joining, seconds spent coding"""
    B = T[base]; N, C, src, nodes, done = [], [], [], [], []; sec = [0.0, 0.0]; n = len(rows); t0 = time.perf_counter()
    def add(num, x, node):
        (N if num else C).append(x); src.append((int(num), len(N if num else C) - 1)); nodes.append(node)
    def flush():
        nonlocal t0
        t1 = time.perf_counter(); sec[0] += t1 - t0
        if src:
            out = np.zeros((len(src), n), np.int8)
            _encode(np.array(N, np.float32) if N else np.zeros((1, n), np.float32), np.array(C, np.int32) if C else np.zeros((1, n), np.int32), out, 0, 0, np.array(src))
            done.append(out); N.clear(); C.clear(); src.clear()
        t0 = time.perf_counter(); sec[1] += t0 - t1
    for i, x in enumerate(B.v): add(B.num[i], x[rows], (base, i))
    for o, bc, ac in joins:
        A = T[o]; g, u = B.key[bc]; _, ua = A.key[ac]; pos = np.append(ua.get_indexer(u), -1)[g[rows]]; hit = pos >= 0
        keep, vals = A.per_key(ac)
        for i, v in zip(keep, vals):
            add(A.num[i], np.where(hit, v[pos], np.float32(np.nan) if A.num[i] else np.int32(-1)), (o, i))
        if len(src) >= chunk: flush()
    flush(); t1 = time.perf_counter(); out = np.concatenate(done) if len(done) > 1 else done[0]; done.clear(); k = out.max(1).astype(np.int64); ok = k >= 2
    if not ok.all(): out, k = out[ok], k[ok]
    return np.ascontiguousarray(out), k, [x for x, o in zip(nodes, ok) if o], sec[0], sec[1] + time.perf_counter() - t1


def main():
    lake, d, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]; base_only = out.endswith("_base"); var = out.removesuffix("_base"); trial = int(sys.argv[4]) if len(sys.argv) > 4 else None
    j = pd.read_csv(d / f"joins_{var}.csv", dtype={"base_column": str, "added_column": str}); j = j[j.chosen]
    need = {}
    for a, b, x, y in zip(j.base, j.added, j.base_column, j.added_column): need.setdefault(a, set()).add(x); need.setdefault(b, set()).add(y)
    t0 = time.perf_counter(); names = sorted(f.stem for f in lake.glob("*.csv")); T = {t: Table(lake / f"{t}.csv", need.get(t, set())) for t in names}
    load = time.perf_counter() - t0; first = {}; tot = 0
    for t in names: first[t] = tot; tot += len(T[t].cols)
    print(f"{var}: loaded in {load:.0f} s, {tot} columns", flush=True)
    meta = {m["id"]: m for m in json.loads((lake.parent / "meta.json").read_text())}; targets = {}
    for t in names:
        if meta[t]["query"] and meta[t]["target"] in T[t].cols: targets[first[t] + T[t].cols.index(meta[t]["target"])] = t
    crit = Critical(); xl = np.arange(MAX_ROWS + 2, dtype=np.float64); xl[1:] *= np.log(xl[1:])
    warm = np.random.default_rng(0).integers(0, 4, (4, 60)).astype(np.int8); h, l = crit.get(6, 1)
    _gtest(warm, np.full(4, 3), looks_for(60), xl, crit.grid, h, l, np.zeros((4, 4), np.float32), np.zeros(4, np.int64), 4); _encode(np.random.rand(2, 50).astype(np.float32), np.zeros((1, 50), np.int32), np.zeros((2, 50), np.int8), 0, 0, np.array([(1, 0), (0, 0)]))
    G = np.zeros((tot, tot), np.float32); W = np.zeros((tot, tot), np.int16); P = np.full((tot, tot), -1, np.int16); rec, tl = [], []
    grp = {b: list(zip(x.added, x.base_column, x.added_column)) for b, x in j.groupby("base")}
    order = names if not trial else list(np.random.default_rng(1).choice(names, trial, replace=False))
    for q, base in enumerate(order):
        rows = np.random.default_rng(SEED).permutation(T[base].n)[:MAX_ROWS]
        C, k, nodes, tj, tc = wide_codes(T, base, grp.get(base, []), rows); p = len(k); first_n = sum(a == base for a, _ in nodes) if base_only else p; pairs = first_n * (p - first_n) + first_n * (first_n - 1) // 2
        if p < 2 or first_n < 1: continue
        lk = looks_for(len(rows)); tcrit = time.perf_counter(); hi, lo = crit.get(pairs, len(lk)); t1 = time.perf_counter()
        S = np.zeros((p, p), np.float32); nr = np.zeros(p, np.int64); _gtest(C, k, lk, xl, crit.grid, hi, lo, S, nr, first_n); t2 = time.perf_counter()
        ids = np.array([first[a] + i for a, i in nodes]); links = int((S > 0).sum()); S += S.T
        o = np.argsort(ids); ids, S = ids[o], S[o][:, o]
        for x in range(0, p, 512):
            s = np.ix_(ids[x:x + 512], ids); g = G[s]; m = S[x:x + 512]; better = m > g; w = P[s]; w[better] = names.index(base); P[s] = w; G[s] = np.maximum(g, m); W[s] += (m > 0)
        for i in np.flatnonzero(np.isin(ids, list(targets))):
            z = np.flatnonzero(S[i]); tl.append(pd.DataFrame({"base": base, "target": targets[ids[i]], "node": ids[z], "mi": S[i, z]}))
        rec.append(dict(base=base, rows=T[base].n, tables=1 + len(grp.get(base, [])), columns=p, pairs=pairs, links=links, join_s=tj, code_s=tc,
                        critical_s=t1 - tcrit, test_s=t2 - t1, merge_s=time.perf_counter() - t2, rows_read=int(nr.sum()) / max(pairs, 1)))
        if q % 20 == 0 or trial: print(f"[{q}] {rec[-1]}", flush=True)
    r = pd.DataFrame(rec); tag = "_trial" if trial else ""
    r.to_csv(d / f"wide_{out}{tag}.csv", index=False)
    print(f"{out}: wide {len(r)}, pairs {r.pairs.sum():,}, links {r.links.sum():,}; seconds join {r.join_s.sum():.0f} code {r.code_s.sum():.0f} critical {r.critical_s.sum():.0f} test {r.test_s.sum():.0f} merge {r.merge_s.sum():.0f}; merged graph {(G > 0).sum() // 2:,} links of {tot * (tot - 1) // 2:,}")
    if not trial:
        np.savez_compressed(d / f"graph_{out}.npz", strength=G, tables=W, base=P)
        pd.concat(tl).to_parquet(d / f"links_{out}.parquet", index=False)
        json.dump(dict(load_s=load, nodes=[(t, c) for t in names for c in T[t].cols], names=names), open(d / f"nodes_{out}.json", "w"))


if __name__ == "__main__":
    main()
