"""
Step 2, compute information: every base table's chosen joins make its wide table (in memory only); each wide table's
column pairs are G-tested; the links of all wide tables form one dependency graph, stored with where each link was
found (its base), so that step 3 can rebuild the target's columns at query time.

  join     left join on step 1's column pair; the added table first reduced to one row per value of its join column
           (numbers: mean, the rest: most frequent value), so a wide table never gains rows
  codes    numbers in `buckets` buckets (equal width, or quantiles when |kurtosis| > KURT); whole numbers with at most
           FEW values, and categories, keep their TOP - 1 most frequent values (the rest share one); 0 = missing
  pairs    base: pairs with a column of the base table (default) | all: every pair of the wide table
  test     G = 2 n MI, minimum-effect test of MI <= delta: noncentral chi-square, noncentrality 2 n delta. Rows read in
           one random order in growing batches (FIRST, then doubling); after each look: link if MI <= delta is ruled out
           (alpha / (pairs x looks), pairs rounded up to a power of two), no link if MI >= delta is ruled out
           (beta / looks), else read on; no early decision before MIN_CELL rows per cell; still undecided after the
           last row: no link. A row where either value is missing is not counted for that pair. Strength of a link:
           the bias-corrected MI, (G - df) / 2n.
           sample / sequential / decision (Settings) replace this for the sampling ablation: a fixed sample of rows,
           one look at every row read, or a plain threshold on the estimated MI (no test)
  graph    edges (a, b, mi, base, kind): kind 0 = a link of the base's wide table involving one of the base's own
           columns (one row per base that found it); kind 1 = a link between two added columns (pairs = all only),
           merged over the bases (largest MI, and the base that found it)
"""

from __future__ import annotations

import json
import time
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.stats import chi2, ncx2

from . import params as P
from .io import nonempty, norm_codes, read_table, str_codes

TOP, FEW, KURT, FIRST, MIN_CELL = P.TOP, P.FEW, P.KURT, P.FIRST, P.MIN_CELL
K = TOP + 1  # codes 1..TOP, 0 = missing
THREADS = min(16, os.cpu_count() or 1)  # critical values are solved in parallel


class Table:
    """one lake table, compact: numbers as float32, the rest as integer codes (labels in `labels`)"""

    def __init__(self, path, join_columns=()):
        d = nonempty(read_table(path))
        self.cols, self.n = list(d.columns), len(d)
        self.num = np.zeros(len(self.cols), bool)
        self.v, self.labels, self.key = [], {}, {}
        for i, c in enumerate(d.columns):
            s = d[c]
            if pd.api.types.is_numeric_dtype(s) and s.dtype != bool:
                self.num[i] = True
                x = s.to_numpy(np.float64, na_value=np.nan).copy()
                x[~np.isfinite(x)] = np.nan
                self.v.append(x.astype(np.float32))
            else:
                codes, labels = str_codes(s)
                self.v.append(codes.astype(np.int32))
                self.labels[i] = labels
            if c in join_columns:
                g, u = norm_codes(s)
                self.key[c] = (g.astype(np.int32), u)
        self.blk = {}

    def index(self, c) -> int:
        return self.cols.index(c)

    def blocks(self, c):
        """the table's other columns, one row per value of its join column c, as two blocks: numbers (float32) and
        codes (int32), one row per column, plus a last column holding "missing" (NaN / -1) for rows without a match;
        src[k] = (numeric?, row in its block) for the k-th column of `keep`"""
        if c in self.blk:
            return self.blk[c]
        g, u = self.key[c]
        m = len(u)
        keep = [i for i in range(len(self.cols)) if self.cols[i] != c]
        nk = [i for i in keep if self.num[i]]
        ck = [i for i in keep if not self.num[i]]
        NA = np.full((len(nk), m + 1), np.nan, np.float32)  # the last column: "no match" (missing), for gathers
        CA = np.full((len(ck), m + 1), -1, np.int32)
        unique = np.bincount(g[g >= 0], minlength=m).max() == 1 if m else True
        if unique and m:
            pos = np.empty(m, np.int64)
            pos[g[g >= 0]] = np.flatnonzero(g >= 0)
        for block, idx in ((NA, nk), (CA, ck)):
            for r, i in enumerate(idx):
                if m:
                    block[r, :m] = self.v[i][pos] if unique else reduce(self.v[i], self.num[i], g, m)
        where = {i: (1, r) for r, i in enumerate(nk)} | {i: (0, r) for r, i in enumerate(ck)}
        src = np.array([where[i] for i in keep], np.int64).reshape(-1, 2)
        self.blk[c] = (keep, NA, CA, src)
        return self.blk[c]

    def per_key(self, c):
        """the table's other columns, one row per value of its join column c: (positions, values)"""
        keep, NA, CA, src = self.blocks(c)
        m = NA.shape[1] - 1
        return keep, [NA[r, :m] if num else CA[r, :m] for num, r in src]


def reduce(x, num, g, m):
    """x per value of g (0..m-1; -1 = none): mean (numbers) or most frequent value (codes; -1 = none)"""
    if num:
        o = (g >= 0) & np.isfinite(x)
        with np.errstate(all="ignore"):
            return (np.bincount(g[o], x[o].astype(np.float64), m) / np.bincount(g[o], minlength=m)).astype(np.float32)
    o = (g >= 0) & (x >= 0)
    y = np.full(m, -1, np.int64)
    if not o.any():
        return y
    q = int(x.max()) + 1
    w, n = np.unique(g[o].astype(np.int64) * q + x[o], return_counts=True)
    w = w[np.lexsort((-n, w // q))]
    k, f = np.unique(w // q, return_index=True)
    y[k] = w[f] % q
    return y


class Tables:
    """the lake's tables, read when needed; at most `size` kept in memory"""

    def __init__(self, paths: dict, need: dict, size: int = 400):
        self.paths, self.need, self.size = paths, need, size
        self.cache = OrderedDict()
        self.read_s = 0.0

    def __call__(self, t) -> Table:
        if t in self.cache:
            self.cache.move_to_end(t)
            return self.cache[t]
        t0 = time.perf_counter()
        T = Table(self.paths[t], self.need.get(t, set()))
        self.read_s += time.perf_counter() - t0
        self.cache[t] = T
        if len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return T


@njit(cache=True)
def _bucket(x, buckets, few):
    """codes 1.. for a numeric column; 0 = missing; a constant column gives a single code"""
    n = len(x)
    out = np.zeros(n, np.int8)
    y = x[~np.isnan(x)].astype(np.float64)
    m = len(y)
    if m < 2:
        return out
    y = np.sort(y)
    whole = True
    u = 1
    for i in range(m):
        if whole and y[i] != np.floor(y[i]):
            whole = False
        if i and y[i] != y[i - 1]:
            u += 1
    if u < 2:
        return out
    if whole and u <= few:
        vals = np.empty(u)
        cnt = np.zeros(u, np.int64)
        k = -1
        for i in range(m):
            if i == 0 or y[i] != y[i - 1]:
                k += 1
                vals[k] = y[i]
            cnt[k] += 1
        code = np.full(u, TOP, np.int8)
        if u <= TOP:
            for i in range(u):
                code[i] = i + 1
        else:
            o = np.argsort(-cnt)
            for i in range(TOP - 1):
                code[o[i]] = i + 1
        for i in range(n):
            if not np.isnan(x[i]):
                out[i] = code[np.searchsorted(vals, np.float64(x[i]))]
        return out
    mean = y.mean()
    d = y - mean
    s2 = (d * d).sum() / m
    if s2 <= 0:
        return out
    kurt = (d ** 4).sum() / m / (s2 * s2) - 3
    if abs(kurt) > KURT:
        e = np.empty(buckets - 1)
        for b in range(1, buckets):
            h = (m - 1) * b / buckets
            lo = int(h)
            e[b - 1] = y[lo] + (h - lo) * (y[min(lo + 1, m - 1)] - y[lo])
        for i in range(n):
            if not np.isnan(x[i]):
                out[i] = np.searchsorted(e, np.float64(x[i])) + 1
    else:
        w = (y[-1] - y[0]) / buckets
        for i in range(n):
            if not np.isnan(x[i]):
                out[i] = min(buckets, max(1, int(np.ceil((np.float64(x[i]) - y[0]) / w))))
    return out


@njit(cache=True)
def _category(x):
    n = len(x)
    out = np.zeros(n, np.int8)
    m = x.max() + 1 if n else 0
    if m < 1:
        return out
    cnt = np.zeros(m, np.int64)
    for i in range(n):
        if x[i] >= 0:
            cnt[x[i]] += 1
    if (cnt > 0).sum() < 2:
        return out
    code = np.full(m, TOP, np.int8)
    o = np.argsort(-cnt, kind="mergesort")
    lim = m if (cnt > 0).sum() <= TOP else TOP - 1
    for i in range(min(lim, TOP)):
        code[o[i]] = i + 1
    for i in range(n):
        if x[i] >= 0:
            out[i] = code[x[i]]
    return out


@njit(parallel=True, cache=True)
def _encode(N, C, out, src, buckets):
    """column j of the wide table: src[j] = (numeric?, position in N or C)"""
    for j in prange(src.shape[0]):
        out[j] = _bucket(N[src[j, 1]], buckets, FEW) if src[j, 0] else _category(C[src[j, 1]])


def codes_of(columns: list, numeric: list, n: int, buckets: int) -> np.ndarray:
    """int8 codes (columns x rows) of columns given as arrays (numbers: float with NaN; categories: int, -1 missing)"""
    N = [np.asarray(x, np.float32) for x, num in zip(columns, numeric) if num]
    C = [np.asarray(x, np.int32) for x, num in zip(columns, numeric) if not num]
    src, a, b = [], 0, 0
    for num in numeric:
        src.append((1, a) if num else (0, b))
        a, b = a + num, b + (not num)
    out = np.zeros((len(columns), n), np.int8)
    if columns:
        _encode(np.array(N, np.float32) if N else np.zeros((1, n), np.float32),
                np.array(C, np.int32) if C else np.zeros((1, n), np.int32), out, np.array(src, np.int64), buckets)
    return out


@njit(parallel=True, cache=True)
def _gtest(C, k, looks, xlogx, grid, hi, lo, S, nrows, first, min_cell, threshold, delta):
    """C: columns x rows. S[i, j] (i < j) = MI (bias-corrected) if linked, else 0; nrows[i] = rows read for column i's
    pairs. Only pairs whose first column is one of the `first` first (the base's, or all). threshold: link if the
    estimated MI >= delta after the last look (no test)"""
    p = C.shape[0]
    L = len(looks)
    order = np.empty(first, np.int64)  # long and short rows of the triangle interleaved, for an even load
    for i in range(first):
        order[i] = i // 2 if i % 2 == 0 else first - 1 - i // 2
    for q in prange(first):
        i = order[q]
        cnt = np.zeros((K, K), np.int64)
        read = 0
        for j in range(i + 1, p):
            ki, kj = k[i] + 1, k[j] + 1
            for a in range(ki):
                for b in range(kj):
                    cnt[a, b] = 0
            r0 = 0
            for li in range(L):
                r1 = looks[li]
                for r in range(r0, r1):
                    cnt[C[i, r], C[j, r]] += 1
                r0 = r1
                last = li == L - 1
                if threshold and not last:
                    continue
                n = 0
                g = 0.0
                nr = 0
                nc = 0
                for a in range(1, ki):
                    s = 0
                    for b in range(1, kj):
                        c = cnt[a, b]
                        s += c
                        g += xlogx[c]
                    if s:
                        nr += 1
                        n += s
                        g -= xlogx[s]
                for b in range(1, kj):
                    s = 0
                    for a in range(1, ki):
                        s += cnt[a, b]
                    if s:
                        nc += 1
                        g -= xlogx[s]
                g = 2 * (g + xlogx[n])
                df = (nr - 1) * (nc - 1)
                if df < 1 or n < grid[0]:
                    continue
                if threshold:
                    m = (g - df) / (2 * n)
                    if m >= delta:
                        S[i, j] = m
                    break
                if not last and n < min_cell * k[i] * k[j]:
                    continue
                h = np.searchsorted(grid, n, side="right") - 1
                if h >= len(grid) - 1:
                    h = len(grid) - 2
                w = (n - grid[h]) / (grid[h + 1] - grid[h])
                if g > hi[df, h] * (1 - w) + hi[df, h + 1] * w:
                    S[i, j] = max(g - df, 1e-6) / (2 * n)
                    break
                if g < lo[df, h] * (1 - w) + lo[df, h + 1] * w:
                    break
            read += r0
        nrows[i] = read


class Critical:
    """critical values of G (noncentral chi-square, noncentrality 2 n delta), per degrees of freedom and n"""

    def __init__(self, settings: P.Settings, limit: int | None = None):
        """limit: the most rows a test may read (settings.max_rows, or the largest table when that is None)"""
        self.s = settings
        self.limit = int(limit or settings.max_rows)
        self.grid = np.unique(np.round(np.geomspace(20, self.limit + 1, 90))).astype(np.float64)
        self.t = {}
        self.solved = 0
        self.dfs = np.array(sorted({a * b for a in range(1, TOP) for b in range(1, TOP)}))

    def _bisect(self, d, lam, level, upper):
        """the critical value for each (df, noncentrality): 60 halvings of [0, a safe upper bound]"""
        if self.s.delta > 0:
            f = (lambda m: ncx2.sf(m, d, lam) > level) if upper else (lambda m: ncx2.cdf(m, d, lam) < level)
        else:
            f = (lambda m: chi2.sf(m, d) > level) if upper else (lambda m: chi2.cdf(m, d) < level)
        a = np.zeros_like(lam)
        b = d + lam + 60 * np.sqrt(2 * (d + 2 * lam)) + 400
        for _ in range(60):
            m = (a + b) / 2
            up = f(m)
            a, b = np.where(up, m, a), np.where(up, b, m)
        return (a + b) / 2

    def solve(self, level, upper):
        """critical values for every df and n of the grid; elementwise, so split over threads (the same values)"""
        if (level, upper) in self.t:
            return self.t[(level, upper)]
        d, n = np.meshgrid(self.dfs, self.grid, indexing="ij")
        d, lam = d.ravel().astype(float), (2 * n * self.s.delta).ravel()
        parts = np.array_split(np.arange(len(d)), THREADS)
        with ThreadPoolExecutor(THREADS) as ex:
            got = list(ex.map(lambda ix: self._bisect(d[ix], lam[ix], level, upper), parts))
        out = np.full((TOP * TOP, len(self.grid)), np.inf if upper else -np.inf)
        out[self.dfs] = np.concatenate(got).reshape(len(self.dfs), len(self.grid))
        self.t[(level, upper)] = out
        self.solved += 1
        return out

    def get(self, pairs, looks):
        """(upper, lower) critical values for a wide table of `pairs` pairs read in `looks` looks; each level is solved
        once per build (the lower one depends on the looks only)"""
        k = int(np.ceil(np.log2(max(pairs, 1))))
        return self.solve(self.s.alpha / (2.0 ** k * looks), True), self.solve(self.s.beta / looks, False)


def looks_for(n: int, sequential: bool = True) -> np.ndarray:
    if not sequential:
        return np.array([n], np.int64)
    out, m = [], FIRST
    while m < n:
        out.append(m)
        m *= 2
    return np.array(out + [n], np.int64)


def rows_for(n: int, s: P.Settings) -> np.ndarray:
    """the rows of a table that are read, in reading order"""
    m = n if s.max_rows is None else min(n, s.max_rows)
    if isinstance(s.sample, float):
        m = min(m, max(1, int(np.ceil(s.sample * n))))
    elif isinstance(s.sample, int):
        m = min(m, s.sample)
    return np.random.default_rng(s.seed).permutation(n)[:m]


def wide_codes(T: Tables, base: str, joins: list, rows: np.ndarray, buckets: int, chunk: int = 256):
    """codes of the base's wide table (columns x rows) and its nodes ((table, column position)); seconds joining and
    coding. joins: (added table, base column, added column). Columns are gathered one by one and coded in batches of
    about `chunk` (measured faster than gathering whole tables at once)"""
    B = T(base)
    N, C, src, nodes, done = [], [], [], [], []
    sec = [0.0, 0.0]
    n = len(rows)
    t0 = time.perf_counter()

    def add(num, x, node):
        (N if num else C).append(x)
        src.append((int(num), len(N if num else C) - 1))
        nodes.append(node)

    def flush():
        nonlocal t0
        t1 = time.perf_counter()
        sec[0] += t1 - t0
        if src:
            out = np.zeros((len(src), n), np.int8)
            _encode(np.array(N, np.float32) if N else np.zeros((1, n), np.float32),
                    np.array(C, np.int32) if C else np.zeros((1, n), np.int32), out, np.array(src, np.int64), buckets)
            done.append(out)
            N.clear()
            C.clear()
            src.clear()
        t0 = time.perf_counter()
        sec[1] += t0 - t1

    for i, x in enumerate(B.v):
        add(B.num[i], x[rows], (base, i))
    for o, bc, ac in joins:
        A = T(o)
        g, u = B.key[bc]
        _, ua = A.key[ac]
        pos = np.append(ua.get_indexer(u), -1)[g[rows]]
        hit = pos >= 0
        keep, vals = A.per_key(ac)
        for i, v in zip(keep, vals):
            add(A.num[i], np.where(hit, v[pos], np.float32(np.nan) if A.num[i] else np.int32(-1)), (o, i))
        if len(src) >= chunk:
            flush()
    flush()
    t1 = time.perf_counter()
    out = np.concatenate(done) if len(done) > 1 else done[0]
    done.clear()
    k = out.max(1).astype(np.int64)
    ok = k >= 2
    if not ok.all():
        out, k = out[ok], k[ok]
    return np.ascontiguousarray(out), k, [x for x, o in zip(nodes, ok) if o], sec[0], sec[1] + time.perf_counter() - t1


def warm_up():
    """compile the numba functions once (a toy wide table), so no build's time includes it"""
    s = P.Settings()
    crit = Critical(s)
    xl = np.arange(s.max_rows + 2, dtype=np.float64)
    xl[1:] *= np.log(xl[1:])
    warm = np.random.default_rng(0).integers(0, 4, (4, 60)).astype(np.int8)
    h, lo = crit.get(6, 1)
    _gtest(warm, np.full(4, 3), looks_for(60), xl, crit.grid, h, lo, np.zeros((4, 4), np.float32), np.zeros(4, np.int64), 4,
           MIN_CELL, False, s.delta)
    codes_of([np.random.rand(50).astype(np.float32), np.zeros(50, np.int32)], [True, False], 50, 10)


def build_graph(paths: dict, joins: pd.DataFrame, nodes: pd.DataFrame, settings: P.Settings, log=print):
    """step 2 on a lake. nodes: step 1's columns (t, col), in table order. Returns (edges, per-base records, times)"""
    s = settings
    tab = list(paths)
    j = joins[joins.chosen]
    need = {}
    for a, b, x, y in zip(j.base, j.added, j.base_column, j.added_column):
        need.setdefault(a, set()).add(x)
        need.setdefault(b, set()).add(y)
    first = np.searchsorted(nodes.t.to_numpy(), np.arange(len(tab) + 1))  # node id of each table's first column
    tot = len(nodes)
    T = Tables(paths, need, s.cache_tables)
    crit = Critical(s, s.max_rows or int(nodes.rows.max()))
    xl = np.arange(crit.limit + 2, dtype=np.float64)
    xl[1:] *= np.log(xl[1:])
    grp = {b: list(zip(x.added, x.base_column, x.added_column)) for b, x in j.groupby("base")}
    pos = {t: i for i, t in enumerate(tab)}
    base_only = s.pairs == "base"
    if not base_only:
        if tot > 40_000:
            raise MemoryError(f"pairs = all keeps a dense {tot} x {tot} matrix: too large; use pairs = base")
        G = np.zeros((tot, tot), np.float32)
        Pb = np.full((tot, tot), -1, np.int32)
    ea, eb, em, ebase = [], [], [], []
    rec = []
    t_all = time.perf_counter()
    for q, base in enumerate(tab):
        rows = rows_for(T(base).n, s)
        if len(rows) < 2:
            continue
        C, k, wnodes, tj, tc = wide_codes(T, base, grp.get(base, []), rows, s.buckets)
        p = len(k)
        nb = sum(a == base for a, _ in wnodes)
        first_n = nb if base_only else p
        if p < 2 or first_n < 1:
            continue
        pairs = first_n * (p - first_n) + first_n * (first_n - 1) // 2
        lk = looks_for(len(rows), s.sequential and s.decision == "test")
        t0 = time.perf_counter()
        hi, lo = crit.get(pairs, len(lk))
        t1 = time.perf_counter()
        S = np.zeros((first_n, p), np.float32)  # only pairs whose first column is one of the first_n are tested
        nr = np.zeros(p, np.int64)
        _gtest(C, k, lk, xl, crit.grid, hi, lo, S, nr, first_n, MIN_CELL, s.decision == "threshold", s.delta)
        t2 = time.perf_counter()
        ids = np.array([first[pos[a]] + i for a, i in wnodes], np.int64)
        i, jj = np.nonzero(S)
        m = S[i, jj]
        own = i < nb  # i < j always: a pair with a base column has it first
        a, b = np.minimum(ids[i], ids[jj]), np.maximum(ids[i], ids[jj])
        ea.append(a[own].astype(np.int32))
        eb.append(b[own].astype(np.int32))
        em.append(m[own])
        ebase.append(np.full(int(own.sum()), pos[base], np.int32))
        if not base_only and (~own).any():
            x, y, v = a[~own], b[~own], m[~own]
            better = v > G[x, y]
            G[x[better], y[better]] = v[better]
            Pb[x[better], y[better]] = pos[base]
        rec.append(dict(base=base, rows=T(base).n, rows_tested=len(rows), tables=1 + len(grp.get(base, [])), columns=p,
                        base_columns=nb, pairs=pairs, links=len(m), join_s=tj, code_s=tc, critical_s=t1 - t0,
                        test_s=t2 - t1, merge_s=time.perf_counter() - t2, rows_read=int(nr.sum()) / max(pairs, 1)))
        if log and (q % 50 == 0 or q == len(tab) - 1):
            log(f"  [{q + 1}/{len(tab)}] {base}: {p} columns, {pairs:,} pairs, {len(m):,} links")
    edges = pd.DataFrame({"a": np.concatenate(ea) if ea else np.zeros(0, np.int32),
                          "b": np.concatenate(eb) if eb else np.zeros(0, np.int32),
                          "mi": np.concatenate(em) if em else np.zeros(0, np.float32),
                          "base": np.concatenate(ebase) if ebase else np.zeros(0, np.int32)})
    edges["kind"] = np.int8(0)
    if not base_only:
        x, y = np.nonzero(G)
        edges = pd.concat([edges, pd.DataFrame({"a": x.astype(np.int32), "b": y.astype(np.int32), "mi": G[x, y],
                                                "base": Pb[x, y], "kind": np.int8(1)})], ignore_index=True)
    r = pd.DataFrame(rec)
    times = {"read_s": T.read_s, "total_s": time.perf_counter() - t_all}
    for c in ("join_s", "code_s", "critical_s", "test_s", "merge_s"):
        times[c] = float(r[c].sum()) if len(r) else 0.0
    times.update(wide_tables=len(r), pairs=int(r.pairs.sum()) if len(r) else 0, links_found=len(edges),
                 merged_links=int(edges[["a", "b"]].drop_duplicates().shape[0]) if len(edges) else 0)
    return edges, r, times


_CRITICAL = {}


def _critical(s: P.Settings, limit: int) -> Critical:
    """critical values shared by calls with the same settings (single-table ablations: computed once per setting)"""
    k = (s.delta, s.alpha, s.beta, int(limit))
    if k not in _CRITICAL:
        _CRITICAL[k] = Critical(s, limit)
    return _CRITICAL[k]


def table_pairs(df: pd.DataFrame, settings: P.Settings | None = None, categorical=()) -> pd.DataFrame:
    """step 2's test on every column pair of one table (no joins): (a, b, mi) of the linked pairs. For the
    test-choice and sampling ablations"""
    s = settings or P.Settings()
    cols = list(df.columns)
    rows = rows_for(len(df), s)
    arrays, numeric = [], []
    for c in cols:
        x = df[c]
        if c not in categorical and pd.api.types.is_numeric_dtype(x) and x.dtype != bool:
            arrays.append(x.to_numpy(np.float64, na_value=np.nan)[rows].astype(np.float32))
            numeric.append(True)
        else:
            arrays.append(str_codes(x)[0][rows].astype(np.int32))
            numeric.append(False)
    C = codes_of(arrays, numeric, len(rows), s.buckets)
    k = C.max(1).astype(np.int64)
    ok = np.flatnonzero(k >= 2)
    C, k = np.ascontiguousarray(C[ok]), k[ok]
    p = len(ok)
    if p < 2:
        return pd.DataFrame(columns=["a", "b", "mi"])
    crit = _critical(s, s.max_rows or len(df))
    xl = np.arange(crit.limit + 2, dtype=np.float64)
    xl[1:] *= np.log(xl[1:])
    lk = looks_for(len(rows), s.sequential and s.decision == "test")
    hi, lo = crit.get(p * (p - 1) // 2, len(lk))
    S = np.zeros((p, p), np.float32)
    _gtest(C, k, lk, xl, crit.grid, hi, lo, S, np.zeros(p, np.int64), p, MIN_CELL, s.decision == "threshold", s.delta)
    i, j = np.nonzero(S)
    return pd.DataFrame({"a": [cols[ok[x]] for x in i], "b": [cols[ok[y]] for y in j], "mi": S[i, j]})


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
