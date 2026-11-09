"""
V1.cmi_exact and V1.cmi_sample: DIADA's two-sided dependence graph, then one step that splits the
triangles A-B-C whose A-C link is explained by B, with the pair-space conditional mutual information.

The table is the population: the question is "in this table, once B is fixed, how much of the A-C
information is left?", so there is no row-level (jackknife) uncertainty. The only uncertainty is the
one from sampling pairs, and it exists only in cmi_sample.

Pairs. Ordered pairs of rows (x, y) drawn independently, so x = y is allowed (n^2 pairs, self-pairs
included): within a value of B where A and C are independent, "agree on A" and "agree on C" are then
exactly independent (with x != y they are not, a small spurious association). For a value v of B,
the pairs with both rows at B = v show one of four patterns: (A agree, C agree), (A agree, C differ),
(A differ, C agree), (A differ, C differ).

The statistic, for a triangle A-B-C:
  I_v   mutual information between "agree on A" and "agree on C" among the pairs with B = v
  CMI   the I_v averaged over the values of B, weighted by their share of pairs (n_v^2 / sum n^2)
  MI    the same on all pairs, without B (the A-C link in pair space)
  s     CMI / MI: the share of the A-C information left once B is fixed (reported)
  D     CMI - margin * MI (tested): s < margin  <=>  D < 0, without dividing by a small MI

cmi_exact: all pairs counted exactly from the value combinations (a group of n rows sharing some
  values gives n^2 pairs agreeing on them). Split ("small") if D < 0, else keep ("large").

cmi_sample: sequential, batches of 100 * 2^b pairs as in LIMA, two streams per triangle (its own
  random stream from the seed and the columns):
    CMI stream   pick a value v of B with probability n_v^2 / sum n^2, then two rows with B = v
    MI stream    two rows of the table
  After each batch:
    estimates    per value of B, plug-in information minus the Miller-Madow bias df / (2 N_v)
                 (df = 1 for a full 2x2 table of agree/differ, less when a row or column is empty),
                 clipped at 0: with few pairs in a value the correction alone can exceed the
                 plug-in value, and many such values would make the CMI look far below 0
    variance     per value, delta method (sum p l^2 - I^2) / N plus the second-order term
                 df / (2 N^2) (the delta method alone gives 0 at independence); the streams are
                 independent: var(D) = var(CMI) + margin^2 var(MI)
    decision     only once the A-C link is measured, MI - DEVS sd(MI) > 0 (s compares the CMI with it):
                 "small" (split)    D + DEVS sd(D) < 0
                 "large" (keep)     D - DEVS sd(D) > 0
                 "borderline" (keep) s known to +-EPS: DEVS sd(s) < EPS, sd(s) = sqrt(var(CMI) +
                                    s^2 var(MI)) / MI
                 exact switch       the next batch would take a stream past `rows` pairs: counting
                                    all pairs exactly costs about the same, so decide exactly
Defaults: margin 0.2, DEVS 2 (LIMA's soundness cutoff), EPS = margin / 4.

Splits (rule "stable", the default, PC-stable style): decided on the base graph; A-C goes if some B
explains it, unless the triangle's other edges are better explained by its third column (then only the
best explained edge of the triangle goes). Rule "sequential" (before): best explained first (smallest
s, or upper bound of s when sampled), only while the triangle still exists.

Level 2 (levels=2, the default): the edges left after the single-column splits, and not explained by
any single column, are tested again with B = a pair (B1, B2) of the common neighbours of A and C,
taken as one column (one value per combination that occurs): the same test, counting and sampling.
It catches A-C linked through two paths at once (two siblings through both parents; in a data lake,
a composite key). Removals decided on the level-1 graph, with the same duplicate guard.
explorations/v1_cmi_level1.py keeps the single-column version.

Nothing under src/diada/ is modified.
"""

from __future__ import annotations

import itertools
import time
import zlib
from collections import defaultdict
from typing import Dict

import networkx as nx
import numpy as np

MARGIN = 0.2
DEVS = 2.0
EPS = MARGIN / 4
FIRST = 100
SEED = 42
LEVELS = 2         # condition on single columns (1), then on pairs of columns (2)
PAIR = " & "       # the name of a pair column: "B1 & B2"

A_SIDE = [[0, 1], [0, 1], [2, 3], [2, 3]]  # patterns with the same A part as pattern i
C_SIDE = [[0, 2], [1, 3], [0, 2], [1, 3]]  # patterns with the same C part


# ---------------------------------------------------------------- information of pattern counts

def information(q: np.ndarray):
    """For pattern counts q (..., 4) of one value of B: plug-in mutual information between "agree on
    A" and "agree on C", its Miller-Madow df, and the variance of the plug-in estimate (delta
    method + second-order term), all per row of q."""
    q = np.asarray(q, float)
    n = q.sum(-1)
    a = np.stack([q[..., A_SIDE[i]].sum(-1) for i in range(4)], -1)
    c = np.stack([q[..., C_SIDE[i]].sum(-1) for i in range(4)], -1)
    t = n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        l = np.where(q > 0, np.log(q * t / (a * c)), 0.0)
        p = np.where(t > 0, q / t, 0.0)
    i = (p * l).sum(-1)
    # Miller-Madow df of the 2x2 table (rows: A agree / differ, columns: C agree / differ):
    # nonzero cells - nonzero rows - nonzero columns + 1
    nz = lambda cells: (q[..., cells].sum(-1) > 0).astype(int)
    df = np.maximum(0, (q > 0).sum(-1) - nz([0, 1]) - nz([2, 3]) - nz([0, 2]) - nz([1, 3]) + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(n > 0, ((p * l * l).sum(-1) - i * i) / n + df / (2.0 * n * n), 0.0)
    return i, df, var


# ---------------------------------------------------------------- exact counts

class Columns:
    """The columns as integer codes; per column, its rows sorted by value (for the CMI stream)."""

    def __init__(self, codes: Dict[str, np.ndarray]):
        self.codes = {c: np.ascontiguousarray(v) for c, v in codes.items()}
        self.k = {c: int(v.max()) + 1 for c, v in self.codes.items()}
        self.n = len(next(iter(self.codes.values())))
        self._order, self._mi = {}, {}

    def pair(self, b1: str, b2: str) -> str:
        """add the column (B1, B2): one value per combination that occurs; returns its name"""
        name = f"{b1}{PAIR}{b2}"
        if name not in self.codes:
            x = self.codes[b1].astype(np.int64) * self.k[b2] + self.codes[b2]
            _, inv = np.unique(x, return_inverse=True)
            self.codes[name] = inv.astype(np.int32)
            self.k[name] = int(inv.max()) + 1
        return name

    def forget(self, name: str) -> None:
        for d in (self.codes, self.k, self._order):
            d.pop(name, None)

    def order(self, b: str):
        """rows sorted by B, where each value starts, how many rows it has"""
        if b not in self._order:
            x = self.codes[b]
            idx = np.argsort(x, kind="stable")
            nv = np.bincount(x, minlength=self.k[b])
            self._order[b] = (idx, np.concatenate([[0], np.cumsum(nv)[:-1]]), nv)
        return self._order[b]

    def _squares(self, key: np.ndarray, value_of, kb: int) -> np.ndarray:
        """rows grouped by key; per value of B, sum over the groups of n^2 (pairs agreeing on the key)"""
        if key.max() < 4_000_000:  # few combinations: count them directly
            n = np.bincount(key)
            groups = np.nonzero(n)[0]
            n = n[groups]
        else:
            groups, n = np.unique(key, return_counts=True)
        return np.bincount(value_of(groups), weights=n.astype(float) ** 2, minlength=kb)

    def patterns(self, a: str, b, c: str) -> np.ndarray:
        """exact pair counts per value of B (b=None: one value) and pattern, shape (values of B, 4)"""
        xa, xc, kc = self.codes[a].astype(np.int64), self.codes[c].astype(np.int64), self.k[c]
        xb, kb = (np.zeros_like(xa), 1) if b is None else (self.codes[b].astype(np.int64), self.k[b])
        s_ac = self._squares((xa * kb + xb) * kc + xc, lambda k: (k // kc) % kb, kb)
        s_a = self._squares(xa * kb + xb, lambda k: k % kb, kb)
        s_c = self._squares(xb * kc + xc, lambda k: k // kc, kb)
        tot = np.bincount(xb, minlength=kb).astype(float) ** 2
        return np.stack([s_ac, s_a - s_ac, s_c - s_ac, tot - s_a - s_c + s_ac], -1)

    def mi_exact(self, a: str, c: str) -> float:
        key = (min(a, c), max(a, c))
        if key not in self._mi:
            self._mi[key] = float(information(self.patterns(a, None, c))[0][0])
        return self._mi[key]


def cmi_of(q: np.ndarray):
    """CMI (weights: share of pairs), its total Miller-Madow df and variance, from (values of B, 4)"""
    i, df, var = information(q)
    w = q.sum(-1) / q.sum()
    return float((w * i).sum()), float(df.sum()), float((w * w * var).sum())


def corrected_cmi(q: np.ndarray):
    """sampled CMI from (values of B, 4) pattern counts: per value, the plug-in information minus its
    Miller-Madow bias df / (2 N_v), clipped at 0 (with few pairs in a value the correction alone can
    exceed the plug-in value: the clip keeps that from passing as "explained"); weights N_v / N"""
    i, df, var = information(q)
    n = q.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = np.where(n > 0, np.maximum(0.0, i - df / (2.0 * n)), 0.0)
    w = n / n.sum()
    return float((w * ic).sum()), float((w * w * var).sum())


def exact_test(cols: Columns, a: str, b: str, c: str, margin: float = MARGIN) -> dict:
    cmi = cmi_of(cols.patterns(a, b, c))[0]
    mi = cols.mi_exact(a, c)
    d = cmi - margin * mi
    return dict(cmi=cmi, mi=mi, s=cmi / mi if mi > 0 else np.inf, d=d, decision="small" if d < 0 else "large",
                order=cmi / mi if mi > 0 else np.inf, pairs=0, batches=0, how="exact")


# ---------------------------------------------------------------- sequential sampling

def _patterns_of(xa, xc, x, y) -> np.ndarray:
    ea, ec = xa[x] == xa[y], xc[x] == xc[y]
    return np.bincount((~ea) * 2 + (~ec), minlength=4)


def sample_test(cols: Columns, a: str, b: str, c: str, margin: float = MARGIN, devs: float = DEVS, eps: float = EPS,
                seed: int = SEED, cap: int | None = None) -> dict:
    """V1.cmi_sample for one triangle; cap = pairs per stream before switching to exact (default:
    the number of rows)"""
    cap = cols.n if cap is None else cap
    rng = np.random.default_rng([seed, zlib.crc32(f"{a}|{b}|{c}".encode())])
    xa, xc = cols.codes[a], cols.codes[c]
    idx, start, nv = cols.order(b)
    share = nv.astype(float) ** 2
    share /= share.sum()
    kb = len(nv)
    qv, qa = np.zeros((kb, 4)), np.zeros(4)
    total, batch = 0, 0
    while True:
        size = FIRST << batch
        if total + size > cap:
            out = exact_test(cols, a, b, c, margin)
            out.update(pairs=total, batches=batch, how="exact switch")
            return out
        v = rng.choice(kb, size=size, p=share)
        x = idx[start[v] + rng.integers(0, nv[v])]
        y = idx[start[v] + rng.integers(0, nv[v])]
        ea, ec = xa[x] == xa[y], xc[x] == xc[y]
        qv += np.bincount(v * 4 + (~ea) * 2 + (~ec), minlength=4 * kb).reshape(kb, 4)
        qa += _patterns_of(xa, xc, rng.integers(0, cols.n, size), rng.integers(0, cols.n, size))
        total += size
        batch += 1
        cmi, var_c = corrected_cmi(qv)
        mi, var_m = corrected_cmi(qa[None, :])
        d = cmi - margin * mi
        sd = np.sqrt(var_c + margin * margin * var_m)
        s = cmi / mi if mi > 0 else np.inf
        sd_s = np.sqrt(var_c + s * s * var_m) / mi if mi > 0 else np.inf
        measured = mi - devs * np.sqrt(var_m) > 0  # the A-C link itself is measured: a split means something
        res = dict(cmi=cmi, mi=mi, s=s, d=d, sd_d=float(sd), sd_s=float(sd_s), pairs=total, batches=batch, how="sampled")
        if not measured:  # s compares the CMI with the MI: nothing can be decided before the MI is measured
            continue
        if d + devs * sd < 0:
            return dict(res, decision="small", order=s + devs * sd_s)
        if d - devs * sd > 0:
            return dict(res, decision="large", order=s + devs * sd_s)
        if devs * sd_s < eps:
            return dict(res, decision="borderline", order=s + devs * sd_s)


# ---------------------------------------------------------------- splitting

def find_splits(graph: nx.Graph, cols: Columns, method: str, margin: float = MARGIN, rule: str = "stable", levels: int = LEVELS,
                **kw):
    """Test every triangle of the base graph, then remove the explained A-C edges.
    rule "stable" (PC-stable style): every removal is decided on the base graph, so an edge is not
      kept just because an earlier split broke its triangle. A-C is removed if some B explains it,
      unless B's own edge to A or to C is explained by the triangle's third column with a better
      (smaller) score: then the three columns explain each other (near-duplicates, functional
      dependencies both ways) and only the best explained edge of the triangle goes, so they
      become a chain instead of falling apart.
    rule "sequential": best explained first, each only while its triangle still exists."""
    test = method if callable(method) else exact_test if method == "exact" else sample_test  # or a test function
    tests = []
    for a, c in graph.edges:
        for b in sorted(nx.common_neighbors(graph, a, c)):
            tests.append(dict(a=a, b=b, c=c, level=1, **test(cols, a, b, c, margin, **kw)))
    explained = [t for t in tests if t["decision"] == "small"]
    g, splits = graph.copy(), []
    if rule == "sequential":
        for t in sorted(explained, key=lambda t: t["order"]):
            a, b, c = t["a"], t["b"], t["c"]
            if g.has_edge(a, c) and g.has_edge(a, b) and g.has_edge(b, c):
                g.remove_edge(a, c)
                splits.append(t)
        return g, splits, tests
    score = {(frozenset((t["a"], t["c"])), t["b"]): t["order"] for t in explained}  # edge explained by a column
    for t in sorted(explained, key=lambda t: t["order"]):
        a, b, c = t["a"], t["b"], t["c"]
        if not g.has_edge(a, c):
            continue  # already removed through a better explanation
        mine = (t["order"], tuple(sorted((a, c))))  # ties (e.g. s = 0 both ways) broken by the columns' names
        rivals = [(score.get((frozenset(e), x)), tuple(sorted(e))) for e, x in (((a, b), c), ((b, c), a))]
        if any(r[0] is not None and r < mine for r in rivals):
            continue  # B-A or B-C is better explained by the third column: the triangle keeps A-C
        g.remove_edge(a, c)
        splits.append(t)
    if levels >= 2:
        g, more, tests2 = level_two(g, {frozenset((t["a"], t["c"])) for t in explained}, cols, test, margin, **kw)
        splits += more
        tests += tests2
    return g, splits, tests


def level_two(g1: nx.Graph, explained1: set, cols: Columns, test, margin: float, **kw):
    """Level 2: each edge A-C left after level 1 is tested against every pair (B1, B2) of the common
    neighbours of A and C in the level-1 graph, with the pair as one column. Edges that some single
    column already explains at level 1 (removed, or kept by the duplicate guard) are not tested again.
    Removals decided on the level-1 graph (stable), with the same guard: A-C is kept if an edge
    between B1 or B2 and A (C) is better explained by a pair containing C (A)."""
    by_pair = defaultdict(list)
    for e in g1.edges:
        a, c = sorted(e)
        if frozenset((a, c)) in explained1:
            continue
        for b1, b2 in itertools.combinations(sorted(nx.common_neighbors(g1, a, c)), 2):
            by_pair[(b1, b2)].append((a, c))
    tests = []
    for (b1, b2), edges in sorted(by_pair.items()):  # each pair column built once
        name = cols.pair(b1, b2)
        for a, c in edges:
            tests.append(dict(a=a, b=name, c=c, level=2, **test(cols, a, name, c, margin, **kw)))
        cols.forget(name)
    explained = [t for t in tests if t["decision"] == "small"]
    by_edge = defaultdict(list)  # edge -> (columns of the pair, score)
    for t in explained:
        by_edge[frozenset((t["a"], t["c"]))].append((set(t["b"].split(PAIR)), t["order"]))
    g, splits = g1.copy(), []
    for t in sorted(explained, key=lambda t: t["order"]):
        a, c = t["a"], t["c"]
        if not g.has_edge(a, c):
            continue
        mine = (t["order"], (a, c))
        rival = any((score, tuple(sorted((end, x)))) < mine
                    for x in t["b"].split(PAIR) for end, other in ((a, c), (c, a))
                    for cols_, score in by_edge.get(frozenset((end, x)), []) if other in cols_)
        if rival:
            continue
        g.remove_edge(a, c)
        splits.append(t)
    return g, splits, tests


def run(graph: nx.Graph, codes: Dict[str, np.ndarray], method: str, margin: float = MARGIN, rule: str = "stable",
        levels: int = LEVELS, **kw) -> dict:
    """V1.cmi_<method> ("exact" or "sample") on top of a two-sided DIADA graph over integer-coded columns"""
    start = time.perf_counter()
    cols = Columns(codes)
    g, splits, tests = find_splits(graph, cols, method, margin, rule, levels, **kw)
    return dict(graph=g, splits=splits, tests=tests, seconds=time.perf_counter() - start)
