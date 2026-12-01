"""
V2 and V3 with FULL COUNTS: every test is computed on all pairs of rows exactly, from the
three-column contingency table, with a row-level uncertainty.

Same question, statistic, margin and decisions as explorations/v2_split.py / v3_split.py:
  "once B is known, is A related to C?"  For each value v of B and each (A agree/differ, C
  agree/differ) pattern, on the pairs of rows that both have B = v:
      m_v = log P(C pattern | A pattern, B = v) - log P(C pattern | B = v)
  combined over the values of B with precision weights; the worst of the 4 patterns;
  V2 (triangles): B explains A-C if |m| + 4 sd < 0.2 * link(A, C)
  V3 (open paths): A, C unrelated given B if |m| + 4 sd < 0.2 * min(link(A, B), link(B, C))
  "unsure" keeps; splits applied best explained first while the triangle exists; V2/V3 groups.

What changes:
  - Full counts. A group of n rows sharing their values of some columns gives n (n - 1) ordered
    pairs that agree on those columns, so the number of pairs in each pattern comes from the counts
    of the value combinations that occur (kept sparse): one pass over the rows per test, however
    many pairs there are. No sampling.
  - Row-level uncertainty. The rows are split into BLOCKS groups (a fixed random assignment); m is
    recomputed leaving out each group (subtracting its table) and sd is the jackknife standard
    error. It reflects which rows the data happens to contain, which the Beta variance of pair
    counts did not (explorations/ground_truth_bnlearn.py found confident wrong decisions from that).
  - Empty patterns. When a pattern's "A side" or "C side" has no pairs for a value v (e.g. "C
    differs" when B determines C), that value carries no information on that pattern and is
    skipped, instead of being scored through the Beta prior (which made every functional
    dependency look unexplained, explorations/ground_truth_fd.py). When the pattern itself has no
    pairs but both sides do, it is a real effect, kept with a 0.5 pseudo-count.
  - The A-C link (the margin's reference) is also counted exactly; its own uncertainty is not used.

Nothing under src/diada/ is modified.
"""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from typing import Dict

import networkx as nx
import numpy as np

from v2_split import DEVS, EXPLAINED, split_groups

BLOCKS = 20
SEED = 0


class FullCounts:
    """The columns of a LIMA run as integer codes, with a fixed assignment of rows to blocks. Counts
    are kept sparse (only the value combinations that occur), so columns with many values are fine."""

    def __init__(self, lima):
        ds = lima.dataset
        self.codes = {c.split("(")[0]: np.ascontiguousarray(v, dtype=np.int64) for c, v in zip(ds.columns, ds.values)}
        self.k = {c: int(v.max()) + 1 for c, v in self.codes.items()}
        self.block = np.random.default_rng(SEED).permutation(ds.size) % BLOCKS
        self._links: Dict[frozenset, float] = {}

    def pair_sums(self, key: np.ndarray, value_of, kb: int) -> np.ndarray:
        """For rows grouped by `key` (value_of(key) = the group's value of B): per value of B, the
        number of ordered pairs of rows in the same group, sum of n (n - 1); row 0 on all rows, row
        1 + g leaving out block g. Shape (1 + BLOCKS, kb)."""
        groups, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        v = value_of(groups)
        full = np.bincount(v, weights=n * (n - 1.0), minlength=kb)
        cells, nb = np.unique(inv * BLOCKS + self.block, return_counts=True)
        gi, g = cells // BLOCKS, cells % BLOCKS
        ng = n[gi]
        lost = ng * (ng - 1.0) - (ng - nb) * (ng - nb - 1.0)  # pairs that disappear when block g is left out
        out = np.empty((1 + BLOCKS, kb))
        out[0] = full
        out[1:] = full - np.bincount(g * kb + v[gi], weights=lost, minlength=BLOCKS * kb).reshape(BLOCKS, kb)
        return out

    def sums(self, a: str, b, c: str):
        """(s_ac, s_a, s_c, tot), each (1 + BLOCKS, values of B): pairs agreeing on A and C, on A, on
        C, and all pairs, among the pairs of rows that share a value of B (b=None: all pairs)."""
        xa, xc = self.codes[a], self.codes[c]
        ka, kc = self.k[a], self.k[c]
        xb, kb = (np.zeros_like(xa), 1) if b is None else (self.codes[b], self.k[b])
        return (self.pair_sums((xa * kb + xb) * kc + xc, lambda k: (k // kc) % kb, kb),
                self.pair_sums(xa * kb + xb, lambda k: k % kb, kb),
                self.pair_sums(xb * kc + xc, lambda k: k // kc, kb),
                self.pair_sums(xb, lambda k: k, kb))

    def link(self, a: str, c: str) -> float:
        key = frozenset((a, c))
        if key not in self._links:
            m, _ = pattern_effects(*(x[0] for x in self.sums(a, None, c)))
            self._links[key] = float(np.nanmax(np.abs(m)))
        return self._links[key]


def pattern_effects(s_ac, s_a, s_c, tot):
    """Per value v of B and pattern i (order of v2_split.PATTERNS): m[..., v, i] and its weight
    (NaN / 0 where v has no information on the pattern)."""
    q = np.stack([s_ac, s_a - s_ac, s_c - s_ac, tot - s_a - s_c + s_ac], -1)            # pattern
    a_side = np.stack([s_a, s_a, tot - s_a, tot - s_a], -1)                               # same A part
    c_side = np.stack([s_c, tot - s_c, s_c, tot - s_c], -1)                               # same C part
    total = np.stack([tot] * 4, -1)
    ok = (a_side > 0) & (c_side > 0)
    qq = np.where(q > 0, q, 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(ok, np.log(qq) - np.log(np.where(ok, a_side, 1)) - np.log(np.where(ok, c_side, 1)) + np.log(np.where(ok, total, 1)), np.nan)
        w = np.where(ok, 1.0 / (1 / qq + 1 / np.where(ok, a_side, 1) + 1 / np.where(ok, c_side, 1) + 1 / np.where(ok, total, 1)), 0.0)
    return m, w


def effect_given(fc: FullCounts, a: str, b: str, c: str) -> dict:
    m, w = pattern_effects(*fc.sums(a, b, c))                      # (1 + BLOCKS, values of B, 4)
    with np.errstate(invalid="ignore"):
        comb = np.nansum(m * w, 1) / w.sum(1)                      # (1 + BLOCKS, 4): combined over the values of B
    est, loo = comb[0], comb[1:]
    if np.all(np.isnan(est)):
        return dict(upper=0.0, lower=0.0, m=0.0, z=0.0, pattern=None)  # B determines A or C: nothing left to explain
    se = np.sqrt((BLOCKS - 1) / BLOCKS * np.nansum((loo - np.nanmean(loo, 0)) ** 2, 0))
    upper, lower = np.abs(est) + DEVS * se, np.abs(est) - DEVS * se
    i = int(np.nanargmax(upper))
    return dict(upper=float(upper[i]), lower=float(np.nanmax(lower)), m=float(est[i]),
                z=float(est[i] / se[i]) if se[i] > 0 else float("inf"),
                pattern=("=" if i < 2 else "!=") + "/" + ("=" if i % 2 == 0 else "!="))


def _record(fc, a, b, c, kind) -> dict:
    ref = fc.link(a, c) if kind == "triangle" else min(fc.link(a, b), fc.link(b, c))
    e = effect_given(fc, a, b, c)
    bound = (1 - EXPLAINED) * ref
    small, large = e["upper"] < bound, e["lower"] > bound
    share = (lambda x: round(x / ref, 3) if ref > 0 else float("inf"))
    out = dict(a=a, b=b, c=c, kind=kind, reference=round(ref, 4), m_given_b=round(e["m"], 4), share_upper=share(e["upper"]),
               share_lower=share(e["lower"]), worst_pattern=e["pattern"], decision="small" if small else "large" if large else "unsure")
    if kind == "triangle":
        out["explained"] = small
    else:
        out.update(unrelated=small, interaction=large)
    return out


def find_splits(graph: nx.Graph, fc: FullCounts):
    tests = [_record(fc, a, b, c, "triangle") for a, c in graph.edges for b in sorted(nx.common_neighbors(graph, a, c))]
    g, splits = graph.copy(), []
    for t in sorted((t for t in tests if t["explained"]), key=lambda t: t["share_upper"]):
        a, b, c = t["a"], t["b"], t["c"]
        if g.has_edge(a, c) and g.has_edge(a, b) and g.has_edge(b, c):
            g.remove_edge(a, c)
            splits.append(t)
    return g, splits, tests


def find_separations(graph: nx.Graph, already: set, fc: FullCounts):
    tests, by_pair = [], defaultdict(list)
    for b in sorted(graph.nodes):
        for a, c in itertools.combinations(sorted(graph.neighbors(b)), 2):
            if graph.has_edge(a, c) or frozenset((a, c)) in already:
                continue
            t = _record(fc, a, b, c, "open")
            tests.append(t)
            by_pair[frozenset((a, c))].append(t)
    separated = [dict(a=sorted(k)[0], c=sorted(k)[1], middles=[t["b"] for t in ts], share_upper=max(t["share_upper"] for t in ts))
                 for k, ts in by_pair.items() if all(t["unrelated"] for t in ts)]
    return separated, tests


def run_v2(lima, graph: nx.Graph) -> dict:
    """V2 alone with full counts on top of a V1 run (its LIMA object and DIADA graph)."""
    start = time.perf_counter()
    fc = FullCounts(lima)
    g2, splits, tests = find_splits(graph, fc)
    groups = split_groups(g2, {frozenset((t["a"], t["c"])) for t in splits})
    return dict(graph=g2, splits=splits, tests=tests, groups=groups, seconds=time.perf_counter() - start)


def run_v2_v3(lima, graph: nx.Graph) -> dict:
    """V2 and V3 with full counts on top of a V1 run (its LIMA object and DIADA graph)."""
    start = time.perf_counter()
    fc = FullCounts(lima)
    g2, splits, tests = find_splits(graph, fc)
    sep2 = {frozenset((t["a"], t["c"])) for t in splits}
    groups2 = split_groups(g2, sep2)
    mid = time.perf_counter()
    separated, open_tests = find_separations(g2, sep2, fc)
    groups3 = split_groups(g2, sep2 | {frozenset((t["a"], t["c"])) for t in separated})
    end = time.perf_counter()
    return dict(v2=dict(graph=g2, splits=splits, tests=tests, groups=groups2, seconds=mid - start),
                v3=dict(graph=g2, splits=splits, tests=tests, separated=separated, open_tests=open_tests, groups=groups3,
                        seconds=end - start))
