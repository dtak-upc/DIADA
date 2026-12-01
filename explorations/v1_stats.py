"""
V1.odds and V1.cmi: DIADA's dependence graph followed by one step that splits the triangles A-B-C
whose A-C link is explained by B (a transitive dependency), with one of two statistics.

Base graph: diada.core.LIMA (the port of the jar) with the two-sided test
(explorations/v1_two_sided.py: an edge counts if a pattern is significantly rarer OR more common);
base="v0" uses plain V0 instead. Edges: soundness > 4, as in DIADA.

Pair space. As in LIMA, everything is about pairs of rows. For a triangle A-B-C and a value v of B,
take the pairs of rows that both have B = v; each such pair shows one of four patterns:
(A agree, C agree), (A agree, C differ), (A differ, C agree), (A differ, C differ).

The two statistics ("does knowing A's pattern still tell anything about C's pattern once B is fixed?"):
  odds  For each pattern and value v, m_v = log P(C pattern | A pattern, B=v) - log P(C pattern | B=v)
        (the log of how much A's pattern changes the chance of C's pattern). Per pattern, the signed
        average of m_v over the values of B, weighted by precision; the worst of the 4 patterns.
        Reference: the same without B, the largest |m| over all pairs (the A-C link).
        Explained if  |m| + 4 sd  <  margin * link.
  cmi   Per value v, the mutual information between "agree on A" and "agree on C" among the pairs
        with B = v (the 4 patterns' m_v weighted by how often each pattern occurs; never negative);
        averaged over the values of B weighted by their share of pairs: the conditional mutual
        information CMI. Reference: the same without B, the mutual information MI. Statistic
        s = CMI / MI, bias-corrected by the jackknife (information estimates are pushed above 0 by
        noise). Explained if  s + 4 sd  <  margin.
Both: margin 0.2 by default (but 0.2 does not mean the same thing for both: the information grows
roughly with the square of the effect).

Common machinery:
  - Full counts: all pairs of rows, counted exactly from the value combinations that occur (a group
    of n rows sharing some values gives n (n - 1) ordered pairs agreeing on them). No sampling.
  - Row-level uncertainty: the rows are split into BLOCKS random groups; the statistic is recomputed
    leaving out each group (subtracting its counts) and sd is the jackknife standard error.
  - Three outcomes: "small" (explained: split A-C), "large" (surely not explained: keep), "unsure"
    (keep).
  - odds only: a pattern with no pairs on its A side or C side for a value v (e.g. "C differs" when
    B determines C) carries no information there and is skipped; a pattern with no pairs while both
    its sides have some is a real effect, kept with a 0.5 pseudo-count. (cmi needs no rule: an empty
    pattern adds 0 information.)
  - Splits applied best explained first, only while the triangle still exists (so near-duplicate
    columns become a chain instead of falling apart); groups: the largest connected sets of columns
    with no split pair; MN: the union of the groups containing the target.

Nothing under src/diada/ is modified.
"""

from __future__ import annotations

import itertools
import time
from typing import Dict, List, Set

import networkx as nx
import numpy as np
import pandas as pd

from diada.core.dataset_builder import build_soundness_graph
from diada.core.diada_tool import _label_columns, _relatedness_matrix_to_soundness_df
from diada.core.LIMA import DEFAULT_SEED, LIMA, Dataset

BLOCKS = 20
DEVS = 4.0
MARGIN = 0.2
SEED = 0


# ---------------------------------------------------------------- full pair counts

class PairCounts:
    """The columns as integer codes, with a fixed random assignment of rows to BLOCKS groups."""

    def __init__(self, dataset: Dataset):
        self.codes = {c.split("(")[0]: np.ascontiguousarray(v, dtype=np.int64) for c, v in zip(dataset.columns, dataset.values)}
        self.k = {c: int(v.max()) + 1 for c, v in self.codes.items()}
        self.block = np.random.default_rng(SEED).permutation(dataset.size) % BLOCKS

    def _pairs(self, key: np.ndarray, value_of, kb: int) -> np.ndarray:
        """Rows grouped by `key`; per value of B (value_of(key)), the ordered pairs of rows in the
        same group, sum of n (n - 1). Row 0: all rows; row 1 + g: leaving out block g."""
        groups, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        v = value_of(groups)
        full = np.bincount(v, weights=n * (n - 1.0), minlength=kb)
        cells, nb = np.unique(inv * BLOCKS + self.block, return_counts=True)
        gi, g = cells // BLOCKS, cells % BLOCKS
        ng = n[gi]
        lost = ng * (ng - 1.0) - (ng - nb) * (ng - nb - 1.0)
        out = np.empty((1 + BLOCKS, kb))
        out[0] = full
        out[1:] = full - np.bincount(g * kb + v[gi], weights=lost, minlength=BLOCKS * kb).reshape(BLOCKS, kb)
        return out

    def patterns(self, a: str, b, c: str) -> np.ndarray:
        """Pair counts per pattern among the pairs sharing a value of B (b=None: all pairs), shape
        (1 + BLOCKS, values of B, 4), patterns (A=,C=), (A=,C!=), (A!=,C=), (A!=,C!=)."""
        xa, xc, ka, kc = self.codes[a], self.codes[c], self.k[a], self.k[c]
        xb, kb = (np.zeros_like(xa), 1) if b is None else (self.codes[b], self.k[b])
        s_ac = self._pairs((xa * kb + xb) * kc + xc, lambda k: (k // kc) % kb, kb)
        s_a = self._pairs(xa * kb + xb, lambda k: k % kb, kb)
        s_c = self._pairs(xb * kc + xc, lambda k: k // kc, kb)
        tot = self._pairs(xb, lambda k: k, kb)
        return np.stack([s_ac, s_a - s_ac, s_c - s_ac, tot - s_a - s_c + s_ac], -1)


A_SIDE = [[0, 1], [0, 1], [2, 3], [2, 3]]  # patterns with the same A part as pattern i
C_SIDE = [[0, 2], [1, 3], [0, 2], [1, 3]]  # patterns with the same C part


def sides(q: np.ndarray):
    """for pattern counts q[..., 4]: per pattern, its A side, C side and total"""
    a = np.stack([q[..., A_SIDE[i]].sum(-1) for i in range(4)], -1)
    c = np.stack([q[..., C_SIDE[i]].sum(-1) for i in range(4)], -1)
    return a, c, np.repeat(q.sum(-1, keepdims=True), 4, -1)


# ---------------------------------------------------------------- the two statistics

def odds_m(q: np.ndarray):
    """m (log odds of C's pattern given A's pattern vs not) and its precision weight, per value and
    pattern; NaN / 0 where the value carries no information on the pattern"""
    a, c, t = sides(q)
    ok = (a > 0) & (c > 0)
    qq = np.where(q > 0, q, 0.5)
    safe = lambda x: np.where(ok, x, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(ok, np.log(qq) - np.log(safe(a)) - np.log(safe(c)) + np.log(safe(t)), np.nan)
        w = np.where(ok, 1.0 / (1 / qq + 1 / safe(a) + 1 / safe(c) + 1 / safe(t)), 0.0)
    return m, w


def odds_test(pc: PairCounts, a: str, b: str, c: str, margin: float = MARGIN) -> dict:
    m, w = odds_m(pc.patterns(a, b, c))                               # (1 + BLOCKS, values of B, 4)
    with np.errstate(invalid="ignore"):
        avg = np.nansum(m * w, 1) / w.sum(1)                          # (1 + BLOCKS, 4): signed average over B
    ml, _ = odds_m(pc.patterns(a, None, c))
    link = float(np.nanmax(np.abs(ml[0, 0])))
    est, loo = avg[0], avg[1:]
    if np.all(np.isnan(est)):  # B determines A or C: nothing left to explain
        return dict(statistic=0.0, sd=0.0, upper=0.0, lower=0.0, reference=link, threshold=margin * link, decision="small",
                    detail="B determines A or C")
    sd = np.sqrt((BLOCKS - 1) / BLOCKS * np.nansum((loo - np.nanmean(loo, 0)) ** 2, 0))
    upper, lower = np.abs(est) + DEVS * sd, np.abs(est) - DEVS * sd
    i = int(np.nanargmax(upper))
    thr = margin * link
    decision = "small" if upper[i] < thr else "large" if np.nanmax(lower) > thr else "unsure"
    return dict(statistic=float(abs(est[i])), sd=float(sd[i]), upper=float(upper[i]), lower=float(np.nanmax(lower)),
                reference=link, threshold=thr, decision=decision, detail=f"worst pattern {['=/=', '=/!=', '!=/=', '!=/!='][i]}")


def information(q: np.ndarray) -> np.ndarray:
    """mutual information between "agree on A" and "agree on C" (nats), averaged over the values of
    B weighted by their share of pairs: CMI (one value of B: MI). q: (..., values of B, 4)"""
    a, c, t = sides(q)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(q > 0, q / t * np.log(q * t / (a * c)), 0.0)  # P(pattern | v) * m_v; 0 log 0 = 0
    per_value = np.nan_to_num(term.sum(-1))                            # MI within each value of B (>= 0)
    share = t[..., 0] / t[..., 0].sum(-1, keepdims=True)
    return (share * per_value).sum(-1)


def cmi_test(pc: PairCounts, a: str, b: str, c: str, margin: float = MARGIN) -> dict:
    cmi = information(pc.patterns(a, b, c))                           # (1 + BLOCKS,)
    mi = information(pc.patterns(a, None, c))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = cmi / mi
    loo = s[1:]
    s_jk = BLOCKS * s[0] - (BLOCKS - 1) * loo.mean()                    # jackknife bias correction
    sd = float(np.sqrt((BLOCKS - 1) / BLOCKS * ((loo - loo.mean()) ** 2).sum()))
    upper, lower = s_jk + DEVS * sd, s_jk - DEVS * sd
    decision = "small" if upper < margin else "large" if lower > margin else "unsure"
    return dict(statistic=float(s_jk), sd=sd, upper=float(upper), lower=float(lower), reference=float(mi[0]), threshold=margin,
                decision=decision, detail=f"CMI {cmi[0]:.5f} / MI {mi[0]:.5f} nats (plug-in ratio {s[0]:.4f})")


TESTS = {"odds": odds_test, "cmi": cmi_test}


# ---------------------------------------------------------------- splitting and grouping

def find_splits(graph: nx.Graph, pc: PairCounts, statistic: str, margin: float = MARGIN):
    """Test every triangle (edge A-C, B linked to both), then remove A-C for the explained ones, best
    explained (smallest upper bound relative to its threshold) first, only while the triangle exists."""
    test = TESTS[statistic]
    tests = []
    for a, c in graph.edges:
        for b in sorted(nx.common_neighbors(graph, a, c)):
            t = test(pc, a, b, c, margin)
            tests.append(dict(a=a, b=b, c=c, **t, relative_upper=t["upper"] / t["threshold"] if t["threshold"] > 0 else np.inf))
    g, splits = graph.copy(), []
    for t in sorted((t for t in tests if t["decision"] == "small"), key=lambda t: t["relative_upper"]):
        a, b, c = t["a"], t["b"], t["c"]
        if g.has_edge(a, c) and g.has_edge(a, b) and g.has_edge(b, c):
            g.remove_edge(a, c)
            splits.append(t)
    return g, splits, tests


def split_groups(graph: nx.Graph, separated: Set[frozenset]) -> List[List[str]]:
    """the largest sets of columns connected through `graph` with no separated pair in them"""
    pieces = set()
    for component in nx.connected_components(graph):
        ok = nx.Graph()
        ok.add_nodes_from(component)
        ok.add_edges_from((x, y) for x, y in itertools.combinations(sorted(component), 2) if frozenset((x, y)) not in separated)
        for clique in nx.find_cliques(ok):
            pieces.update(frozenset(p) for p in nx.connected_components(graph.subgraph(clique)))
    maximal = [p for p in pieces if not any(p < q for q in pieces)]
    return sorted((sorted(p) for p in maximal), key=lambda x: (-len(x), x))


def target_dataset(groups: List[List[str]], target: str) -> List[str]:
    hit = [g for g in groups if target in g]
    return sorted(set().union(*hit)) if hit else [target]


# ---------------------------------------------------------------- one run

def base_graph(df: pd.DataFrame, base: str = "two-sided", seed: int = DEFAULT_SEED, num_buckets: int = 10):
    """DIADA's dependence graph (V0, or LIMA with the two-sided test) and its dataset, on df as DIADA
    labels it"""
    from v1_two_sided import TwoSidedLIMA
    ds = Dataset.from_frame(_label_columns(df.copy(), num_buckets))
    lima = (TwoSidedLIMA if base == "two-sided" else LIMA)(ds, seed=seed)
    g = build_soundness_graph(_relatedness_matrix_to_soundness_df(lima.run(), ds.columns), threshold=4)
    g.add_nodes_from(c.split("(")[0] for c in ds.columns)
    return g, ds


def run(df: pd.DataFrame, statistic: str, base: str = "two-sided", seed: int = DEFAULT_SEED, margin: float = MARGIN,
        num_buckets: int = 10) -> Dict:
    """V1.<statistic> on df: the base graph, the triangle tests, the splits, the groups, the times."""
    t0 = time.perf_counter()
    graph, ds = base_graph(df, base, seed, num_buckets)
    t1 = time.perf_counter()
    g, splits, tests = find_splits(graph, PairCounts(ds), statistic, margin)
    groups = split_groups(g, {frozenset((t["a"], t["c"])) for t in splits})
    t2 = time.perf_counter()
    return dict(statistic=statistic, base=graph, graph=g, splits=splits, tests=tests, groups=groups,
                seconds_base=t1 - t0, seconds_test=t2 - t1)
