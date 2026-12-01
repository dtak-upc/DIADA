"""
V2 and V3 with a SEQUENTIAL test: each triangle (V2) or open path (V3) is tested on as many pairs
of rows as it needs to be decided, in the way LIMA samples, instead of on one fixed sample of 2^20
pairs (explorations/v2_split.py, explorations/v3_split.py).

What stays the same: the question and the statistic. For a triangle A-B-C, "does B explain A-C?":
among pairs whose two rows share a value v of B, m_v = log P(C pattern | A pattern, B=v) -
log P(C pattern | B=v); the values of B combined with precision weights; the reference is the A-C
link over all pairs (V3: the weaker link of the path, min(A-B, B-C)); the margin is 20% of it;
confidence DEVS = 4 standard deviations. The grouping is V2's/V3's.

What changes: how many pairs a test uses.
  - One stream of pairs per run, drawn with LIMA's sampler (Java's SplittableRandom) and LIMA's
    seed, in LIMA's batch sizes (100 * 2^b): its first pairs are the pairs LIMA itself sampled, and
    it goes on from there (fresh=True draws an independent stream instead).
  - Every test looks at the first SIZES[0] pairs, then at twice as many, and so on (SIZES), and
    stops as soon as its decision is certain:
        upper = max over the 4 patterns of |m| + 4 sd    <  margin   ->  explained (V3: unrelated)
        lower = max over the 4 patterns of |m| - 4 sd    >  margin   ->  surely not (V3: related)
    otherwise it takes more pairs, up to SIZES[-1]; still undecided there -> "unsure" -> keep, as
    before.
  - Giving up early (give_up=True): the interval's half-width shrinks like 1/sqrt(pairs), so from
    GIVE_UP_FROM pairs on, each round projects the interval at SIZES[-1] (current estimates, widths
    scaled by sqrt(n / SIZES[-1])); if even that interval would still contain the margin, the test
    stops now as "unsure" (keep). Before GIVE_UP_FROM the estimates are too noisy to project.
  - Counts are kept per test and per column pair and only the new pairs are added at each step, so
    a test costs the pairs it used, and pairs are shared by all tests.

Looking at the data after every doubling (at most len(SIZES) = 11 times per test, each a two-sided
check at 4 sd, about 6e-5) keeps the chance of a wrong decision per test below about 1e-3 (a union
bound), without any further correction.

The margin uses the link estimated on the same pairs, as in the fixed version (its own uncertainty
is not added). Nothing under src/diada/ is modified.
"""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from typing import Dict, List

import networkx as nx
import numpy as np

from diada.core.LIMA.java_random import JavaSplittableRandom
from v2_split import DEVS, EXPLAINED, PATTERNS, TEST_STREAM, lima_m, split_groups

K_MIN, K_MAX = 8, 18
SIZES = [100 * ((1 << k) - 1) for k in range(K_MIN, K_MAX + 1)]  # LIMA's first k batches: 25,500 ... 26,214,300 pairs
GIVE_UP_FROM = SIZES[5]  # 819,100 pairs
A_SIDE = [[j for j, q in enumerate(PATTERNS) if q[0] == p[0]] for p in PATTERNS]  # patterns with the same A part
C_SIDE = [[j for j, q in enumerate(PATTERNS) if q[1] == p[1]] for p in PATTERNS]  # patterns with the same C part


class PairStream:
    """A growing sample of row pairs drawn in LIMA's batches, with per-column agree arrays and
    per-column-pair pattern counts extended on demand."""

    def __init__(self, lima, fresh: bool = False):
        ds = lima.dataset
        self.size = ds.size
        self.rng = JavaSplittableRandom(lima.seed ^ TEST_STREAM if fresh else lima.seed)
        self.x, self.y = np.empty(0, np.int32), np.empty(0, np.int32)
        self.batches = 0
        self.values = {c.split("(")[0]: v for c, v in zip(ds.columns, ds.values)}
        self._agree: Dict[str, np.ndarray] = {}
        self._links: Dict[tuple, dict] = {}

    def ensure(self, n: int) -> None:
        xs, ys, total = [self.x], [self.y], len(self.x)
        while total < n:
            b = 100 * (1 << min(self.batches, 20))
            x, y = self.rng.pairs(b, self.size)
            xs.append(x)
            ys.append(y)
            total += b
            self.batches += 1
        if len(xs) > 1:
            self.x, self.y = np.concatenate(xs), np.concatenate(ys)

    def agree(self, col: str, n: int) -> np.ndarray:
        """whether each of the first n pairs agrees on col"""
        have = self._agree.get(col, np.empty(0, bool))
        if len(have) < n:
            self.ensure(n)
            v, lo = self.values[col], len(have)
            have = np.concatenate([have, v[self.x[lo:n]] == v[self.y[lo:n]]])
            self._agree[col] = have
        return have[:n]

    def pattern(self, a: str, c: str, lo: int, hi: int) -> np.ndarray:
        """per pair in [lo, hi), the index in PATTERNS of its (A agrees, C agrees) pattern"""
        return 2 * (~self.agree(a, hi)[lo:hi]).astype(np.int8) + (~self.agree(c, hi)[lo:hi]).astype(np.int8)

    def link(self, a: str, c: str, n: int) -> float:
        """the A-C link on the first n pairs: largest |log P(C pattern | A pattern) - log P(C pattern)|
        (symmetric in A and C)"""
        key = tuple(sorted((a, c)))
        cached = self._links.setdefault(key, {0: np.zeros(4)})  # pattern counts on the first n' pairs, per n'
        if n not in cached:
            start = max(m for m in cached if m < n)
            cached[n] = cached[start] + np.bincount(self.pattern(*key, start, n), minlength=4)
        k = cached[n]
        return max(abs(lima_m(k[A_SIDE[i]].sum(), k[i], n, k[C_SIDE[i]].sum(), n)[0]) for i in range(4))


class SequentialTest:
    """One test, "once B is known, is A related to C?", on a growing number of pairs.
    kind "triangle" (V2: margin from the A-C link) or "open" (V3: margin from min(A-B, B-C))."""

    def __init__(self, stream: PairStream, a: str, b: str, c: str, kind: str, give_up: bool = False):
        self.s, self.a, self.b, self.c, self.kind, self.give_up = stream, a, b, c, kind, give_up
        self.gave_up = False
        self.nb = int(stream.values[b].max()) + 1
        self.counts = np.zeros((self.nb, 4))
        self.n = 0
        self.decision = None  # "small" (explained / unrelated), "large" (surely not), "unsure"

    def advance(self, n: int) -> None:
        s, lo = self.s, self.n
        on_b = np.flatnonzero(s.agree(self.b, n)[lo:n])
        vals = s.values[self.b][s.x[on_b + lo]].astype(np.int64)
        pat = s.pattern(self.a, self.c, lo, n)[on_b]
        self.counts += np.bincount(vals * 4 + pat, minlength=self.nb * 4).reshape(self.nb, 4)
        self.n = n
        self.ref = s.link(self.a, self.c, n) if self.kind == "triangle" else \
            min(s.link(self.a, self.b, n), s.link(self.b, self.c, n))
        present = [v for v in range(self.nb) if self.counts[v].sum() > 0]
        uppers, lowers, ms, zs, sds = [], [], [], [], []
        for i in range(4):
            m_v, w_v = [], []
            for v in present:
                row = self.counts[v]
                m, var = lima_m(row[A_SIDE[i]].sum(), row[i], row.sum(), row[C_SIDE[i]].sum(), n)
                m_v.append(m)
                w_v.append(1.0 / var)
            m_v, w_v = np.array(m_v), np.array(w_v)
            m, sd = float((m_v * w_v).sum() / w_v.sum()), float(1.0 / np.sqrt(w_v.sum()))
            uppers.append(abs(m) + DEVS * sd)
            lowers.append(abs(m) - DEVS * sd)
            ms.append(m)
            sds.append(sd)
            zs.append(m / sd)
        worst = int(np.argmax(uppers))
        self.upper, self.lower, self.m, self.z = uppers[worst], max(lowers), ms[worst], zs[worst]
        self.pattern_name = ("=" if PATTERNS[worst][0] else "!=") + "/" + ("=" if PATTERNS[worst][1] else "!=")
        bound = (1 - EXPLAINED) * self.ref
        if self.upper < bound:
            self.decision = "small"
        elif self.lower > bound:
            self.decision = "large"
        elif n >= SIZES[-1]:
            self.decision = "unsure"
        elif self.give_up and n >= GIVE_UP_FROM:
            shrink = np.sqrt(n / SIZES[-1])
            upper_cap = max(abs(m) + DEVS * sd * shrink for m, sd in zip(ms, sds))
            lower_cap = max(abs(m) - DEVS * sd * shrink for m, sd in zip(ms, sds))
            if not (upper_cap < bound or lower_cap > bound):
                self.decision, self.gave_up = "unsure", True

    def record(self) -> dict:
        share = (lambda x: round(x / self.ref, 3) if self.ref > 0 else float("inf"))
        out = dict(a=self.a, b=self.b, c=self.c, kind=self.kind, pairs=self.n, decision=self.decision, gave_up=self.gave_up,
                   reference=round(self.ref, 4), m_given_b=round(self.m, 4), share_upper=share(self.upper),
                   share_lower=share(self.lower), worst_pattern=self.pattern_name, values_of_b=self.nb)
        if self.kind == "triangle":
            out["explained"] = self.decision == "small"
        else:
            out.update(unrelated=self.decision == "small", interaction=self.decision == "large")
        return out


def run_tests(tests: List[SequentialTest]) -> None:
    for n in SIZES:
        live = [t for t in tests if t.decision is None]
        if not live:
            break
        for t in live:
            t.advance(n)


def find_splits(graph: nx.Graph, stream: PairStream, give_up: bool = False):
    """V2: test every triangle sequentially, then apply the splits from the best explained up while
    the triangle still exists (as in v2_split.find_splits)."""
    tests = [SequentialTest(stream, a, b, c, "triangle", give_up) for a, c in graph.edges
             for b in sorted(nx.common_neighbors(graph, a, c))]
    run_tests(tests)
    records = [t.record() for t in tests]
    g, splits = graph.copy(), []
    for t in sorted((t for t in records if t["explained"]), key=lambda t: t["share_upper"]):
        a, b, c = t["a"], t["b"], t["c"]
        if g.has_edge(a, c) and g.has_edge(a, b) and g.has_edge(b, c):
            g.remove_edge(a, c)
            splits.append(t)
    return g, splits, records


def find_separations(graph: nx.Graph, already: set, stream: PairStream, give_up: bool = False):
    """V3: test every open path V2 left sequentially; a pair is separated if every middle column
    shows its ends unrelated (as in v3_split.find_separations)."""
    tests = []
    for b in sorted(graph.nodes):
        for a, c in itertools.combinations(sorted(graph.neighbors(b)), 2):
            if not graph.has_edge(a, c) and frozenset((a, c)) not in already:
                tests.append(SequentialTest(stream, a, b, c, "open", give_up))
    run_tests(tests)
    records = [t.record() for t in tests]
    by_pair = defaultdict(list)
    for t in records:
        by_pair[frozenset((t["a"], t["c"]))].append(t)
    separated = [dict(a=sorted(k)[0], c=sorted(k)[1], middles=[t["b"] for t in ts], share_upper=max(t["share_upper"] for t in ts))
                 for k, ts in by_pair.items() if all(t["unrelated"] for t in ts)]
    return separated, records


def run_v2_v3(lima, graph: nx.Graph, fresh: bool = False, give_up: bool = False) -> dict:
    """V2 and V3 with sequential tests on top of a V1 run (its LIMA object and DIADA graph), sharing
    one stream of pairs."""
    start = time.perf_counter()
    stream = PairStream(lima, fresh=fresh)
    g2, splits, tests = find_splits(graph, stream, give_up)
    sep2 = {frozenset((t["a"], t["c"])) for t in splits}
    groups2 = split_groups(g2, sep2)
    mid = time.perf_counter()
    pairs_v2 = len(stream.x)
    separated, open_tests = find_separations(g2, sep2, stream, give_up)
    groups3 = split_groups(g2, sep2 | {frozenset((t["a"], t["c"])) for t in separated})
    end = time.perf_counter()
    return dict(v2=dict(graph=g2, splits=splits, tests=tests, groups=groups2, seconds=mid - start, pairs_drawn=pairs_v2),
                v3=dict(graph=g2, splits=splits, tests=tests, separated=separated, open_tests=open_tests, groups=groups3,
                        seconds=end - start, pairs_drawn=len(stream.x)))
