"""
Triangle breaking: remove a link of DIADA's graph when a third column explains it (CF3 at one conditioning column),
always explaining the weaker link by the stronger ones. Used before organize.py.

  1. candidates (no data pass)  a link A-C is a candidate if some column B is linked to both with stronger links:
                                z(A, B) > z(A, C) and z(B, C) > z(A, C) (the data processing inequality of ARACNE,
                                Margolin et al. 2006, on DIADA's scores); its explainers are those B, strongest
                                first (by min(z(A, B), z(B, C))), at most MAX_EXPLAINERS of them
  2. test (the data)            A-C is explained by B if CMI(A; C | B) < MARGIN * MI(A; C), with the decision cascade
                                of explorations/cf3_cascade.py, reimplemented on the 10-bucket codes:
                                  shortcut  B determines A or C exactly: explained
                                  sample    tables of >= MIN_ROWS_TO_SAMPLE rows: one shared sample of SAMPLE rows,
                                            Miller-Madow estimates, if it has >= PER_CELL rows per cell (kA * kB * kC)
                                  full      all rows, Miller-Madow, if they have >= PER_CELL rows per cell
                                  shuffle   all rows, plug-in estimates minus their mean over SHUFFLES shuffles of C
                                            (within each value of B for the CMI)
  3. remove                     every link explained by one of its explainers, all decided on the original graph
                                (PC-stable: the order of the tests does not matter)
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

LAST_REMOVED = {}  # the last prune() call's removed links: frozenset((a, c)) -> the column that explained it
MARGIN, SAMPLE, MIN_ROWS_TO_SAMPLE, PER_CELL, SHUFFLES, MAX_EXPLAINERS = 0.2, 20_000, 40_000, 20, 3, 3


def _combine(*cols):
    out = np.zeros(len(cols[0]), np.int64)
    for c in cols:
        out = out * (int(c.max()) + 1) + c
    return out


def _entropy(x: np.ndarray, mm: bool) -> float:
    _, n = np.unique(x, return_counts=True)
    p = n / n.sum()
    h = -float((p * np.log(p)).sum())
    return h + ((len(n) - 1) / (2 * n.sum()) if mm else 0.0)


def _mi(a, c, mm):
    return _entropy(a, mm) + _entropy(c, mm) - _entropy(_combine(a, c), mm)


def _cmi(a, c, b, mm):
    return (_entropy(_combine(a, b), mm) + _entropy(_combine(c, b), mm) - _entropy(_combine(a, b, c), mm)
            - _entropy(b, mm))


class Tester:
    """the cascade on integer codes (one array per column)"""

    def __init__(self, codes: dict, seed: int = 0):
        self.codes = {k: np.asarray(v, np.int64) - np.asarray(v, np.int64).min() for k, v in codes.items()}
        self.k = {c: len(np.unique(v)) for c, v in self.codes.items()}
        self.n = len(next(iter(self.codes.values())))
        self.rng = np.random.default_rng(seed)
        self.sample = self.rng.choice(self.n, SAMPLE, replace=False) if self.n >= MIN_ROWS_TO_SAMPLE else None
        self.functional = {}
        self.cache = {}
        self.stages = {"shortcut": 0, "sample": 0, "full": 0, "shuffle": 0}

    def determines(self, b, c) -> bool:
        if (b, c) not in self.functional:
            self.functional[(b, c)] = len(np.unique(_combine(self.codes[b], self.codes[c]))) == self.k[b]
        return self.functional[(b, c)]

    def mi(self, a, c) -> float:
        """MI(A; C) with the same cascade (no shortcut): Miller-Madow on the sample or all rows if they have
        PER_CELL rows per cell, else plug-in minus its mean over SHUFFLES shuffles of C"""
        key = ("mi",) + tuple(sorted((a, c)))
        if key in self.cache:
            return self.cache[key]
        cells = self.k[a] * self.k[c]
        out = None
        for rows in ((self.sample,) if self.sample is not None else ()) + (None,):
            m = len(rows) if rows is not None else self.n
            if m / cells >= PER_CELL:
                A, C = (self.codes[x] if rows is None else self.codes[x][rows] for x in (a, c))
                out = max(0.0, _mi(A, C, True))
                break
        if out is None:
            A, C = self.codes[a], self.codes[c]
            null = sum(_mi(A, C[self.rng.permutation(self.n)], False) for _ in range(SHUFFLES)) / SHUFFLES
            out = max(0.0, _mi(A, C, False) - null)
        self.cache[key] = out
        return out

    def entropy(self, a) -> float:
        """H(A), Miller-Madow, on all rows"""
        key = ("h", a)
        if key not in self.cache:
            self.cache[key] = _entropy(self.codes[a], True)
        return self.cache[key]

    def nmi(self, a, c) -> float:
        """MI(A; C) / min(H(A), H(C)), clipped to [0, 1]: 1 = one column determines the other"""
        h = min(self.entropy(a), self.entropy(c))
        return 0.0 if h <= 0 else min(1.0, max(0.0, self.mi(a, c) / h))

    def cmi(self, a, c, b) -> float:
        """CMI(A; C | B) with the cascade: 0 if B determines A or C, else as in explained()"""
        key = ("cmi", a, c, b) if a < c else ("cmi", c, a, b)
        if key in self.cache:
            return self.cache[key]
        if self.determines(b, c) or self.determines(b, a):
            out = 0.0
        else:
            cells = self.k[a] * self.k[b] * self.k[c]
            out = None
            for rows in ((self.sample,) if self.sample is not None else ()) + (None,):
                m = len(rows) if rows is not None else self.n
                if m / cells >= PER_CELL:
                    A, B, C = (self.codes[x] if rows is None else self.codes[x][rows] for x in (a, b, c))
                    out = max(0.0, _cmi(A, C, B, True))
                    break
            if out is None:
                A, B, C = self.codes[a], self.codes[b], self.codes[c]
                order = np.argsort(B, kind="stable")
                bounds = np.flatnonzero(np.diff(B[order])) + 1
                null = 0.0
                for _ in range(SHUFFLES):
                    Cs = C.copy()
                    for seg in np.split(order, bounds):
                        Cs[seg] = C[seg][self.rng.permutation(len(seg))]
                    null += _cmi(A, Cs, B, False) / SHUFFLES
                out = max(0.0, _cmi(A, C, B, False) - null)
        self.cache[key] = out
        return out

    def explained(self, a, c, b) -> bool:
        if self.determines(b, c) or self.determines(b, a):
            self.stages["shortcut"] += 1
            return True
        cells = self.k[a] * self.k[b] * self.k[c]
        for rows, stage in ((self.sample, "sample"), (None, "full")):
            if stage == "sample" and rows is None:
                continue
            m = len(rows) if rows is not None else self.n
            if m / cells >= PER_CELL:
                A, B, C = (self.codes[x] if rows is None else self.codes[x][rows] for x in (a, b, c))
                self.stages[stage] += 1
                cmi, mi = _cmi(A, C, B, True), _mi(A, C, True)
                return mi <= 0 or cmi < MARGIN * mi
        A, B, C = self.codes[a], self.codes[b], self.codes[c]
        cmi, mi = _cmi(A, C, B, False), _mi(A, C, False)
        order = np.argsort(B, kind="stable")
        bounds = np.flatnonzero(np.diff(B[order])) + 1
        cmi0 = mi0 = 0.0
        for _ in range(SHUFFLES):
            Cs = C.copy()
            for seg in np.split(order, bounds):  # C shuffled within each value of B
                Cs[seg] = C[seg][self.rng.permutation(len(seg))]
            cmi0 += _cmi(A, Cs, B, False) / SHUFFLES
            mi0 += _mi(A, C[self.rng.permutation(self.n)], False) / SHUFFLES
        cmi, mi = max(0.0, cmi - cmi0), max(0.0, mi - mi0)
        self.stages["shuffle"] += 1
        return mi <= 0 or cmi < MARGIN * mi


def prune(edges: pd.DataFrame, codes: dict, margin: float = None, max_explainers: int = None) -> tuple[pd.DataFrame, dict]:
    """edges (a, b, z) -> the edges left, and statistics (candidates, tests, removed, stages, seconds); margin and
    max_explainers default to MARGIN and MAX_EXPLAINERS"""
    global MARGIN
    margin = MARGIN if margin is None else margin
    max_explainers = MAX_EXPLAINERS if max_explainers is None else max_explainers
    saved, MARGIN = MARGIN, margin
    t0 = time.perf_counter()
    z = {frozenset((a, b)): float(s) for a, b, s in zip(edges.a, edges.b, edges.z)}
    N = {}
    for e in z:
        a, b = tuple(e)
        N.setdefault(a, set()).add(b)
        N.setdefault(b, set()).add(a)
    tester = Tester(codes)
    LAST_REMOVED.clear()
    removed, tests, candidates = set(), 0, 0
    for e, ze in z.items():
        a, c = tuple(e)
        # strictly stronger, ties broken by the columns' names (so one of two equal links can be explained away)
        rank = lambda f: (z[f], tuple(sorted(f)))
        expl = [b for b in N[a] & N[c] if rank(frozenset((a, b))) > rank(e) and rank(frozenset((b, c))) > rank(e)]
        if not expl:
            continue
        candidates += 1
        expl.sort(key=lambda b: -min(z[frozenset((a, b))], z[frozenset((b, c))]))
        for b in expl[:max_explainers]:
            tests += 1
            if tester.explained(a, c, b):
                removed.add(e)
                LAST_REMOVED[e] = b
                break
    keep = [frozenset((a, b)) not in removed for a, b in zip(edges.a, edges.b)]
    stats = dict(links=len(z), candidates=candidates, tests=tests, removed=len(removed), seconds=time.perf_counter() - t0,
                 **{f"stage_{k}": v for k, v in tester.stages.items()})
    MARGIN = saved
    return edges[keep].reset_index(drop=True), stats
