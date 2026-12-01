"""
ParallelLIMA: LIMA (lima.py) on several cores, with the same output.

Step 2 (single predicates): the predicates of one batch piece are independent; each worker thread
takes a column, gathers its values on the sampled pairs once (LIMA gathers them once per operator)
and evaluates the column's operators. Every predicate keeps its matched pairs in the same order as in
LIMA, so the counts, the Betas and the stored pairs are identical.

Step 3 (patterns): LIMA grows patterns depth first. Whether pattern P + p is explored, and its edge,
depend only on patterns of P's size: the edges P - q -> P - q + p and the nodes P - q + p (one size
up from P - q, i.e. P's size). The depth-first order visits all of them before P + p (for q the root
of P: an earlier root; otherwise: an earlier, smaller sibling branch), so LIMA never asks for one that
is not there yet. Hence level by level (all patterns of size m, then of size m + 1) explores the same
patterns with the same counts, and the patterns of one level can be counted in parallel. The output is
the maximum over edges, so it does not depend on the order. Cost: the stored pairs of a whole level are
held at once (LIMA holds one path).

The heavy work is NumPy (gathers, comparisons, boolean filters), which releases the GIL, so threads
suffice; the bookkeeping (Betas, the test) stays in the main thread. Check: explorations/lima_profile.py
compares the matrix with LIMA's.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

from .java_random import JavaSplittableRandom
from .lima import EQ, GE, GT, LE, LT, NE, LIMA, Beta, Dataset, DEFAULT_APPROX, DEFAULT_SEED, holds, norm_dist

_OPS = {EQ: np.equal, NE: np.not_equal, GT: np.greater, LE: np.less_equal, LT: np.less, GE: np.greater_equal}


class ParallelLIMA(LIMA):
    def __init__(self, dataset: Dataset, approx: float = DEFAULT_APPROX, seed: int = DEFAULT_SEED,
                 n_jobs: Optional[int] = None):
        super().__init__(dataset, approx, seed)
        self.n_jobs = n_jobs or os.cpu_count() or 1

    def run(self) -> np.ndarray:
        with ThreadPoolExecutor(self.n_jobs) as pool:
            self._pool = pool
            self.count_predicates()
            order = sorted(range(len(self.preds)), key=lambda i: -self.node[frozenset([self.preds[i]])].mlo)
            self.order = [self.preds[i] for i in order]
            self.search_all()
        return self.matrix

    # ------------------------------------------------------------ step 2

    def count_predicates(self) -> None:
        own = not hasattr(self, "_pool")
        pool = ThreadPoolExecutor(self.n_jobs) if own else self._pool
        try:
            self._count(pool)
        finally:
            if own:
                pool.shutdown()

    def _count(self, pool) -> None:
        data, size = self.dataset.values, self.dataset.size
        rng = JavaSplittableRandom(self.seed)
        active, counts, kept = [], {}, {}
        for cp, p in self.preds:
            key = frozenset([(cp, p)])
            self.node[key] = Beta()
            self.edge[(frozenset(), (cp, p))] = [Beta(), True]
            kept[key], counts[key] = ([], []), [0, 0, 0]
            if self.dataset.const[cp] and p in (NE, GT, LT):
                self.node[key] = Beta(1, 1 + 1_000_000_000)
                continue
            active.append((cp, p))
        nn, total, batches = size * size * 0.0325, 0, 0
        while total < nn:
            total += 100 * (1 << min(batches, 20))
            batches += 1

        def column(job):
            cp, ops, x, y = job
            a, b = data[cp][x], data[cp][y]
            out = []
            for p in ops:
                m = _OPS[p](a, b)
                out.append((p, x[m], y[m], int(np.count_nonzero(m))))
            return cp, out

        for batch in range(batches):
            n_batch = 100 * (1 << min(batch, 20))
            hits = dict.fromkeys(active, 0)
            by_col = {}
            for cp, p in active:
                by_col.setdefault(cp, []).append(p)
            for start in range(0, n_batch, 1 << 21):
                x, y = rng.pairs(min(1 << 21, n_batch - start), size)
                for cp, out in pool.map(column, [(cp, ops, x, y) for cp, ops in by_col.items()]):
                    for p, xm, ym, h in out:
                        xs, ys = kept[frozenset([(cp, p)])]
                        xs.append(xm)
                        ys.append(ym)
                        hits[(cp, p)] += h
            self.stats["batches"] += 1
            self.stats["pairs_sampled"] += n_batch
            keep = []
            for cp, p in active:
                key = frozenset([(cp, p)])
                c = counts[key]
                c[0] += hits[(cp, p)]
                c[1] += n_batch - hits[(cp, p)]
                c[2] += n_batch
                self.node[key] = Beta(1 + c[0], 1 + c[1])
                self.edge[(frozenset(), (cp, p))][0] = Beta(1 + c[0], 1 + c[1])
                if self.node[key].grad > self.min_grad:
                    keep.append((cp, p))
            active = keep
            if not active:
                break
        for key, (xs, ys) in kept.items():
            self.tps[key] = (np.concatenate(xs) if xs else np.empty(0, np.int32),
                             np.concatenate(ys) if ys else np.empty(0, np.int32), counts[key][2])

    # ------------------------------------------------------------ step 3

    def search_all(self) -> None:
        own = not hasattr(self, "_pool")
        pool = ThreadPoolExecutor(self.n_jobs) if own else self._pool
        try:
            self._levels(pool)
        finally:
            if own:
                pool.shutdown()

    def _levels(self, pool) -> None:
        values = self.dataset.values
        level = [(frozenset([p]), i) for i, p in enumerate(self.order)]  # (pattern, its smallest index)
        roots = {pat for pat, _ in level}

        def filt(job):
            pattern, new = job
            xs, ys, n = self.tps[pattern]
            m = holds(values[new[0]], new[1], xs, ys)
            return xs[m], ys[m], n

        while level:
            jobs, nxt = [], []
            for pattern, last in level:
                used = {cp for cp, _ in pattern}
                for k in range(last):
                    new = self.order[k]
                    if new[0] in used or not self.explorable(pattern, new):
                        continue
                    jobs.append((pattern, new))
                    nxt.append((pattern | {new}, k))
            for (pattern, new), (cx, cy, n) in zip(jobs, pool.map(filt, jobs, chunksize=max(1, len(jobs) // (4 * self.n_jobs)))):
                child = pattern | {new}
                self.tps[child] = (cx, cy, n)
                xs = self.tps[pattern][0]
                a = len(cx)
                self.node[child] = Beta(1 + a, 1 + n - a)
                upper = Beta(1 + a, 1 + len(xs) - a)
                score, sound = self.judge([norm_dist(self.edge[(pattern - {q}, new)][0], upper) for q in pattern])
                self.edge[(pattern, new)] = [upper, sound]
                t = new[0]
                for f, _ in pattern:
                    if score > self.matrix[f, t]:
                        self.matrix[f, t] = score
                self.stats["patterns"] += 1
            for pattern, _ in level:  # LIMA frees a pattern's pairs once its branch is done (roots: never)
                if pattern not in roots:
                    self.tps.pop(pattern, None)
            level = nxt
