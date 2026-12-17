"""
Step 1, relate data: which tables each lake table joins, with no target involved. Every table is a base in turn.

  columns    every non-empty column of every table, in table order (the graph's nodes later)
    candidate  no decimals, booleans, arrays or long text (more than MAX_WORDS words per value on average)
    key        a candidate with distinct / rows >= UNIQUE and at most NULLS missing
  traversal  key: phase 1, column pairs with a key column on at least one side; phase 2, the tables left with no join
                  at all compare their non-key candidates with every other table's
             all: every column against every column of every other table
             A pair of columns is scored once and gives both directions, A -> B and B -> A
  scorer     score(a -> b), a the base table's column, b the added table's:
             containment  share of a's distinct values found in b (default; minimum 0.5)
             freyja       FREYJA's model on the two columns' profiles (minimum 0.002; needs its profiles)
             warpgate     cosine of the columns' embeddings (minimum 0.7; needs the embeddings)
  selection  per base, the best column pair with each other table, score >= minimum (ties: most shared values for
             containment, then column order); tables sorted by score, cut at the elbow ("chosen")

Values are compared as joined (io.norm), through 64-bit hashes of the distinct values. With the key traversal only
values that occur in some key column are indexed (every pair compared has a key column, so the shared counts are
exact); phase 2, if any table needs it, indexes the non-key columns in full.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

from . import params as P
from .io import nonempty, norm, norm_unique, read_table

FREYJA = os.environ.get("FREYJA_HOME", "C:/Projects/DIADA_external/FREYJA")


def elbow(y) -> int:
    """how many of the descending values y to keep: up to the point furthest from the chord of the curve"""
    n = len(y)
    if n <= 2 or y[0] == y[-1]:
        return n
    y = np.asarray(y, float)
    return int(np.argmax(np.abs((y - y[-1]) / (y[0] - y[-1]) - (1 - np.linspace(0, 1, n))))) + 1


def _hash(u: np.ndarray) -> np.ndarray:
    return np.unique(pd.util.hash_array(np.asarray(u, dtype=object))) if len(u) else np.zeros(0, np.uint64)


class Lake:
    """step 1's view of a lake: every non-empty column with its flags and the hashes of its distinct join values.
    Tables are read one at a time and dropped (only the hashes of candidate columns are kept)."""

    def __init__(self, paths: dict):
        self.paths = paths
        self.tab = list(paths)
        rows, ok, key, size, hashes = [], [], [], [], []
        self.read_s = self.distinct_s = self.flags_s = 0.0
        for ti, name in enumerate(self.tab):
            t0 = time.perf_counter()
            d = nonempty(read_table(paths[name]))
            self.read_s += time.perf_counter() - t0
            n = len(d)
            for c in d.columns:
                s = d[c]
                t0 = time.perf_counter()
                u = norm_unique(s)
                t1 = time.perf_counter()
                self.distinct_s += t1 - t0
                if s.dtype == bool:
                    good = False
                elif pd.api.types.is_numeric_dtype(s):
                    v = s.dropna().to_numpy(float)
                    good = bool(np.all(v % 1 == 0))
                else:
                    w = np.mean([x.count(" ") + 1 for x in u])
                    arr = np.mean([x[:1] in "[{" for x in u])
                    good = bool(w <= P.MAX_WORDS and arr < 0.5)
                is_key = good and len(u) / n >= P.UNIQUE and s.isna().mean() <= P.NULLS
                t2 = time.perf_counter()
                self.flags_s += t2 - t1
                rows.append((ti, c, n))
                ok.append(good)
                key.append(is_key)
                size.append(max(len(u), 1))
                hashes.append(_hash(u) if good else np.zeros(0, np.uint64))
                self.distinct_s += time.perf_counter() - t2
            del d
        self.c = pd.DataFrame(rows, columns=["t", "col", "rows"])
        self.t = self.c.t.to_numpy()
        self.start = np.searchsorted(self.t, np.arange(len(self.tab) + 1))
        self.ok, self.key = np.array(ok, bool), np.array(key, bool)
        self.size = np.array(size)
        self.hashes = hashes


class Containment:
    """containment through a sparse value-incidence matrix: rows = columns, values = the hashes of `vocab_of`"""

    def __init__(self, lake: Lake, vocab_of: np.ndarray):
        t0 = time.perf_counter()
        vocab = np.unique(np.concatenate([lake.hashes[i] for i in vocab_of])) if len(vocab_of) else np.zeros(0, np.uint64)
        r, q = [], []
        for i, h in enumerate(lake.hashes):
            if not len(h) or not len(vocab):
                continue
            p = np.minimum(np.searchsorted(vocab, h), len(vocab) - 1)
            hit = vocab[p] == h
            r.append(np.full(int(hit.sum()), i, np.int64))
            q.append(p[hit])
        r = np.concatenate(r) if r else np.zeros(0, np.int64)
        q = np.concatenate(q) if q else np.zeros(0, np.int64)
        self.B = sparse.csr_matrix((np.ones(len(r), np.float32), (r, q)), shape=(len(lake.hashes), max(len(vocab), 1)))
        self.n = lake.size.astype(float)
        self.setup_s = time.perf_counter() - t0

    def block(self, r, c):
        if not hasattr(self, "_c") or len(self._c) != len(c) or not np.array_equal(self._c, c):
            self._c, self._T = c, self.B[c].T.tocsc()
        inter = np.asarray((self.B[r] @ self._T).todense(), float)
        return inter / self.n[r][:, None], inter / self.n[c][None, :], inter


class Freyja:
    """FREYJA's model on its profiles (the profiles of the lake, made by FREYJA's profiler, in `profiles`)"""

    def __init__(self, lake: Lake, profiles):
        sys.path.insert(0, FREYJA)
        import joblib
        import Levenshtein
        from app.core.profiling.metrics import MetricProperties
        self.lev = Levenshtein.distance
        t0 = time.perf_counter()
        pat = MetricProperties().distance_patterns
        self.model = joblib.load(FREYJA + "/app/core/model/gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl")
        self.feats = list(self.model.feature_names_in_)
        p = pd.read_pickle(pathlib.Path(profiles) / "p_normalized.pkl").reset_index(drop=True)
        n_ = lambda s: "".join(x for x in str(s).lower() if x.isalnum())  # noqa: E731
        ix = {}
        for i, (a, b) in enumerate(zip(p.dataset_name, p.attribute_name)):
            ix.setdefault((str(a).removesuffix(".csv"), n_(b)), []).append(i)
        take = []
        for t, c in zip(lake.c.t, lake.c.col):
            v = ix.get((lake.tab[t], n_(c)), [])
            take.append(v.pop(0) if len(v) > 1 else v[0] if v else -1)
        take = np.array(take)
        self.have = take >= 0
        p = p.iloc[np.maximum(take, 0)].reset_index(drop=True)
        self.num = [f for f in self.feats if pat.get(f) == "substraction"]
        self.X = np.nan_to_num(p[self.num].astype(float).values)
        sets = p.freq_word_containment.tolist()
        voc = {}
        r = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
        q = np.array([voc.setdefault(w, len(voc)) for s in sets for w in s])
        self.W = sparse.csr_matrix((np.ones(len(r), np.float32), (r, q)), shape=(len(sets), max(len(voc), 1)))
        self.nw = np.maximum([len(s) for s in sets], 1).astype(float)
        self.txt = {"name_dist": p.attribute_name.fillna("").astype(str).values,
                    "first_word": p.first_word.fillna("").astype(str).values}
        self.code, self.cache = {}, {}
        for k, v in self.txt.items():
            u, inv = np.unique(v, return_inverse=True)
            self.code[k] = (u, inv)
            self.cache[k] = np.full((len(u), len(u)), -1, np.int16)
        self.setup_s = time.perf_counter() - t0

    def names(self, k, r, c):
        u, inv = self.code[k]
        M = self.cache[k]
        a, b = np.unique(inv[r]), np.unique(inv[c])
        for x in a:
            for y in b[M[x, b] < 0]:
                M[x, y] = M[y, x] = self.lev(u[x], u[y])
        return M[inv[r]][:, inv[c]]

    def block(self, r, c):
        m = len(r) * len(c)
        Z = np.empty((m, len(self.feats)), np.float32)
        inter = np.asarray((self.W[r] @ self.W[c].T).todense(), float)
        sub = [k for k, f in enumerate(self.feats) if f in self.num]
        for k in sub:
            x = self.X[:, self.num.index(self.feats[k])]
            Z[:, k] = (x[r][:, None] - x[c][None, :]).ravel()
        for k, f in enumerate(self.feats):
            if f in self.txt:
                Z[:, k] = self.names(f, r, c).ravel()
        w = self.feats.index("freq_word_containment")
        Z[:, w] = (inter / self.nw[r][:, None]).ravel()
        ab = self.model.predict(pd.DataFrame(Z, columns=self.feats))
        Z[:, sub] *= -1
        Z[:, w] = (inter / self.nw[c][None, :]).ravel()
        ba = self.model.predict(pd.DataFrame(Z, columns=self.feats))
        s = (len(r), len(c))
        ab, ba = ab.reshape(s), ba.reshape(s)
        bad = ~(self.have[r][:, None] & self.have[c][None, :])
        ab[bad] = ba[bad] = -1
        return ab, ba, None


class WarpGate:
    """cosine of the columns' embeddings (E.npy in `path`, one row per lake column, in Lake.c's order)"""

    def __init__(self, lake: Lake, path):
        t0 = time.perf_counter()
        self.E = np.load(pathlib.Path(path) / "E.npy").astype(float)
        assert len(self.E) == len(lake.c), "the embeddings do not match the lake's columns"
        self.setup_s = time.perf_counter() - t0

    def block(self, r, c):
        s = self.E[r] @ self.E[c].T
        return s, s, None


def _segment_best(M: np.ndarray, starts: np.ndarray):
    """per segment of columns (starting at `starts`): the largest value, and the first (row, column) holding it in
    row-major order"""
    R, C = M.shape
    S = len(starts)
    rowseg = np.maximum.reduceat(M, starts, axis=1)
    bi = rowseg.argmax(0)
    val = rowseg[bi, np.arange(S)]
    seg = np.repeat(np.arange(S), np.diff(np.r_[starts, C]))
    hit = np.flatnonzero(M[bi[seg], np.arange(C)] == val[seg])
    _, first = np.unique(seg[hit], return_index=True)
    return val, bi, hit[first]


def search(lake: Lake, scorer, minimum: float, traversal: str, scorer2=None):
    """the best column pair of every ordered pair of tables, among the pairs scoring at least `minimum`.
    scorer2: the scorer of phase 2 (key traversal), if different. Returns a DataFrame (x, y, score, i, j): base table
    x, added table y, base column i, added column j (Lake.c rows)."""
    t = lake.t
    found = []
    count = 0
    info = {}

    def visit(r, c, sc):
        nonlocal count
        if len(r) == 0 or len(c) == 0:
            return
        ab, ba, shared = sc.block(r, c)
        count += len(r) * len(c)
        a = t[r[0]]
        if shared is not None:
            ab, ba = ab + 1e-12 * shared, ba + 1e-12 * shared
        tc = t[c]
        starts = np.flatnonzero(np.r_[True, tc[1:] != tc[:-1]])
        for M, forward in ((ab, True), (ba, False)):
            val, bi, bj = _segment_best(M, starts)
            good = val >= minimum
            if not good.any():
                continue
            b = tc[starts[good]]
            ri, cj = r[bi[good]], c[bj[good]]
            if forward:
                found.append(np.column_stack([np.full(len(b), a), b, val[good], ri, cj]))
            else:
                found.append(np.column_stack([b, np.full(len(b), a), val[good], cj, ri]))

    n = len(lake.tab)
    allc = np.arange(len(lake.c))
    if traversal == "all":
        for a in range(n):
            visit(allc[lake.start[a]:lake.start[a + 1]], allc[lake.start[a + 1]:], scorer)
    else:
        ok, key = np.flatnonzero(lake.ok), np.flatnonzero(lake.key)
        non = np.flatnonzero(lake.ok & ~lake.key)
        for a in range(n):
            visit(key[t[key] == a], ok[t[ok] > a], scorer)
            visit(non[t[non] == a], key[t[key] > a], scorer)
        info["phase1_comparisons"] = int(count)
        linked = np.zeros(n, bool)
        for f in found:
            linked[f[:, 0].astype(int)] = True
            linked[f[:, 1].astype(int)] = True
        left = ~linked
        info["tables_phase2"] = [lake.tab[i] for i in np.flatnonzero(left)]
        if left.any():
            sc2 = scorer2() if callable(scorer2) else (scorer2 or scorer)
            for a in np.flatnonzero(left):
                visit(non[t[non] == a], non[(t[non] != a) & ~(left[t[non]] & (t[non] < a))], sc2)
    info["comparisons"] = int(count)
    if not found:
        return pd.DataFrame(columns=["x", "y", "score", "i", "j"]), info
    f = np.concatenate(found)
    df = pd.DataFrame({"x": f[:, 0].astype(int), "y": f[:, 1].astype(int), "score": f[:, 2],
                       "i": f[:, 3].astype(int), "j": f[:, 4].astype(int)})
    best = df.loc[df.groupby(["x", "y"], sort=False).score.idxmax()]  # the first of the largest, in visit order
    return best.reset_index(drop=True), info


def select(lake: Lake, best: pd.DataFrame) -> pd.DataFrame:
    """per base: the other tables by score (ties: table order), cut at the elbow"""
    rows = []
    for a, g in best.groupby("x"):
        g = g.sort_values(["score", "y"], ascending=[False, True], kind="stable")
        k = elbow(g.score.to_numpy())
        for rank, (b, s, i, j) in enumerate(zip(g.y, g.score, g.i, g.j)):
            rows.append((lake.tab[a], lake.tab[b], lake.c.col[i], lake.c.col[j], s, rank + 1, rank < k))
    return pd.DataFrame(rows, columns=["base", "added", "base_column", "added_column", "score", "rank", "chosen"])


def discover(paths: dict, settings: P.Settings, lake: Lake | None = None):
    """step 1 on a lake. Returns (joins, times, lake): every table pair above the minimum, `chosen` = kept by the
    elbow; times in seconds per stage"""
    lake = lake or Lake(paths)
    T = {"tables": len(lake.tab), "columns": len(lake.c), "read_s": lake.read_s}
    sc = settings.scorer
    if sc == "freyja":
        prof = json.load(open(pathlib.Path(settings.scorer_data) / "time.json"))
        T["prepare_s"], T["filter_s"] = prof["profile_s"], 0.0  # the profiles already hold these statistics
        scorer = Freyja(lake, settings.scorer_data)
        scorer2 = None
    elif sc == "warpgate":
        T["prepare_s"] = json.load(open(pathlib.Path(settings.scorer_data) / "time.json"))["embeddings_s"]
        T["filter_s"] = lake.distinct_s + lake.flags_s
        scorer = WarpGate(lake, settings.scorer_data)
        scorer2 = None
    elif sc == "containment":
        T["prepare_s"], T["filter_s"] = lake.distinct_s, lake.flags_s
        cand = np.flatnonzero(lake.ok)
        vocab = np.flatnonzero(lake.key) if settings.traversal == "key" else cand
        scorer = Containment(lake, vocab)
        scorer2 = (lambda: Containment(lake, np.flatnonzero(lake.ok & ~lake.key))) if settings.traversal == "key" else None
    else:
        raise ValueError(f"unknown scorer {sc}")
    T["setup_s"] = scorer.setup_s
    T["candidate_columns"], T["key_columns"] = int(lake.ok.sum()), int(lake.key.sum())
    T["tables_with_key"] = int(len(np.unique(lake.t[lake.key])))
    t0 = time.perf_counter()
    best, info = search(lake, scorer, settings.score_min(), settings.traversal, scorer2)
    info["search_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    joins = select(lake, best)
    info["select_s"] = time.perf_counter() - t0
    T.update(info)
    T["total_s"] = sum(T[k] for k in ("read_s", "prepare_s", "filter_s", "setup_s", "search_s", "select_s"))
    return joins, T, lake
