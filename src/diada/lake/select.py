"""
Step 3's options: which of the target's linked columns to send. Every option starts from the served columns ordered by
link strength (MI), after dropping copies of a numeric target (|correlation| > 0.99 on its rows: the models' leakage
filter drops them anyway).

  everything     every linked column (default)
  elbow          cut the strengths at the elbow (step 1's rule)
  top<k>         the k strongest (top20, top50, ...)
  unique         columns with a value on at least half of the target's rows (coverage), then greedy, strongest first:
                 kept if linked to the target on its rows and still linked given each column already kept, one at a
                 time, most similar first (conditional G-test of I(B; T | A) <= delta, noncentral chi-square,
                 alpha = 0.01 / candidates; a missing value of A is a value of its own). Misses a column covered only
                 by several kept columns together
  unique_elbow   unique, then the elbow (the most compact option)
  suffixes       _d<digits>: delta 0.<digits> in the triple test (unique_d001 = 0.001); _b<n>: n buckets (unique_b20)
"""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import ncx2

from . import params as P
from .discover import elbow
from .information import _bucket

K = P.TOP + 1
OPTIONS = ["everything", "elbow", "top20", "top50", "unique", "unique_elbow"]


def codes(M: np.ndarray, buckets: int = 10) -> np.ndarray:
    """columns of M (rows x columns, NaN = missing) -> int8 codes (columns x rows), 0 = missing"""
    if not M.shape[1]:
        return np.zeros((0, len(M)), np.int8)
    return np.stack([_bucket(np.ascontiguousarray(M[:, j], np.float32), buckets, P.FEW) for j in range(M.shape[1])])


@njit(cache=True)
def _stats(x, y, S, js):
    """G and degrees of freedom of x and y given each column S[j] (j in js; j < 0: no condition), on the rows where x
    and y are known (a missing value of S[j] is a value of its own)"""
    n_all = x.shape[0]
    ok = np.empty(n_all, np.bool_)
    n = 0
    for r in range(n_all):
        ok[r] = x[r] > 0 and y[r] > 0
        if ok[r]:
            n += 1
    g = np.zeros(len(js))
    df = np.zeros(len(js), np.int64)
    t = np.zeros((K, K, K), np.int64)
    nx = np.zeros(K, np.int64)
    ny = np.zeros(K, np.int64)
    for q in range(len(js)):
        j = js[q]
        t[:] = 0
        for r in range(n_all):
            if ok[r]:
                t[S[j, r] if j >= 0 else 0, x[r], y[r]] += 1
        G = 0.0
        d = 0
        for z in range(K):
            nz = 0
            for a in range(K):
                sa = 0
                for b in range(K):
                    sa += t[z, a, b]
                nx[a] = sa
                nz += sa
            if nz == 0:
                continue
            rx = 0
            ry = 0
            for a in range(K):
                rx += nx[a] > 0
            for b in range(K):
                sb = 0
                for a in range(K):
                    sb += t[z, a, b]
                ny[b] = sb
                ry += sb > 0
            for a in range(K):
                if nx[a] == 0:
                    continue
                for b in range(K):
                    c = t[z, a, b]
                    if c > 0:
                        G += c * np.log(c * nz / (nx[a] * ny[b]))
            d += max(rx - 1, 0) * max(ry - 1, 0)
        g[q] = 2 * G
        df[q] = d
    return g, df, n


@njit(cache=True)
def _similarity(C, i, js):
    """|correlation| of column i's codes with each column in js: only to choose which kept column to test first"""
    x = C[i].astype(np.float64)
    out = np.zeros(len(js))
    mx = x.mean()
    sx = np.sqrt(((x - mx) ** 2).sum())
    for q in range(len(js)):
        z = C[js[q]].astype(np.float64)
        mz = z.mean()
        sz = np.sqrt(((z - mz) ** 2).sum())
        if sx > 0 and sz > 0:
            out[q] = abs(((x - mx) * (z - mz)).sum() / (sx * sz))
    return out


def nonred(order, C, y, alpha, delta=P.Settings.delta, chunk=16):
    """the triple test, greedy over `order`: (kept positions, tests run)"""
    kept, tests = [], 0
    none = np.array([-1], np.int64)
    for i in order:
        g, df, n = _stats(C[i], y, C, none)
        tests += 1
        new = n >= 10 and df[0] > 0 and g[0] > ncx2.ppf(1 - alpha, df[0], 2 * n * delta)
        if new and kept:
            k = np.array(kept, np.int64)
            js = k[np.argsort(-_similarity(C, i, k), kind="stable")]
            for c0 in range(0, len(js), chunk):
                part = js[c0:c0 + chunk]
                g, df, _ = _stats(C[i], y, C, part)
                crit = np.where(df > 0, ncx2.ppf(1 - alpha, np.maximum(df, 1), 2 * n * delta), np.inf)
                fail = np.flatnonzero(~(g > crit))
                if len(fail):
                    tests += int(fail[0]) + 1
                    new = False
                    break
                tests += len(part)
        if new:
            kept.append(i)
    return kept, tests


def parse(option: str) -> dict:
    o = {"name": option, "kind": option, "delta": P.Settings.delta, "buckets": P.Settings.buckets, "elbow": False, "k": None}
    m = re.fullmatch(r"top(\d+)", option)
    if m:
        o.update(kind="top", k=int(m.group(1)))
        return o
    if option.startswith("unique"):
        o["kind"] = "unique"
        for part in option.split("_")[1:]:
            if part == "elbow":
                o["elbow"] = True
            elif part.startswith("d") and part[1:].isdigit():
                o["delta"] = float("0." + part[1:])
            elif part.startswith("b") and part[1:].isdigit():
                o["buckets"] = int(part[1:])
            else:
                raise ValueError(f"unknown option {option}")
        return o
    if option not in ("everything", "elbow"):
        raise ValueError(f"unknown option {option}")
    return o


def matrix(frame: pd.DataFrame) -> np.ndarray:
    """numbers as they are, categories as their codes (missing = NaN)"""
    if not frame.shape[1]:
        return np.zeros((len(frame), 0))
    return np.column_stack([frame[c].cat.codes.replace(-1, np.nan).to_numpy(float) if isinstance(frame[c].dtype, pd.CategoricalDtype)
                            else pd.to_numeric(frame[c], errors="coerce").to_numpy(float) for c in frame.columns])


def choose(frame: pd.DataFrame, mi: pd.Series, y, options=OPTIONS, classification: bool = False, rows=None,
           alpha: float = P.Settings.alpha):
    """the columns each option sends. frame: the served columns (row-aligned with y); mi: their link strengths; y: the
    target; rows: the rows to decide on (default: where y is known). Returns ({option: [columns]}, {option: seconds},
    {option: tests run})"""
    names = list(frame.columns)
    y = pd.Series(y).reset_index(drop=True)
    yv = pd.Series(pd.factorize(y)[0], dtype=float).where(y.notna()) if classification else pd.to_numeric(y, errors="coerce")
    ok = yv.notna().to_numpy() if rows is None else (np.asarray(rows, bool) & yv.notna().to_numpy())
    M = matrix(frame)[ok]
    yr = yv.to_numpy(float)[ok]
    s = mi.reindex(names).to_numpy(float)
    order = list(np.argsort(-s, kind="stable"))
    if not classification and len(order):
        cr = pd.DataFrame(M).corrwith(pd.Series(yr)).abs().to_numpy()
        order = [i for i in order if not cr[i] > 0.99]
    a = alpha / max(len(names), 1)
    out, sec, tests, memo = {}, {}, {}, {}  # memo: (delta, buckets) -> (kept, tests, seconds), shared by unique_*
    for opt in options:
        o = parse(opt)
        t0 = time.perf_counter()
        n_tests = 0
        if o["kind"] == "everything":
            keep = list(order)
        elif o["kind"] == "elbow":
            keep = order[:elbow(s[order])] if order else []
        elif o["kind"] == "top":
            keep = order[:o["k"]]
        else:
            mk = (o["delta"], o["buckets"])
            reused = mk in memo
            if not reused:
                keep = [i for i in order if np.isfinite(M[:, i]).mean() >= 0.5]
                if keep:
                    C = np.zeros((len(names), len(M)), np.int8)
                    C[keep] = codes(M[:, keep], o["buckets"])
                    cy = codes(yr[:, None], o["buckets"])[0]
                    keep, n_tests = nonred(keep, C, cy, a, o["delta"])
                memo[mk] = (keep, n_tests, time.perf_counter() - t0)
            keep, n_tests, t_unique = memo[mk]
            if reused:  # the tests were run once for an earlier option: their seconds count for this one too
                t0 -= t_unique
            if o["elbow"] and keep:
                keep = keep[:elbow(s[keep])]
        out[opt] = [names[i] for i in keep]
        sec[opt] = time.perf_counter() - t0
        tests[opt] = n_tests
    return out, sec, tests


def warm_up():
    """compile the numba functions once, so no timed selection includes it"""
    C = np.random.default_rng(0).integers(1, 4, (3, 200)).astype(np.int8)
    nonred([0, 1], C, C[2], 0.01)
    codes(np.random.default_rng(0).normal(size=(200, 2)))
