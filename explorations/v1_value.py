"""
V1.value_space_exact and V1.value_space_sample: DIADA's two-sided dependence graph, then the split
step of explorations/v1_cmi.py (PC-stable-style decisions, then pairs of columns), with the test
computed on the VALUES instead of on agree/differ patterns of pairs of rows.

The statistic, for a triangle A-B-C (B: one column, or a pair of columns as one):
  CMI   I(A;C|B) = sum over (a, b, c) of P(a,b,c) log[ P(a,b,c) P(b) / (P(a,b) P(b,c)) ]: the
        information lost by splitting the table into (A, B) and (B, C) and joining back (the KL
        divergence between the table and the join of its projections)
  MI    I(A;C), the same without B
  s     CMI / MI (reported); tested: D = CMI - margin * MI (s < margin <=> D < 0, no division)
Computed as an average over rows: the plug-in CMI is (1/n) sum_i l_i with
  l_i = log[ n(a_i,b_i,c_i) n(b_i) / (n(a_i,b_i) n(b_i,c_i)) ]
so one pass over the rows (counts of the value combinations that occur, never the full grid).

value_space_exact: all rows of the table (the table is the population), plug-in CMI and MI. Split
  ("small") if D < 0, else keep ("large"). The Miller-Madow corrected CMI is also recorded.
value_space_sample: sequential, batches of 100 * 2^b ROWS (not pairs) drawn uniformly with
  replacement, two independent streams per triangle (CMI stream, MI stream), as in v1_cmi:
    estimates   per value of B, plug-in I(A;C|B=b) minus its Miller-Madow bias df_b / (2 N_b),
                df_b = nonzero (a, c) cells - nonzero a - nonzero c + 1, clipped at 0; weights N_b / N
    variance    per value, delta method (mean of l^2 - I^2) / N_b plus the second-order term
                df_b / (2 N_b^2); var(D) = var(CMI) + margin^2 var(MI)
    decision    only once the MI is measured (MI - DEVS sd(MI) > 0):
                "small" (split) D + DEVS sd < 0; "large" (keep) D - DEVS sd > 0;
                "borderline" (keep) s known to +-eps; exact switch when the next batch would pass
                `rows` rows per stream
Defaults (v1_cmi): margin 0.2, DEVS 2, eps = margin / 4.

Nothing under src/diada/ is modified; explorations/v1_cmi.py provides the columns, the pair columns
and the splitting.
"""

from __future__ import annotations

import time
import zlib
from typing import Dict

import networkx as nx
import numpy as np

import v1_cmi
from v1_cmi import DEVS, EPS, FIRST, MARGIN, SEED, Columns


def _counts(key: np.ndarray):
    """per row, how many rows share its key; and the distinct keys"""
    if key.max() < 4_000_000:
        n = np.bincount(key)
        return n[key], np.nonzero(n)[0]
    groups, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    return n[inv], groups


def strata(xa: np.ndarray, xb: np.ndarray, xc: np.ndarray, ka: int, kb: int, kc: int):
    """For rows (a, b, c): per value of B, rows N_b, plug-in I(A;C|B=b), Miller-Madow df_b, and the
    mean of l^2 (for the delta-method variance). Shapes (kb,)."""
    xa, xb, xc = (np.asarray(x, dtype=np.int64) for x in (xa, xb, xc))
    ab, bc = xa * kb + xb, xb * kc + xc
    abc = ab * kc + xc
    n_abc, g_abc = _counts(abc)
    n_ab, g_ab = _counts(ab)
    n_bc, g_bc = _counts(bc)
    n_b = np.bincount(xb, minlength=kb)
    l = np.log(n_abc * n_b[xb].astype(float) / (n_ab.astype(float) * n_bc))
    nb = n_b.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        i = np.where(nb > 0, np.bincount(xb, weights=l, minlength=kb) / nb, 0.0)
        l2 = np.where(nb > 0, np.bincount(xb, weights=l * l, minlength=kb) / nb, 0.0)
    cells = np.bincount((g_abc // kc) % kb, minlength=kb)  # distinct (a, c) per b
    rows_ = np.bincount(g_ab % kb, minlength=kb)            # distinct a per b
    cols_ = np.bincount(g_bc // kc, minlength=kb)           # distinct c per b
    df = np.where(nb > 0, np.maximum(0, cells - rows_ - cols_ + 1), 0)
    return nb, np.maximum(i, 0.0), df, l2


def information(nb, i, df, l2, corrected: bool):
    """CMI (weights N_b / N) and its variance; corrected: minus df_b / (2 N_b), clipped at 0 per value"""
    w = nb / nb.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = np.where(nb > 0, np.maximum(0.0, i - df / (2.0 * nb)), 0.0) if corrected else i
        var = np.where(nb > 0, np.maximum(0.0, l2 - i * i) / nb + df / (2.0 * nb * nb), 0.0)
    return float((w * ic).sum()), float((w * w * var).sum())


def _rows(cols: Columns, a: str, b, c: str, idx=None):
    xa, xc = cols.codes[a], cols.codes[c]
    xb, kb = (np.zeros(len(xa), dtype=np.int64), 1) if b is None else (cols.codes[b], cols.k[b])
    if idx is not None:
        xa, xb, xc = xa[idx], xb[idx], xc[idx]
    return xa, xb, xc, cols.k[a], kb, cols.k[c]


def exact_test(cols: Columns, a: str, b: str, c: str, margin: float = MARGIN) -> dict:
    st = strata(*_rows(cols, a, b, c))
    cmi, _ = information(*st, corrected=False)
    cmi_mm, _ = information(*st, corrected=True)
    key = ("value-mi", min(a, c), max(a, c))
    if key not in cols._mi:
        cols._mi[key] = information(*strata(*_rows(cols, a, None, c)), corrected=False)[0]
    mi = cols._mi[key]
    d = cmi - margin * mi
    s = cmi / mi if mi > 0 else np.inf
    return dict(cmi=cmi, cmi_corrected=cmi_mm, mi=mi, s=s, d=d, decision="small" if d < 0 else "large", order=s, pairs=0,
                batches=0, how="exact")


def sample_test(cols: Columns, a: str, b: str, c: str, margin: float = MARGIN, devs: float = DEVS, eps: float = EPS,
                seed: int = SEED, cap: int | None = None) -> dict:
    """value_space_sample for one triangle; `pairs` in the result = rows sampled per stream"""
    cap = cols.n if cap is None else cap
    rng = np.random.default_rng([seed, zlib.crc32(f"value|{a}|{b}|{c}".encode())])
    rows_c, rows_m = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    total, batch = 0, 0
    while True:
        size = FIRST << batch
        if total + size > cap:
            out = exact_test(cols, a, b, c, margin)
            out.update(pairs=total, batches=batch, how="exact switch")
            return out
        rows_c = np.concatenate([rows_c, rng.integers(0, cols.n, size)])
        rows_m = np.concatenate([rows_m, rng.integers(0, cols.n, size)])
        total += size
        batch += 1
        cmi, var_c = information(*strata(*_rows(cols, a, b, c, rows_c)), corrected=True)
        mi, var_m = information(*strata(*_rows(cols, a, None, c, rows_m)), corrected=True)
        d = cmi - margin * mi
        sd = np.sqrt(var_c + margin * margin * var_m)
        s = cmi / mi if mi > 0 else np.inf
        sd_s = np.sqrt(var_c + s * s * var_m) / mi if mi > 0 else np.inf
        res = dict(cmi=cmi, mi=mi, s=s, d=d, sd_d=float(sd), sd_s=float(sd_s), pairs=total, batches=batch, how="sampled")
        if not (mi - devs * np.sqrt(var_m) > 0):
            continue  # nothing can be decided before the A-C link is measured
        if d + devs * sd < 0:
            return dict(res, decision="small", order=s + devs * sd_s)
        if d - devs * sd > 0:
            return dict(res, decision="large", order=s + devs * sd_s)
        if devs * sd_s < eps:
            return dict(res, decision="borderline", order=s + devs * sd_s)


def run(graph: nx.Graph, codes: Dict[str, np.ndarray], method: str, margin: float = MARGIN, rule: str = "stable",
        levels: int = v1_cmi.LEVELS, **kw) -> dict:
    """V1.value_space_<method> ("exact" or "sample") on top of a two-sided DIADA graph"""
    start = time.perf_counter()
    cols = Columns(codes)
    test = exact_test if method == "exact" else sample_test
    g, splits, tests = v1_cmi.find_splits(graph, cols, test, margin, rule, levels, **kw)
    return dict(graph=g, splits=splits, tests=tests, seconds=time.perf_counter() - start)
