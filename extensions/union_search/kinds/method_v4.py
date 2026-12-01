"""
Union characterisation, version 4: method.py (v3, frozen) with one change. The check for columns on which the tables do not
overlap now comes before the check for no information. In v3 a candidate with no overlap whose part of a relation is flat
(a link that holds only where Q has values) had no live links in T and was labelled none, so rejected; with too little overlap
to compare, the right answer is region_unverifiable. Nothing else differs: same thresholds, same steps.

Which of the five kinds does a candidate T show with respect to Q?

Three views of the same candidate:
  Q, T     DIADA's graph of each table (LIMA, buckets = 10, edge if soundness > 4) and the agree/differ
           strength of each link, on pairs of rows, each table with its own buckets
  Q U T    a source column S. "S linked to x given z" = I(S;x|z), as a share of the entropy of S, only on
           rows whose z values occur in both tables, minus its mean under shuffling S inside z, above EPS and
           above the shuffles' mean + 3 sd

Steps:
  1. Separators: a column on which almost no rows are comparable. Nothing can be checked given it: region_unverifiable.
  2. (Almost) none of the links of Q or T stands above shuffling, in T: no information.
  3. Roots: columns linked to S, and still linked given every other column.
  4. A link of Q or T differs if S stays linked to each end given the other, also once a root is known.
     Of those: only in T and at most RHO of T's strength in Q = new relationship; otherwise variation.
  5. T's label is the strongest of what was found: none > relationship > variation > region > same.
     A region whose roots stay inside Q's values (under EXTENDS of T beyond Q's range) is a different mix.
     With a separator, T's label is region_unverifiable.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "bench"), str(HERE)]

import ours  # noqa: E402
from ours import cmi, joint, mi, pair_mi, shuffled  # noqa: E402
from generate import edges  # noqa: E402

CFG = dict(EPS=0.02, RHO=0.25, MIN_SHARE=0.2, MIN_ROWS=100, MIN_OVERLAP=0.05, NO_INFO=0.1, REPS=30, FINE=20, ALIVE_SD=5, EXTENDS=0.01)
ORDER = ["none", "relationship", "variation", "region", "mix", "region_unverifiable", "same"]


def codes(col):
    """ours.codes, with the missing-bucket code -1 (a nearly constant column) as a bucket of its own."""
    c = ours.codes(col)
    return c - c.min()


def fine_codes(col, k):
    """Finer buckets for the column conditioned on, so that a bucket does not straddle the edge of the overlap."""
    if col.dtype == object or col.nunique() <= k:
        c = pd.factorize(col)[0]
    else:
        c = pd.factorize(pd.qcut(col, k, duplicates="drop"))[0]
    return c - c.min()


def entropy(s):
    p = np.bincount(s) / len(s)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def comparable(s, z, cfg):
    """Rows whose z bucket holds both tables, each table weighted to the same total."""
    n0, n1 = np.bincount(z[s == 0], minlength=z.max() + 1), np.bincount(z[s == 1], minlength=z.max() + 1)
    a, b = n0 / max(n0.sum(), 1), n1 / max(n1.sum(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.minimum(a, b) / (a + b)
    return np.nan_to_num(share)[z] >= cfg["MIN_SHARE"]


def linked(s, x, z, rng, cfg):
    """True/False: is S linked to x given z? None if too few rows are comparable. z may be None."""
    if z is None:
        keep = np.ones(len(s), dtype=bool)
    else:
        keep = comparable(s, z, cfg)
        if keep.sum() < cfg["MIN_ROWS"] or len(np.unique(s[keep])) < 2:
            return None
    si, xi = s[keep], pd.factorize(x[keep])[0]
    if z is None:
        h, stat, strata = entropy(si), lambda v: mi(v, xi), None
    else:
        zi = pd.factorize(z[keep])[0]
        h, stat, strata = entropy(si) - mi(si, zi), (lambda v: cmi(v, xi, zi)), zi
    if h <= 1e-9:
        return None
    v = stat(si)
    if v / h <= cfg["EPS"]:
        return False
    null = [stat(shuffled(si, strata, rng)) for _ in range(cfg["REPS"])]
    return bool((v - np.mean(null)) / h > cfg["EPS"] and v > np.mean(null) + 3 * np.std(null))


def overlap(s, x, cfg):
    return float(comparable(s, x, cfg).mean())


def alive_in(t, a, c, rng, cfg):
    """Is the link a-c in T above what shuffling one of its ends gives? (DIADA's edges alone are not enough: on
    shuffled tables they still appear around rare values, at a strength of practically zero.)"""
    ta, tc = codes(t[a]), codes(t[c])
    null = [pair_mi(ta, rng.permutation(tc)) for _ in range(cfg["REPS"])]
    return pair_mi(ta, tc) > np.mean(null) + cfg["ALIVE_SD"] * np.std(null)


def characterise(q, t, rng, q_edges=None, cfg=CFG):
    t0 = time.time()
    cols = list(q.columns)
    q_edges = edges(q) if q_edges is None else q_edges
    t_edges = edges(t)
    alive = [e for e in sorted(q_edges | t_edges) if alive_in(t, *e, rng, cfg)]
    out = dict(q_edges=len(q_edges), t_edges=len(t_edges), t_alive=len(alive))

    u = pd.concat([q.assign(S=0), t.assign(S=1)], ignore_index=True)
    b = {c: codes(u[c]) for c in cols}
    fine = {c: fine_codes(u[c], cfg["FINE"]) for c in cols}
    s = u["S"].values
    separators = [c for c in cols if overlap(s, fine[c], cfg) < cfg["MIN_OVERLAP"]]

    if not separators and q_edges and len(alive) <= cfg["NO_INFO"] * len(q_edges):
        return {**out, "label": "none", "labels": ["none"], "roots": [], "separators": [], "shifted": [], "pairs": [],
                "seconds": time.time() - t0}

    # ---------- columns ----------
    shift = {c: linked(s, b[c], None, rng, cfg) for c in cols}
    given = {(x, y): linked(s, b[x], fine[y], rng, cfg) for x in cols for y in cols if x != y}
    roots = [x for x in cols if shift[x] and x not in separators and all(given[x, y] is not False for y in cols if y != x)]

    # ---------- links ----------
    pairs = []
    for a, c in sorted(q_edges | t_edges):
        differ = bool(given[a, c]) and bool(given[c, a])
        for r in roots:
            if differ and r not in (a, c):
                differ = bool(linked(s, b[a], joint(b[c], fine[r]), rng, cfg)) and bool(linked(s, b[c], joint(b[a], fine[r]), rng, cfg))
        sq, st = pair_mi(codes(q[a]), codes(q[c])), pair_mi(codes(t[a]), codes(t[c]))
        in_q, in_t = (a, c) in q_edges, (a, c) in t_edges
        kind = "consistent"
        if differ:
            kind = "relationship" if in_t and not in_q and sq <= cfg["RHO"] * st else "variation"
        pairs.append(dict(pair=f"{a}|{c}", in_q=in_q, in_t=in_t, strength_q=sq, strength_t=st, kind=kind))

    kinds = {p["kind"] for p in pairs}
    labels = [k for k in ("relationship", "variation") if k in kinds]
    if roots and not labels:
        beyond = lambda r: pd.api.types.is_numeric_dtype(q[r]) and float(((t[r] < q[r].quantile(0.005)) | (t[r] > q[r].quantile(0.995))).mean()) >= cfg["EXTENDS"]
        labels.append("region" if any(beyond(r) for r in roots) else "mix")
    if separators:  # with Q and T apart on a column, any other difference may be that column's doing
        labels = ["region_unverifiable"]
    labels = labels or ["same"]
    return {**out, "label": next(k for k in ORDER if k in labels), "labels": labels, "roots": roots,
            "separators": separators, "shifted": [c for c in cols if shift[c]], "pairs": pairs, "seconds": time.time() - t0}
