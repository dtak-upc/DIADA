"""
The per-link characterisation of a candidate union T for a query table Q, as specified in ../SCOPE.md ("The
algorithm", 26 Nov 2026). DIADA's framework for steps 1-3; an external fit for step 4.

  characterise(q, t, q_scores=None)  ->  dict(table=..., links=[...])

Step 1  DIADA (LIMA, the jar port) on Q and on T, each with its own 10 buckets; a pair's score is the larger of its
        two directions. No pair above 4 in T -> no information.
Step 2  for every pair above 4 in Q or in T, on Q and T stacked with a column S, buckets cut over both tables:
  2a    above 4 in T and below 2 in Q -> new relationship; the mirror -> lost relationship; otherwise "in both".
  2b    support: if the counts cannot reach 4 even with a complete change of rule, the rule cannot be compared:
        opposite direction in Q and T -> new variation, otherwise new region, rule not checked (step 4).
        Else "B given A" and "A given B" (LIMA's normDist); both above 4 -> new variation.
  2c    values: enough of T's rows in buckets where Q has none -> new region ("enough": FLOOR = "diada", LIMA's
        test on those rows above 4, or "share", 5% of T). Otherwise, does sharing A's (or B's) bucket make the two
        rows of a pair less often from different tables? Yes -> new distribution, no -> same information.
Step 3  every link same information -> same dataset if Q and T hold the same rows the same number of times.
Step 4  links "rule not checked": fit Q's rule (linear, exponential) and check T's rows against it.

Pairs of rows are drawn as LIMA draws them (batches of 100 * 2^b until every predicate's Beta is precise enough, at
most 0.0325 * rows^2); one pool of pairs per candidate serves every link.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from diada.core.diada_tool import _label_columns, invoke_diada_lima  # noqa: E402
from diada.core.LIMA.lima import Beta, norm_dist  # noqa: E402

warnings.filterwarnings("ignore")
BUCKETS, HIGH, LOW, SHARE_FLOOR, FIT_OK = 10, 4.0, 2.0, 0.05, 0.9
MIN_GRAD = float(np.float32(1e-6)) * 0.01


# ---------------------------------------------------------------- step 1: DIADA on each table

DIADA_SEEDS = 5  # DIADA's score for a pair varies with the pairs drawn (12 of 120 pairs of house sales go from below
                 # 2 to above 4 between seeds), so each table is scored with 5 seeds and a pair keeps its median


def scores(df: pd.DataFrame, seeds: int | None = None) -> dict:
    """DIADA's score for every pair of columns, the larger of its two directions (0 if DIADA reports none), median
    over `seeds` runs of LIMA with different seeds."""
    runs = []
    for seed in range(DIADA_SEEDS if seeds is None else seeds):
        s = invoke_diada_lima(df.reset_index(drop=True), BUCKETS, seed=42 + seed, verbose=False)
        m = {}
        for a, b, v in s[["column_1", "column_2", "soundness"]].itertuples(index=False):
            k = tuple(sorted((a, b)))
            m[k] = max(m.get(k, 0.0), float(v))
        runs.append(m)
    keys = set().union(*runs)
    return {k: float(np.median([r.get(k, 0.0) for r in runs])) for k in keys}


# ---------------------------------------------------------------- buckets over Q and T together

def pooled_codes(u: pd.DataFrame):
    """Integer bucket codes per column, cut as DIADA cuts them but over Q and T together. Empty cells get a bucket
    of their own. ordered[c] says whether a larger code means a larger value (for GT)."""
    lab = _label_columns(u.copy(), BUCKETS)
    codes, ordered = {}, {}
    for orig, col in zip(u.columns, lab.columns):
        s = lab[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            c = s.cat.codes.to_numpy().astype(np.int64)
            ordered[orig] = True
        elif pd.api.types.is_numeric_dtype(s):
            c = pd.Series(pd.factorize(s, sort=True)[0]).to_numpy().astype(np.int64)
            ordered[orig] = True
        else:
            c = pd.factorize(s.astype(str))[0].astype(np.int64)
            ordered[orig] = False
        c = np.where(c < 0, c.max() + 1, c)  # empty cells: one more bucket (pd.factorize/cat codes give -1)
        codes[orig] = c
    return codes, ordered


def draw_pairs(rows, codes, s, rng):
    """LIMA's schedule over every column's EQ and S_NE."""
    cap, total, b = 0.0325 * rows * rows, 0, 0
    xs, ys = [], []
    hits = {c: 0 for c in codes}
    hits["S_NE"] = 0
    while total < cap:
        n = 100 * (1 << min(b, 20))
        x = rng.integers(0, rows, n)
        y = (x + rng.integers(1, rows, n)) % rows
        xs.append(x), ys.append(y)
        total, b = total + n, b + 1
        for c, v in codes.items():
            hits[c] += int((v[x] == v[y]).sum())
        hits["S_NE"] += int((s[x] != s[y]).sum())
        if all(Beta(1 + h, 1 + total - h).grad <= MIN_GRAD for h in hits.values()):
            break
    return np.concatenate(xs), np.concatenate(ys)


def edge(match, sn):
    """Beta of the share of S_NE among the pairs matching `match` (LIMA's edge X -> S_NE)."""
    k, n = int((match & sn).sum()), int(match.sum())
    return Beta(1 + k, 1 + n - k)


def direction(code_a, code_b, x, y, keep):
    """+1 / -1 / 0: does a larger bucket of A go with a larger (or smaller) bucket of B, among the pairs `keep`?"""
    a, b = code_a[x[keep]], code_a[y[keep]]
    c, d = code_b[x[keep]], code_b[y[keep]]
    m = (a != b) & (c != d)
    up = int((((a > b) & (c > d)) | ((a < b) & (c < d)))[m].sum())
    down = int(m.sum()) - up
    v = norm_dist(Beta(1 + up, 1 + down), Beta(1 + down, 1 + up))
    return 1 if v > HIGH else -1 if v < -HIGH else 0


# ---------------------------------------------------------------- step 4: an external fit

def fit_shapes(q, t, a, b):
    """Shapes of Q's rule (B from A) that T's rows follow: share of T's rows within 2 sd of Q's errors."""
    out = {}
    if not (pd.api.types.is_numeric_dtype(q[a]) and pd.api.types.is_numeric_dtype(q[b])):
        return out
    qa, qb, ta, tb = (v.astype(float).to_numpy() for v in (q[a], q[b], t[a], t[b]))
    ok_q, ok_t = ~(np.isnan(qa) | np.isnan(qb)), ~(np.isnan(ta) | np.isnan(tb))
    qa, qb, ta, tb = qa[ok_q], qb[ok_q], ta[ok_t], tb[ok_t]
    if len(qa) < 10 or len(ta) < 10 or np.std(qa) == 0:
        return out
    k, c = np.polyfit(qa, qb, 1)
    sd = np.std(qb - (c + k * qa))
    out["linear"] = float((np.abs(tb - (c + k * ta)) <= 2 * sd).mean())
    if (qb > 0).all() and (tb > 0).all():
        k, c = np.polyfit(qa, np.log(qb), 1)
        sd = np.std(np.log(qb) - (c + k * qa))
        out["exponential"] = float((np.abs(np.log(tb) - (c + k * ta)) <= 2 * sd).mean())
    return out


# ---------------------------------------------------------------- the algorithm

def characterise(q: pd.DataFrame, t: pd.DataFrame, q_scores: dict | None = None, floor: str = "diada", seed: int = 0):
    cols = list(q.columns)
    rng = np.random.default_rng(seed)
    sq = scores(q) if q_scores is None else q_scores
    st = scores(t)
    out = dict(links=[], q_links=sum(v > HIGH for v in sq.values()), t_links=sum(v > HIGH for v in st.values()))
    if not any(v > HIGH for v in st.values()):
        return {**out, "table": "no information"}

    u = pd.concat([q[cols], t[cols]], ignore_index=True)
    s = np.r_[np.zeros(len(q), int), np.ones(len(t), int)]
    codes, ordered = pooled_codes(u)
    x, y = draw_pairs(len(u), codes, s, rng)
    sn = s[x] != s[y]
    eq = {c: codes[c][x] == codes[c][y] for c in cols}
    e0 = edge(np.ones(len(x), bool), sn)
    in_q = {c: np.isin(np.arange(codes[c].max() + 1), codes[c][s == 0]) for c in cols}

    pairs = sorted(k for k in set(sq) | set(st) if max(sq.get(k, 0), st.get(k, 0)) > HIGH)
    for a, b in pairs:
        vq, vt = sq.get((a, b), 0.0), st.get((a, b), 0.0)
        link = dict(a=a, b=b, score_q=round(vq, 1), score_t=round(vt, 1))
        if vt > HIGH and vq < LOW:
            out["links"].append({**link, "label": "new relationship"}); continue
        if vq > HIGH and vt < LOW:
            out["links"].append({**link, "label": "lost relationship"}); continue

        ea, eb, eab = edge(eq[a], sn), edge(eq[b], sn), edge(eq[a] & eq[b], sn)
        n_ab = int((eq[a] & eq[b]).sum())
        best = min(norm_dist(ea, Beta(1, 1 + n_ab)), norm_dist(eb, Beta(1, 1 + n_ab)))  # a complete change of rule
        b_given_a, a_given_b = norm_dist(ea, eab), norm_dist(eb, eab)
        link.update(b_given_a=round(b_given_a, 1), a_given_b=round(a_given_b, 1), best_possible=round(best, 1))
        if best <= HIGH:
            same_table = ~sn
            dq = direction(codes[a], codes[b], x, y, same_table & (s[x] == 0)) if ordered[a] and ordered[b] else 0
            dt = direction(codes[a], codes[b], x, y, same_table & (s[x] == 1)) if ordered[a] and ordered[b] else 0
            if dq * dt == -1:
                out["links"].append({**link, "label": "new variation", "why": "direction flipped"}); continue
            shapes = {f"{k} ({b} from {a})": v for k, v in fit_shapes(q, t, a, b).items()}
            shapes.update({f"{k} ({a} from {b})": v for k, v in fit_shapes(q, t, b, a).items()})
            ok = [k for k, v in shapes.items() if v >= FIT_OK]  # either direction: we do not know which drives which
            out["links"].append({**link, "label": "new region, rule not checked", "shapes": shapes,
                                 "step4": ("consistent: " + ", ".join(ok)) if ok else ("consistent with no shape" if shapes else "not checked")})
            continue
        if b_given_a > HIGH and a_given_b > HIGH:
            out["links"].append({**link, "label": "new variation"}); continue

        # 2c. New region first and directly: T's rows in buckets where Q has none. (The pair test below barely moves
        # for a small new value of a column with one dominant value, e.g. a category with 5% of T's rows.)
        new_rows = (~in_q[a][codes[a][s == 1]]) | (~in_q[b][codes[b][s == 1]])
        k = int(new_rows.sum())
        if floor == "diada":
            enough = norm_dist(Beta(1 + k, 1), Beta(1 + len(t), 1 + len(q))) > HIGH
        else:
            enough = k / len(t) >= SHARE_FLOOR
        va, vb = norm_dist(e0, ea), norm_dist(e0, eb)
        link.update(values_a=round(va, 1), values_b=round(vb, 1), t_outside=round(k / len(t), 3))
        if enough:
            out["links"].append({**link, "label": "new region"}); continue
        out["links"].append({**link, "label": "same information" if va <= HIGH and vb <= HIGH else "new distribution"})

    if out["links"] and all(l["label"] == "same information" for l in out["links"]):
        same = len(q) == len(t) and q[cols].astype(str).value_counts().equals(t[cols].astype(str).value_counts())
        out["table"] = "same dataset" if same else "same information"
    else:
        out["table"] = "-"
    return out


if __name__ == "__main__":
    import step2b_apart as A
    import step2b_examples as E
    pd.set_option("display.width", 220)
    for name, q, t, what in [(k, *v) for k, v in E.CASES.items()] + [("apart: " + k, *v) for k, v in A.CASES.items()]:
        r = characterise(q, t)
        print(name, "|", r["table"], "|", [(l["a"], l["b"], l["label"]) + ((l["step4"],) if "step4" in l else ()) for l in r["links"]])
