"""
Target-guided join resolution on FREYJA's candidates (run in the augbench image).

FREYJA ranks candidate joins by column profiles; in the synthetic AutoFeat lakes every key column holds the same
values (k0 ... kN), so the profiles (and the value overlap, LSH's containment too) cannot tell the right key
(Key_0_0 = Key_0_0) from a wrong one (Key_0_0 = Key_1_1): all tie. A wrong-key join pairs each query row with an
unrelated row, so the table's columns come out independent of the target; the right one keeps the dependence.
Resolution, breadth-first from the query table, up to HOPS:
  candidates  for every table T not joined yet: every FREYJA candidate (T.t) of a non-float column c of a table R
              joined so far (FREYJA's top 50 per column, freyja_discovery.py's _freyja_candidates.json)
  test        T aligned to the query rows through R.c = T.t (keys normalized with process_key; a non-unique T.t
              aggregated per value: mean / mode), then each of T's columns against the target: the G-test on
              10-bucket codes (quantiles, equal values in one bucket; text: its 9 most frequent values + other;
              missing: its own bucket)
  choice      T joins through its candidate with the smallest p-value, if that p is below ALPHA / (the tests of
              the hop) (Bonferroni); otherwise T is not joined in this hop (a later hop may reach it)
  bridge      a T that fails may join as a bridge: its candidate is then scored by the smallest p of a table U
              reached through one of T's join columns (T.c2 = U.u, FREYJA's candidates), one hop of lookahead
              (the tables next to the query often hold keys only). Bonferroni: a table's own p over the hop's
              direct tests, a bridge's p over all of the hop's tests (lookahead included)
  sample      the tests use SAMPLE query rows (random, fixed seed): dependence shows on a few thousand rows, and
              aligning tens of thousands per candidate took minutes on jannis and miniboone
  join columns  a column of a joined table that itself depends on the target (G-test p < ALPHA) is not used to
              join further: the columns joined through it are functions of its values, so they only re-express
              it (an ID-like key is independent of the target and passes)
No column names are used. The joins come out in hop order, as compose_diada.materialize expects.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Q, RES, specs  # noqa: E402

HOPS, ALPHA, BUCKETS = 4, 0.01, 10
SAMPLE = int(os.environ.get("GUIDED_SAMPLE", 5000))
SPECS = specs()


def codes(v: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(v) and v.dtype != bool:
        # equal values share a bucket (ranking ties "first" splits them by row position, and the query files are
        # sorted by the target: a spurious dependence)
        c = pd.qcut(v, BUCKETS, labels=False, duplicates="drop") if v.nunique() > BUCKETS else pd.factorize(v)[0]
        c = pd.Series(c, index=v.index)
    else:
        top = v.value_counts().index[:BUCKETS - 1]
        c = pd.Series(pd.factorize(v.where(v.isin(top), "__other__").where(v.notna()))[0], index=v.index)
    return (c.fillna(-1).to_numpy().astype(np.int64) + 1)


def g_test(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import chi2
    ny = int(y.max()) + 1
    o = np.bincount(x * ny + y)
    cells = np.nonzero(o)[0]
    o = o[cells]
    xs, ys = cells // ny, cells % ny
    r, c, n = np.bincount(x), np.bincount(y, minlength=ny), len(x)
    g = 2 * float((o * np.log(o * n / (r[xs].astype(float) * c[ys]))).sum())
    dof = max(0, (int((r > 0).sum()) - 1) * (int((c > 0).sum()) - 1))
    return 1.0 if dof == 0 else float(chi2.sf(g, dof))


def resolve(lake: str, keep_aligned: bool = False, source: str = "freyja") -> dict:
    """the joins (FREYJA's candidates, target-guided) and the resolution's record"""
    from matryoshka.utils.common import process_key
    s = SPECS[lake]
    cand = json.loads((RES / lake / f"_{source}_candidates.json").read_text())  # freyja, lsh, mkoverlap (candidates.py)
    cands, unique = cand["candidates"], cand["unique"]
    t0 = time.perf_counter()
    base = f"query_{lake}"
    raw = pd.read_csv(Q / lake / f"raw_{s['query_table']}")
    if len(raw) > SAMPLE:
        raw = raw.sample(SAMPLE, random_state=0)
    y = codes(raw[s["target"]].astype(str))
    tables: dict = {}
    keyed: dict = {}

    class Keyed:
        """a table keyed by one of its columns (normalized, many-to-one): its other columns' rows, their codes
        (computed once, on the table's rows; 0 = missing) and their normalized values (to join further)"""
        def __init__(self, r: pd.DataFrame, feats: list, keys: pd.Series | None):
            self.r, self.feats = r.reset_index(drop=True), feats
            self.index = pd.Index(keys) if keys is not None else None
            self.codes = {x: codes(self.r[x]) for x in feats}
            self._norm = {}

        def norm(self, x):
            if x not in self._norm:
                self._norm[x] = self.r[x].map(process_key).to_numpy(object)
            return self._norm[x]

    def keyed_table(T: str, t: str):
        if (T, t) not in keyed:
            if T not in tables:
                tables[T] = pd.read_csv(f"/lakes/{lake}/{T}.csv", low_memory=False)
            right = tables[T]
            if t not in right.columns or len(right.columns) < 2:
                keyed[(T, t)] = None
            else:
                fs = [x for x in right.columns if x != t]
                r = right[fs].assign(__k__=right[t].map(process_key)).dropna(subset=["__k__"])
                if not unique.get(f"{T}	{t}", False):
                    agg = {x: ("mean" if pd.api.types.is_numeric_dtype(r[x]) and r[x].dtype != bool else
                               "first") for x in fs}  # (only for the test; materialize takes the mode)
                    r = r.groupby("__k__", as_index=False).agg(agg)
                else:
                    r = r.drop_duplicates("__k__")
                keyed[(T, t)] = Keyed(r[fs], fs, r["__k__"])
        return keyed[(T, t)]

    # an aligned table: (its Keyed, idx) with idx[i] its row for query row i (-1: no match)
    def column_codes(A, x):
        K, idx = A
        return np.where(idx >= 0, K.codes[x][np.maximum(idx, 0)], 0)

    def column_norm(A, x):
        K, idx = A
        v = K.norm(x)[np.maximum(idx, 0)]
        v[idx < 0] = None
        return v

    def align(A, x, T, t):
        K = keyed_table(T, t)
        if K is None:
            return None
        return K, K.index.get_indexer(pd.Index(column_norm(A, x)))

    def varies(c):
        return c.max() != c.min()

    def own(A):
        """the smallest p-value of an aligned table's columns against the target, and the tests made"""
        ps = [g_test(c, y) for x in A[0].feats if varies(c := column_codes(A, x))]
        return (min(ps) if ps else 1.0), len(ps)

    def join_column(A, x) -> bool:
        # a join through a column that itself depends on the target only re-expresses it (the joined columns
        # are functions of its values): such columns are features, not join keys
        c = column_codes(A, x)
        return not varies(c) or g_test(c, y) >= ALPHA

    def usable(T):
        return T not in aligned and T != base and Path(f"/lakes/{lake}/{T}.csv").exists()

    aligned = {base: (Keyed(raw[[s["key"]]], [s["key"]], None), np.arange(len(raw)))}
    frontier, joins, tests_total = [base], [], 0
    for hop in range(1, HOPS + 1):
        options = {}  # T -> [(p, join, aligned)], one per candidate join
        tests = 0
        for R in frontier:
            for c in aligned[R][0].feats:
                cl = cands.get(f"{R}	{c}", [])
                if not cl or (R != base and not join_column(aligned[R], c)):
                    continue
                for T, t, score in cl:
                    if not usable(T) or (A := align(aligned[R], c, T, t)) is None:
                        continue
                    p, n = own(A)
                    tests += n
                    if n:
                        options.setdefault(T, []).append(
                            (p, dict(hop=hop, left_table=R, left_column=c, right_table=T, right_column=t,
                                     freyja_score=score, p=p, bridge=""), A))
        # a table whose own columns are independent of the target may still be the bridge to one that is not
        # (in the synthetic lakes the tables next to the query often hold keys only): one hop of lookahead,
        # through its join columns, on each of its candidate joins
        own_level = ALPHA / max(tests, 1)
        for T, opts in options.items():
            if min(o[0] for o in opts) < own_level:
                continue
            for k, (p, j, A) in enumerate(opts):
                bp, via = 1.0, ""
                for c2 in A[0].feats:
                    cl = cands.get(f"{T}	{c2}", [])
                    if not cl or not join_column(A, c2):
                        continue
                    for U, u, _ in cl:
                        if U == T or not usable(U) or (B := align(A, c2, U, u)) is None:
                            continue
                        q, n = own(B)
                        tests += n
                        if q < bp:
                            bp, via = q, f"{T}.{c2} = {U}.{u}"
                if bp < 1.0:
                    opts[k] = (bp, dict(j, p=bp, bridge=via), A)
        tests_total += tests
        level = ALPHA / max(tests, 1)
        if os.environ.get("GUIDED_VERBOSE"):
            for T, o in sorted(options.items()):
                p, j, _ = min(o, key=lambda o: o[0])
                print(f"    hop {hop} {T}: best p {p:.1e} via {j['left_table']}.{j['left_column']} = {T}.{j['right_column']}"
                      f"{' bridge ' + j['bridge'] if j['bridge'] else ''} (level {level:.1e}, own level {own_level:.1e})")
        nxt = []
        for T, (p, j, A) in sorted(((T, min(o, key=lambda o: o[0])) for T, o in options.items()),
                                   key=lambda kv: kv[1][0]):
            if p < (level if j["bridge"] else own_level):  # own evidence: Bonferroni over the direct tests
                joins.append(j)
                aligned[T] = A
                nxt.append(T)
        frontier = nxt
        if not frontier:
            break
    out = dict(joins=joins, profile_s=cand["profile_s"], online_s=cand["online_s"] + time.perf_counter() - t0,
               freyja_s=cand["online_s"], resolve_s=time.perf_counter() - t0, tests=tests_total)
    if keep_aligned:  # as frames (the values, one row per sampled query row)
        out["aligned"] = {T: K.r.reindex(idx).set_axis(raw.index) if T != base else raw[[s["key"]]]
                          for T, (K, idx) in aligned.items()}
    return out


def agreement(lake: str, aligned: dict) -> dict:
    """per joined table: the share of the sampled query rows whose values (every column the table and its true-join
    version <lake>_tj share) equal the correct join's (build_tj.py); NaN on both sides counts as equal"""
    s = SPECS[lake]
    key = aligned[f"query_{lake}"][s["key"]].astype(str)
    out = {}
    for T, al in aligned.items():
        f = Path(f"/lakes/{lake}_tj/{T}.csv")
        if T == f"query_{lake}" or not f.exists():
            out[T] = None if T != f"query_{lake}" else out.get(T)
            continue
        tj = pd.read_csv(f, low_memory=False)
        tj[s["key"]] = tj[s["key"]].astype(str)
        true = key.to_frame().merge(tj, how="left", on=s["key"])
        true.index = al.index
        cols = [c for c in tj.columns if c != s["key"] and c in al.columns]
        if not cols:
            out[T] = None
            continue
        eq = np.ones(len(al), bool)
        for c in cols:
            a, b = al[c], true[c]
            same = (a.isna() & b.isna()) | (a.astype(str) == b.astype(str))
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                same |= np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
            eq &= same.to_numpy()
        out[T] = float(eq.mean())
    return {k: v for k, v in out.items() if k != f"query_{lake}"}


if __name__ == "__main__":
    rows = []
    args = sys.argv[1:]
    src = "freyja"
    if args and args[0].startswith("--source="):
        src, args = args[0].split("=", 1)[1], args[1:]
    for lake in args:
        r = resolve(lake, keep_aligned=True, source=src)
        ag = agreement(lake, r["aligned"]) if Path(f"/lakes/{lake}_tj").exists() else {}
        n_tj = len(list(Path(f"/lakes/{lake}_tj").glob("*.csv"))) if ag else None
        right = sum(1 for v in ag.values() if v is not None and v >= 0.99)
        print(f"[{lake}] {len(r['joins'])} joins, resolve {r['resolve_s']:.1f} s, {r['tests']} tests"
              + (f"; rows aligned as the correct join (>= 99% of rows): {right} of the {len(r['joins'])} joined, "
                 f"{n_tj} tables reachable" if ag else ""), flush=True)
        for j in r["joins"]:
            a = ag.get(j["right_table"])
            print(f"  hop {j['hop']}: {j['left_table']}.{j['left_column']} = {j['right_table']}.{j['right_column']} "
                  f"(p {j['p']:.1e}, FREYJA {j['freyja_score']:.3f})"
                  + (f"  rows as the correct join: {a:.0%}" if a is not None else ""), flush=True)
            rows.append(dict(lake=lake, source=src, **j, agreement=a))
        pd.DataFrame(rows).to_csv(RES / f"guided_joins_check_{src}.csv", index=False)
