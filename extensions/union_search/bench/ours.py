"""
Our union profile (union_profile.py, with the fixes for errors 1, 2, 3a) on the benchmark, plus the
plain graph comparison (the original idea) as a baseline.

Same method as union_profile.py, with three changes:
  - counts with numpy (bincount) instead of pandas crosstabs, so wide candidates stay fast;
  - range check at level 2: a "weaker"/"stronger" link A-C is a range effect if S is independent of one
    endpoint given the other, alone or together with one column that S links to directly (part A).
    In T2-like cases (bigger flats) the transitive link rooms-price is explained once size is fixed;
  - the wrong-match rule: a directly shifted column whose links in Q all got weaker (new links of T may
    exist), instead of "all of its tested links got weaker".
Verdict categories: redundant / values (values differ, relations unchanged) / relations / broken /
wrong_match.

Run with:  python extensions/union_search/bench/ours.py
Writes extensions/union_search/bench/results/{ours_columns.csv, ours_links.csv, ours_verdicts.csv}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from diada.core.dataset_builder import build_soundness_graph
from diada.core.diada_tool import invoke_diada

BENCH = Path(__file__).parent
DATA, RES = BENCH / "data", BENCH / "results"
REPS, HALVES, MARGIN = 30, 200, 0.2


# ---------- counting ----------

def codes(col):
    if col.dtype == object or col.nunique() <= 10:
        return pd.factorize(col)[0]
    return pd.factorize(pd.qcut(col, 10, duplicates="drop"))[0]


def joint(*cs):
    out = np.zeros(len(cs[0]), dtype=np.int64)
    for c in cs:
        out = out * (int(c.max()) + 1) + c
    return pd.factorize(out)[0]


def mi(x, y):
    nx, ny = x.max() + 1, y.max() + 1
    p = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny) / len(x)
    pxy = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / pxy[nz])).sum())


def cmi(x, y, z):
    """I(x;y|z) = I(x; y,z) - I(x; z)."""
    return mi(x, joint(y, z)) - mi(x, z)


def shuffled(s, strata, rng):
    if strata is None:
        return rng.permutation(s)
    order = np.lexsort((rng.random(len(s)), strata))  # rows grouped by stratum, random order inside
    out = s.copy()
    out[order] = s[np.lexsort((np.arange(len(s)), strata))]
    return out


def floor(stat, s, rng, strata=None):
    vals = [stat(shuffled(s, strata, rng)) for _ in range(REPS)]
    return np.mean(vals) + 3 * np.std(vals)


# ---------- part A: which columns differ ----------

def part_a(b, cols, rng):
    s = b["S"]
    rows = []
    for x in cols:
        xv = b[x]
        m = mi(s, xv)
        conds = {y: cmi(s, xv, b[y]) for y in cols if y != x}
        lo, hi = min(conds, key=conds.get), max(conds, key=conds.get)
        rows.append({"column": x, "I(S;x)": m, "floor": floor(lambda sp: mi(sp, xv), s, rng),
                     "min I(S;x|y)": conds[lo], "by": lo,
                     "lo_floor": floor(lambda sp: cmi(sp, xv, b[lo]), s, rng, b[lo]),
                     "max I(S;x|y)": conds[hi], "given": hi,
                     "hi_floor": floor(lambda sp: cmi(sp, xv, b[hi]), s, rng, b[hi])})
    a = pd.DataFrame(rows)
    a["shift"] = a["I(S;x)"] > a["floor"]
    a["direct"] = a["shift"] & (a["min I(S;x|y)"] > a["lo_floor"])
    shifted = set(a.loc[a["shift"], "column"])
    a["hidden"] = ~a["shift"] & (a["max I(S;x|y)"] > a["hi_floor"]) & ~a["given"].isin(shifted)
    return a


# ---------- part B: which relations differ ----------

def pair_mi(a, c):
    n = len(a)
    agree = lambda k: (k * (k - 1)).sum() / (n * (n - 1.0))
    pa, pc, pac = agree(np.bincount(a)), agree(np.bincount(c)), agree(np.bincount(a * (c.max() + 1) + c))
    p = np.array([[pac, pa - pac], [pc - pac, 1 - pa - pc + pac]])
    rows, cols = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (rows @ cols)[nz])).sum())


def compare(q, t, a, c, rng):
    qa, qc, ta, tc = codes(q[a]), codes(q[c]), codes(t[a]), codes(t[c])
    sq, st = pair_mi(qa, qc), pair_mi(ta, tc)
    diffs = []
    for _ in range(HALVES):
        iq, it = rng.permutation(len(q))[: len(q) // 2], rng.permutation(len(t))[: len(t) // 2]
        diffs.append(pair_mi(ta[it], tc[it]) - pair_mi(qa[iq], qc[iq]))
    sd = np.std(diffs)
    lo, hi, delta = st - sq - 1.96 * sd, st - sq + 1.96 * sd, MARGIN * max(sq, st)
    dec = ("same" if -delta < lo and hi < delta else "weaker" if hi < -delta
           else "stronger" if lo > delta else "unsure")
    return {"pair": f"{a}|{c}", "strength_Q": sq, "strength_T": st, "ci_lo": lo, "ci_hi": hi,
            "delta": delta, "decision": dec}


def range_explained(b, a, c, direct, rng):
    s = b["S"]
    sets = [[a], [c]] + [[e, d] for d in direct if d not in (a, c) for e in (a, c)]
    for z in sets:
        other = c if z[0] == a else a
        zc = joint(*[b[v] for v in z])
        if cmi(s, b[other], zc) <= floor(lambda sp: cmi(sp, b[other], zc), s, rng, zc):
            return "+".join(z)
    return None


# ---------- verdict ----------

def verdict(direct, links, q_edges):
    changed = links[links.decision.isin(["weaker", "stronger"])]
    for x in sorted(direct):
        mine = links[links.pair.apply(lambda p: x in p.split("|") and tuple(sorted(p.split("|"))) in q_edges)]
        if len(mine) and (mine.decision == "weaker").all():
            return "wrong_match", [x]
    if changed.empty:
        return ("values", sorted(direct)) if direct else ("redundant", [])
    if not direct and (changed.decision == "weaker").all():
        return "broken", []
    return "relations", sorted(direct)


def diada_edges(df):
    g = build_soundness_graph(invoke_diada(df, 10, engine="jar", verbose=False), 4)
    return {tuple(sorted(e)) for e in g.edges()}


def profile(q, t, q_edges, rng):
    cols = list(q.columns)
    u = pd.concat([q.assign(S="Q"), t.assign(S="T")], ignore_index=True)
    b = {c: codes(u[c]) for c in cols + ["S"]}
    a = part_a(b, cols, rng)
    direct = set(a.loc[a["direct"], "column"])
    t_edges = diada_edges(t)
    links = pd.DataFrame([compare(q, t, x, y, rng) for x, y in sorted(q_edges | t_edges)])
    links["explained_by"] = None
    for i, r in links.iterrows():
        if r.decision in ("weaker", "stronger"):
            x, y = r.pair.split("|")
            z = range_explained(b, x, y, direct, rng)
            if z:
                links.at[i, "decision"], links.at[i, "explained_by"] = "range", z
    cat, cat_cols = verdict(direct, links, q_edges)
    return a, links, t_edges, direct, cat, cat_cols


def main():
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    a_rows, l_rows, v_rows = [], [], []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        meta = json.loads((d / "truth.json").read_text())
        q = pd.read_csv(d / "Q.csv")
        q_edges = diada_edges(q)
        print(f"\n##### {d.name}: Q edges {sorted(q_edges)}")
        for name, truth in meta["candidates"].items():
            t0 = time.time()
            t = pd.read_csv(d / "cand" / f"{name}.csv")
            a, links, t_edges, direct, cat, cat_cols = profile(q, t, q_edges, rng)
            hidden = sorted(a.loc[a["hidden"], "column"])
            exp_cat, exp_direct = truth["category"], truth["direct"]
            ok_cat = None if exp_cat is None else cat == exp_cat
            ok_cols = None if exp_direct is None else (
                cat_cols == sorted(exp_direct) if exp_cat in ("values", "wrong_match") else
                any(truth["changed_column"] in p.split("|") for p in links.loc[links.decision.isin(["weaker", "stronger"]), "pair"])
                if exp_cat == "relations" else True)
            row = {"base": d.name, "candidate": name, "expected": exp_cat, "expected_columns": exp_direct,
                   "verdict": cat, "verdict_columns": cat_cols, "category_ok": ok_cat, "columns_ok": ok_cols,
                   "direct": sorted(direct), "hidden": hidden,
                   "weaker": sorted(links.loc[links.decision == "weaker", "pair"]),
                   "stronger": sorted(links.loc[links.decision == "stronger", "pair"]),
                   "range": sorted(links.loc[links.decision == "range", "pair"]),
                   "n_same": int((links.decision == "same").sum()), "n_unsure": int((links.decision == "unsure").sum()),
                   "graph_added": len(t_edges - q_edges), "graph_lost": len(q_edges - t_edges),
                   "seconds": round(time.time() - t0, 1)}
            v_rows.append(row)
            a_rows.append(a.assign(base=d.name, candidate=name))
            l_rows.append(links.assign(base=d.name, candidate=name))
            print(f"{name:10s} expected {exp_cat} {exp_direct} | verdict {cat} {cat_cols} | direct {row['direct']} "
                  f"hidden {hidden} | weaker {row['weaker']} stronger {row['stronger']} range {row['range']} "
                  f"| graph +{row['graph_added']}/-{row['graph_lost']} | {row['seconds']} s")
    pd.concat(a_rows).to_csv(RES / "ours_columns.csv", index=False)
    pd.concat(l_rows).to_csv(RES / "ours_links.csv", index=False)
    pd.DataFrame(v_rows).to_csv(RES / "ours_verdicts.csv", index=False)


if __name__ == "__main__":
    main()
