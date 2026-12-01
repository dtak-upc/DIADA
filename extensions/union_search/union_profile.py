"""
Fixes for the three errors found with toy_union.py, on the same seven candidates (T1..T7).

Part A, which columns does T change (unchanged from toy_union.union_view): Q and T stacked with a source
  column S; a column x is "shifted" if I(S;x) is above its shuffle floor, "direct" if it stays above
  the floor once the column that best explains it is known (level 1, as V2/V3).
  Fix for error 1: the "hidden" flags (S-x appears only once some y is known) are kept only when y has
  no shift of its own; conditioning on a column that T changed (a collider) created the false ones.

Part B, which relations does T change (fixes errors 2 and 3a): for every edge of DIADA's graph of Q or
  of T (jar, soundness > 4), the strength of the link inside Q and inside T, compared.
  Strength: DIADA's language, pairs of rows of the same table (ordered, self-pairs included, as in
  explorations/v1_cmi.py): mutual information between "the two rows agree on A" and "agree on C",
  counted exactly. Each table is bucketed on its own (10 quantile buckets, or the values if at most
  10), so the comparison is about the relation, not about where the values lie (part A covers that).
  Decision: d = strength_T - strength_Q, 95% interval from half-samples of the rows of Q and of T
  (without replacement: a bootstrap duplicates rows, which looks like extra agreement and made small
  tables look "stronger"), margin delta = 20% of the larger strength:
    same      the interval lies inside (-delta, +delta)
    weaker    the interval lies below -delta;  stronger  above +delta
    unsure    anything else
  Range check: a "weaker"/"stronger" link is a relation change only if both rules changed, P(C|A) and
  P(A|C) (I(S;C|A), I(S;A|C) above their floors on the stacked table). If one is the same, the strength
  moved only because T covers a different range of the other column: decision "range" (T2 bigger flats:
  rooms follow size by the same rule, but a wider range of sizes makes the link stronger).

Verdict per candidate from both parts (rules written knowing the candidates; a sanity check).
Seeds 0..4 (seed 0 = the tables of toy_union.py).

Run with:  python extensions/union_search/union_profile.py
Writes extensions/union_search/out/{profile_partA.csv, profile_partB.csv, profile_verdicts.csv}
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from toy_union import OUT, buckets, candidates, cmi, diada_edges, flats, floor, union_view  # noqa: E402

SEEDS = range(5)
MARGIN = 0.2
HALVES = 200

# what was built into each candidate
EXPECTED_DIRECT = {"T1_same": set(), "T2_bigger": {"size"}, "T3_pricier": {"price"}, "T4_regulated": {"price"},
                   "T5_noise": set(), "T6_misalign": {"rooms"}, "T7_small": set()}
# pairs whose relation must change; every other tested pair must be "same" (T7: "same" or "unsure");
# T4 zone-price is free (price's rule changed, its link to zone may or may not)
EXPECTED_CHANGED = {"T4_regulated": {("price", "size"), ("price", "rooms"), ("price", "year")},
                    "T5_noise": {("price", "rooms"), ("price", "size"), ("price", "zone"), ("rooms", "size")},
                    "T6_misalign": {("price", "rooms"), ("rooms", "size")}}
FREE = {"T4_regulated": {("price", "zone")}}


# ---------- part B ----------

def own_buckets(col):
    if col.dtype == object or col.nunique() <= 10:
        return pd.factorize(col)[0]
    return pd.factorize(pd.qcut(col, 10, duplicates="drop"))[0]


def pair_mi(a, c):
    """MI (bits) between 'agree on A' and 'agree on C' over all pairs of two different rows."""
    n = len(a)
    agree = lambda k: (k * (k - 1)).sum() / (n * (n - 1.0))
    pa, pc = agree(np.bincount(a)), agree(np.bincount(c))
    pac = agree(np.bincount(a * (c.max() + 1) + c))
    p = np.array([[pac, pa - pac], [pc - pac, 1 - pa - pc + pac]])
    rows, cols = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (rows @ cols)[nz])).sum())


def compare_relation(q, t, a, c, rng):
    qa, qc, ta, tc = own_buckets(q[a]), own_buckets(q[c]), own_buckets(t[a]), own_buckets(t[c])
    sq, st = pair_mi(qa, qc), pair_mi(ta, tc)
    # half-sampling (delete-n/2 jackknife): halves drawn without replacement, so no duplicated rows;
    # the variance of the full-sample difference is the variance over halves times (n - n/2) / (n/2) = 1
    diffs = []
    for _ in range(HALVES):
        iq, it = rng.permutation(len(q))[: len(q) // 2], rng.permutation(len(t))[: len(t) // 2]
        diffs.append(pair_mi(ta[it], tc[it]) - pair_mi(qa[iq], qc[iq]))
    sd = np.std(diffs)
    lo, hi = st - sq - 1.96 * sd, st - sq + 1.96 * sd
    delta = MARGIN * max(sq, st)
    if -delta < lo and hi < delta:
        dec = "same"
    elif hi < -delta:
        dec = "weaker"
    elif lo > delta:
        dec = "stronger"
    else:
        dec = "unsure"
    return {"pair": f"{a}-{c}", "strength_Q": sq, "strength_T": st, "ratio": st / sq if sq > 0 else np.inf,
            "ci_lo": lo, "ci_hi": hi, "delta": delta, "decision": dec}


def same_rule(q, t, a, c, rng):
    """Is P(C|A) or P(A|C) the same in Q and T? On common buckets of the stacked table:
    I(S;C|A) and I(S;A|C) against their floors (S shuffled within the conditioning column)."""
    b = buckets(pd.concat([q[[a, c]].assign(S="Q"), t[[a, c]].assign(S="T")], ignore_index=True))
    s, av, cv = b["S"].values, b[a].values, b[c].values
    c_given_a, a_given_c = cmi(s, cv, av), cmi(s, av, cv)
    preserved = (c_given_a <= floor(lambda sp: cmi(sp, cv, av), s, rng, strata=av)
                 or a_given_c <= floor(lambda sp: cmi(sp, av, cv), s, rng, strata=cv))
    return preserved, c_given_a, a_given_c


# ---------- verdict ----------

def verdict(direct, b):
    changed = b[b.decision.isin(["weaker", "stronger"])]
    unsure = b[b.decision == "unsure"]
    if not direct and changed.empty:
        return "redundant" + (f" (unsure: {', '.join(unsure.pair)})" if len(unsure) else "")
    if direct and changed.empty:
        return f"same relations, different values in {sorted(direct)}"
    orphans = []
    for x in direct:
        mine = b[b.pair.str.split("-").apply(lambda p: x in p)]
        if len(mine) and (mine.decision == "weaker").all():
            orphans.append(x)
    if orphans:
        return f"suspicious: {orphans} lost all relations and changed values (wrong match?)"
    if not direct and (changed.decision == "weaker").all():
        return "suspicious: relations broken, values unchanged (noise / scrambled rows?)"
    weaker = ", ".join(changed[changed.decision == "weaker"].pair)
    stronger = ", ".join(changed[changed.decision == "stronger"].pair)
    return f"relations changed (weaker: {weaker or '-'}; stronger: {stronger or '-'}); values differ in {sorted(direct)}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a_rows, b_rows, v_rows = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        q = flats(rng)
        cands = candidates(rng)
        gq = diada_edges(q)
        for name, t in cands.items():
            # part A (+ fix for error 1)
            uv, _ = union_view(q, t, rng)
            shifted = set(uv.loc[uv["shift"], "column"])
            uv["hidden_rule"] = uv["hidden"] & ~uv["given"].isin(shifted)
            direct = set(uv.loc[uv["direct"], "column"])
            # part B
            pairs = sorted(gq | diada_edges(t))
            b = pd.DataFrame([compare_relation(q, t, a, c, rng) for a, c in pairs])
            b["I(S;c|a)"], b["I(S;a|c)"] = np.nan, np.nan
            for i, (a, c) in enumerate(pairs):
                if b.at[i, "decision"] in ("weaker", "stronger"):
                    kept, c_a, a_c = same_rule(q, t, a, c, rng)
                    b.loc[i, ["I(S;c|a)", "I(S;a|c)"]] = c_a, a_c
                    if kept:
                        b.at[i, "decision"] = "range"  # same rule, the strength follows a shifted column
            v = verdict(direct, b)
            # scoring against what was built
            changed = {tuple(p.split("-")) for p in b.loc[b.decision.isin(["weaker", "stronger"]), "pair"]}
            same_ok = {"same", "unsure", "range"}  # B_ok: no false change, every built change found
            exp_changed = EXPECTED_CHANGED.get(name, set())
            b_ok = all((tuple(p.split("-")) in exp_changed and d in ("weaker", "stronger"))
                       or (tuple(p.split("-")) not in exp_changed and d in same_ok)
                       or tuple(p.split("-")) in FREE.get(name, set())
                       for p, d in zip(b.pair, b.decision))
            v_rows.append({"seed": seed, "candidate": name, "direct": sorted(direct),
                           "n_same": int((b.decision == "same").sum()), "n_unsure": int((b.decision == "unsure").sum()),
                           "n_range": int((b.decision == "range").sum()),
                           "A_ok": direct == EXPECTED_DIRECT[name],
                           "hidden_raw": sorted(uv.loc[uv["hidden"], "column"]),
                           "hidden_rule": sorted(uv.loc[uv["hidden_rule"], "column"]),
                           "changed": sorted(changed), "B_ok": b_ok, "verdict": v})
            a_rows.append(uv.assign(seed=seed, candidate=name))
            b_rows.append(b.assign(seed=seed, candidate=name))
            if seed == 0:
                print(f"\n=== {name}")
                print(f"part A  direct {sorted(direct)} | hidden raw {v_rows[-1]['hidden_raw']} "
                      f"| hidden after rule {v_rows[-1]['hidden_rule']}")
                print(b.round(4).to_string(index=False))
                print("verdict:", v)

    pd.concat(a_rows).to_csv(OUT / "profile_partA.csv", index=False)
    pd.concat(b_rows).to_csv(OUT / "profile_partB.csv", index=False)
    vr = pd.DataFrame(v_rows)
    vr.to_csv(OUT / "profile_verdicts.csv", index=False)
    print("\n=== all seeds")
    print(vr[["seed", "candidate", "A_ok", "B_ok", "n_same", "n_unsure", "n_range", "hidden_raw", "hidden_rule",
              "verdict"]].to_string(index=False))
    print("\nA correct per candidate:", vr.groupby("candidate")["A_ok"].sum().to_dict())
    print("B correct per candidate:", vr.groupby("candidate")["B_ok"].sum().to_dict())


if __name__ == "__main__":
    main()
