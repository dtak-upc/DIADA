"""
Benchmark for the five kinds of union of the paper's running example (T1-T5).

A real base table gives a query Q and candidates whose kind is known by construction. Columns are chosen by
a fixed procedure, not by hand:
  X, y   the strongest pair of continuous columns (Spearman below 0.95, so no near-copies), X the one with
         more strong partners
  W      a continuous schema column with no DIADA edge to y in Q, and the weakest link to it
Q is 3000 rows (fewer on small tables) with X in its lower 60%. Candidates are drawn from the rows Q did not
use; values rewritten in y keep y's precision, so that exact-value measures are not helped by long decimals.

  kind                  candidate    how it is built
  same                  T1           random rows of Q's population
                        T1_small     the same, a tenth of the rows
  region                T2           X in its upper 60%, so it overlaps Q on the 40-60% band
  region_unverifiable   T2_nolap     X in its upper 40%: no rows comparable with Q
  variation             T3_level     y moved up by half a (robust) standard deviation
                        T3_slope     y grows faster with X
                        T3_flip      y's values reversed by rank: same values, relations reversed
                        T3_weak      half of y's values shuffled: same values, weaker relations
  relationship          T4_blend     y re-paired to follow W too: same values
                        T4_add       y plus a term in W
  none                  T5           every column shuffled

Harder mixtures, reported apart:
  T2_T4 (relationship), T2_T3 (variation), T2_T5 (none), T2_nolap_T4 (region_unverifiable: nothing comparable)

Added for the comparison with statistical methods (build(..., extras=True); the draws above are unchanged):
  mix                   T_mix        Q's population, more of its large X, nothing beyond it
  relationship          T4_swap      y's values reassigned to follow W instead of X: same values
  region                T_saturate   y rebuilt as a saturating function of X, in Q and in T, with T as in T2: same rule, but a
                                     strong relation in Q's range and a weak one in T's. Comes with its own Q
  variation             T_form       y rebuilt in Q as linear in X and in T as cubic, with the same correlation. Own Q
  unit                  U_unit       y times 10. Outside the five kinds: a table in other units

Run with:  python extensions/union_search/kinds/generate.py    (prints the columns chosen per base)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "bench")]

from diada import paths  # noqa: E402
from diada.core.dataset_builder import build_soundness_graph  # noqa: E402
from diada.core.diada_tool import invoke_diada  # noqa: E402

DEV = ["flats", "house_sales"]
TEST = ["appliances", "avocado_sales", "bank", "covertype", "default_payment", "diamonds", "dry_beans", "nasa",
        "online_popularity", "pendigits", "pol", "superconductivity"]
HOLDOUT = ["drive_diagnosis", "jannis", "mice_protein", "miniboone", "students"]  # untouched until v2 was frozen
SCHEMA_SIZE, N_MAX = 10, 3000

KINDS = {"T1": "same", "T1_small": "same", "T2": "region", "T2_nolap": "region_unverifiable",
         "T3_level": "variation", "T3_slope": "variation", "T3_flip": "variation", "T3_weak": "variation",
         "T4_blend": "relationship", "T4_add": "relationship", "T5": "none"}
EXTRA = {"T_mix": "mix", "T4_swap": "relationship", "T_saturate": "region", "T_form": "variation", "U_unit": "unit"}
HARD = {"T2_T4": "relationship", "T2_T3": "variation", "T2_T5": "none", "T2_nolap_T4": "region_unverifiable"}


def edges(df):
    g = build_soundness_graph(invoke_diada(df, 10, engine="lima", verbose=False), 4)
    return {tuple(sorted(e)) for e in g.edges()}


def load(name):
    if name == "flats":
        import toy_union as ty
        return ty.flats(np.random.default_rng(12345), n=60000)[["size", "rooms", "year", "price"]]
    df = pd.read_csv(paths.DATA_DIR / "base_datasets" / f"{name}.csv")
    df = df[[c for c in df.columns if df[c].nunique() < len(df) * 0.95 or df[c].dtype != object]]
    return df.loc[:, df.nunique() > 1].dropna().reset_index(drop=True)


def continuous(df):
    return [c for c in df.select_dtypes("number").columns if df[c].nunique() >= 30]


def pick_pair(df, cont):
    rho = df[cont].sample(min(5000, len(df)), random_state=0).corr(method="spearman").abs()
    r = rho.where(np.triu(np.ones(rho.shape, dtype=bool), 1)).where(rho < 0.95)
    a, b = r.stack().idxmax()
    strong = (rho > 0.3).sum()
    return (a, b) if strong[a] >= strong[b] else (b, a)


def pick_pair_strict(df, cont):
    """v2: as pick_pair, but only a pair that Q can actually show: both columns vary in Q's population, and DIADA finds
    their link there. (v1 picked constant columns in pol, and an unrelated pair in bank, so T3 had nothing to change.)"""
    sample = df[cont].sample(min(5000, len(df)), random_state=0)
    rho = sample.corr(method="spearman").abs()
    r = rho.where(np.triu(np.ones(rho.shape, dtype=bool), 1)).where(rho < 0.95).stack().sort_values(ascending=False)
    strong = (rho > 0.3).sum()
    for (a, b), v in r.items():
        if v < 0.3:
            break
        x, y = (a, b) if strong[a] >= strong[b] else (b, a)
        pop = sample[sample[x] <= sample[x].quantile(0.6)]
        if pop[[x, y]].apply(lambda c: c.value_counts(normalize=True).iloc[0]).max() > 0.5 or min(pop[x].nunique(), pop[y].nunique()) < 30:
            continue
        if tuple(sorted((x, y))) in edges(pop[[x, y]].head(3000)):
            return x, y
    return None


def pick_schema(df, x, y, cont):
    rng = np.random.default_rng(0)
    others = [c for c in df.columns if c not in (x, y) and (c in cont or df[c].nunique() <= 20)]
    return [x, y] + list(rng.permutation(others)[: SCHEMA_SIZE - 2])


def pick_w(q, y, x, cont_schema):
    from ours import codes, pair_mi
    qe = edges(q)
    free = [c for c in cont_schema if c not in (x, y) and tuple(sorted((c, y))) not in qe]
    if not free:
        return None
    return min(free, key=lambda c: pair_mi(codes(q[c]), codes(q[y])))


def same_precision(new, old):
    new = pd.Series(np.asarray(new, dtype=float), index=old.index)
    if pd.api.types.is_integer_dtype(old):
        return new.round().astype(int)
    text = old.astype(str).str.split(".").str[-1]
    return new.round(int(min(text.str.len().median(), 6)))


def scale(v):
    q1, q3 = np.percentile(v, [25, 75])
    return (q3 - q1) / 1.35 or v.std() or 1.0


def by_rank(values, z):
    return np.sort(values)[np.argsort(np.argsort(z))]


def rank(v):
    return pd.Series(np.asarray(v)).rank(pct=True).values


def t3_level(t, x, y, w, sy, sx, sign, rng):
    return t.assign(**{y: same_precision(t[y] + 0.5 * sy, t[y])})


def t3_slope(t, x, y, w, sy, sx, sign, rng):
    return t.assign(**{y: same_precision(t[y] + sign * 0.5 * sy * (t[x] - t[x].mean()) / sx, t[y])})


def t3_flip(t, x, y, w, sy, sx, sign, rng):
    return t.assign(**{y: by_rank(t[y].values, -rank(t[y]) + rng.normal(0, 1e-6, len(t)))})


def t3_weak(t, x, y, w, sy, sx, sign, rng):
    out, idx = t[y].values.copy(), rng.permutation(len(t))[: len(t) // 2]
    out[idx] = rng.permutation(out[idx])
    return t.assign(**{y: out})


def t4_blend(t, x, y, w, sy, sx, sign, rng):
    z = 0.5 * rank(t[y]) + 0.5 * rank(t[w]) + rng.normal(0, 1e-6, len(t))
    return t.assign(**{y: by_rank(t[y].values, z)})


def t4_add(t, x, y, w, sy, sx, sign, rng):
    return t.assign(**{y: same_precision(t[y] + sy * (t[w] - t[w].mean()) / scale(t[w].values), t[y])})


def shuffled_all(t, rng):
    return t.apply(lambda c: rng.permutation(c.values))


def normal_rank(v):
    from scipy.stats import norm
    return norm.ppf(np.clip(rank(v), 0.001, 0.999))


def t_mix(pop, x, n, rng):
    return pop.sample(n=min(n, len(pop)), weights=rank(pop[x]) ** 3, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)


def t_saturate(q, t, x, y, sy, rng):
    lo, hi = q[x].min(), q[x].quantile(0.9)
    rule = lambda d: sy * 2 * (1 - np.exp(-3 * np.clip((d[x] - lo) / max(hi - lo, 1e-9), 0, None))) + rng.normal(0, 0.1 * sy, len(d))
    return q.assign(**{y: same_precision(rule(q), q[y])}), t.assign(**{y: same_precision(rule(t), t[y])})


def t_form(q, t, x, y, sy, rng):
    """Same Pearson correlation with X (0.7 under a normal X), linear in Q, cubic in T."""
    zq, zt = normal_rank(q[x]), normal_rank(t[x])
    yq = sy * (zq + rng.normal(0, 1.02, len(q)))
    yt = sy * (zt ** 3 / np.sqrt(15) + rng.normal(0, 0.475, len(t)))
    return q.assign(**{y: same_precision(yq, q[y])}), t.assign(**{y: same_precision(yt, t[y])})


def add_extras(out, pop, pool, upper, x, y, w, sy, rng, n):
    q, c = out["q"], out["cands"]
    c["T_mix"] = t_mix(pool, x, n, rng)
    t = draw_from(pool, n, rng)
    z = rank(t[w]) + rng.normal(0, 0.15, len(t))
    c["T4_swap"] = t.assign(**{y: by_rank(t[y].values, z)})
    qs, c["T_saturate"] = t_saturate(q, draw_from(upper, n, rng), x, y, sy, rng)
    qf, c["T_form"] = t_form(q, draw_from(pool, n, rng), x, y, sy, rng)
    t = draw_from(pool, n, rng)
    c["U_unit"] = t.assign(**{y: same_precision(t[y] * 10, t[y])})
    out["own_q"] = {"T_saturate": qs, "T_form": qf}


def draw_from(d, k, rng):
    return d.sample(n=min(k, len(d)), random_state=int(rng.integers(1 << 30))).reset_index(drop=True)


def build(name, seed, base=None, hard=True, strict=False, extras=False):
    """Q, the candidates, and the columns used. Everything is a function of (name, seed)."""
    df = load(name) if base is None else base
    cont = continuous(df)
    picked = pick_pair_strict(df, cont) if strict else pick_pair(df, cont)
    if picked is None:
        return None
    x, y = picked
    schema = pick_schema(df, x, y, cont)
    rng = np.random.default_rng(1000 + seed)
    df = df[schema].sample(frac=1, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
    low, high = df[x].quantile(0.6), df[x].quantile(0.4)
    n = min(N_MAX, int(len(df) * 0.24))
    pop = df[df[x] <= low]
    q, pool = pop.iloc[:n], pop.iloc[n:]
    draw = lambda d, k=n: d.sample(n=min(k, len(d)), random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
    upper = df[df[x] >= high].drop(index=q.index, errors="ignore")
    nolap = df[df[x] > low]
    w = pick_w(q, y, x, [c for c in schema if c in cont])
    if w is None:
        return None
    sy, sx = scale(q[y].values), scale(q[x].values)
    sign = float(np.sign(q[[x, y]].corr(method="spearman").iloc[0, 1]) or 1)
    args = (x, y, w, sy, sx, sign, rng)
    c = {"T1": draw(pool), "T1_small": draw(pool, n // 10), "T2": draw(upper), "T2_nolap": draw(nolap),
         "T3_level": t3_level(draw(pool), *args), "T3_slope": t3_slope(draw(pool), *args),
         "T3_flip": t3_flip(draw(pool), *args), "T3_weak": t3_weak(draw(pool), *args),
         "T4_blend": t4_blend(draw(pool), *args), "T4_add": t4_add(draw(pool), *args),
         "T5": shuffled_all(draw(pool), rng)}
    if hard:
        c.update({"T2_T4": t4_blend(draw(upper), *args), "T2_T3": t3_flip(draw(upper), *args),
                  "T2_T5": shuffled_all(draw(upper), rng), "T2_nolap_T4": t4_blend(draw(nolap), *args)})
    out = dict(q=q.reset_index(drop=True), cands=c, x=x, y=y, w=w, schema=schema, n=n, own_q={})
    if extras:
        add_extras(out, pop, pool, upper, x, y, w, sy, rng, n)
    return out


if __name__ == "__main__":
    for b in DEV + TEST:
        r = build(b, 0, hard=False)
        print(f"{b:20s}" + ("no W" if r is None else f"n {r['n']:5d} cols {len(r['schema']):2d} X {r['x']} y {r['y']} W {r['w']}"))
