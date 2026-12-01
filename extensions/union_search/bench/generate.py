"""
Semi-synthetic union benchmark: for a real base table, a query table Q and candidate tables T whose
contribution is known by construction.

Per base table (BASES):
  schema      the columns every table shares (identity alignment; truth.json records the true source
              of each candidate column, so a wrong alignment can be fed in later)
  Q's rows    the "Q population": coverage column X in its lower 60% and the natural group = group A
  held out    full_test (2000 random rows of the whole table, clean) and Q_test (1000 rows of the Q
              population), removed before anything else is drawn
Candidates (3000 rows each, drawn from the Q population minus Q and the held-out rows unless stated):
  redundant   a random sample                                          -> redundant
  small       a random sample of 300 rows                              -> redundant
  coverage    rows with X in its upper 40% (same group A)              -> values differ in X only
  natural     rows of group B (same X range); the group column is not  -> unknown (real heterogeneity,
              in the schema                                               judged by downstream utility)
  level       one column L rescaled (unit or currency change)          -> values differ in L only
  rule        the target re-paired to follow column W (its values      -> relations of the target change
              assigned by the rank of W plus noise; marginals unchanged)
  noise       every column shuffled independently                      -> relations broken
  wrong       column C holds another attribute D of the base table     -> wrong match on C

Run with:  python extensions/union_search/bench/generate.py
Writes extensions/union_search/bench/data/<base>/{Q.csv, Q_test.csv, full_test.csv, cand/<name>.csv, truth.json}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from diada import paths

OUT = Path(__file__).parent / "data"
N_Q, N_QTEST, N_FULLTEST, N_T, N_SMALL = 3000, 1000, 2000, 3000, 300

BANK_NAMES = {"V1": "age", "V2": "job", "V3": "marital", "V4": "education", "V5": "default", "V6": "balance",
              "V7": "housing", "V8": "loan", "V9": "contact", "V10": "day", "V11": "month", "V12": "duration",
              "V13": "campaign", "V14": "pdays", "V15": "previous", "V16": "poutcome"}

BASES = {
    "house_sales": dict(
        file="house_sales.csv", target="price", task="regression",
        schema=["price", "bedrooms", "bathrooms", "sqft_living", "grade", "yr_built", "lat", "long"],
        coverage="lat", group=("date_year", [0], [1]),            # sales of 2014 vs 2015
        level=("sqft_living", 0.0929, "square feet -> square metres"),
        rule=("yr_built",), wrong=("sqft_living", "sqft_lot")),
    "bank": dict(
        file="bank.csv", target="Class", task="classification", rename=BANK_NAMES,
        schema=["Class", "age", "job", "marital", "education", "balance", "housing", "duration", "campaign"],
        coverage="age", group=("contact", ["cellular"], ["unknown", "telephone"]),
        level=("balance", 1.5, "currency change"),
        rule=("campaign",), wrong=("campaign", "day")),
    "diamonds": dict(
        file="diamonds.csv", target="price", task="regression",
        schema=["price", "carat", "cut", "clarity", "table", "x"],
        coverage="carat", group=("color", list("DEF"), list("GHIJ")),
        level=("x", 0.1, "millimetres -> centimetres"),
        rule=("table",), wrong=("table", "depth")),
}


def rule_change(t, target, w, rng):
    """The target's own values, re-assigned so that they follow column w: sorted by rank(w) + noise."""
    z = pd.Series(t[w]).rank(pct=True).values + rng.normal(0, 0.15, len(t))
    out = t.copy()
    out[target] = np.sort(t[target].values)[np.argsort(np.argsort(z))]
    return out


def build(name, spec, rng):
    base = pd.read_csv(paths.DATA_DIR / "base_datasets" / spec["file"]).rename(columns=spec.get("rename", {}))
    base = base.sample(frac=1, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
    schema, target, x = spec["schema"], spec["target"], spec["coverage"]
    gcol, ga, gb = spec["group"]
    cut = base[x].quantile(0.6)
    low, in_a, in_b = base[x] <= cut, base[gcol].isin(ga), base[gcol].isin(gb)

    full_test = base.iloc[:N_FULLTEST]
    rest = base.iloc[N_FULLTEST:]
    qpop = rest[low.loc[rest.index] & in_a.loc[rest.index]]
    q_test, q, pool = qpop.iloc[:N_QTEST], qpop.iloc[N_QTEST:N_QTEST + N_Q], qpop.iloc[N_QTEST + N_Q:]
    draw = lambda df, n: df.sample(n=min(n, len(df)), random_state=int(rng.integers(1 << 30)))

    cands, truth = {}, {}
    cands["redundant"] = draw(pool, N_T)[schema]
    truth["redundant"] = dict(category="redundant", direct=[])
    cands["small"] = draw(pool, N_SMALL)[schema]
    truth["small"] = dict(category="redundant", direct=[])
    cov = rest[~low.loc[rest.index] & in_a.loc[rest.index]]
    cands["coverage"] = draw(cov, N_T)[schema]
    truth["coverage"] = dict(category="values", direct=[x], note=f"{x} in its upper 40%")
    nat = rest[low.loc[rest.index] & in_b.loc[rest.index]]
    cands["natural"] = draw(nat, N_T)[schema]
    truth["natural"] = dict(category=None, direct=None, note=f"{gcol} in {gb} instead of {ga}")
    lcol, factor, why = spec["level"]
    t = draw(pool, N_T)[schema].copy()
    t[lcol] = (t[lcol] * factor).round(4)
    cands["level"] = t
    truth["level"] = dict(category="values", direct=[lcol], note=f"{lcol} x {factor} ({why})")
    (w,) = spec["rule"]
    cands["rule"] = rule_change(draw(pool, N_T)[schema], target, w, rng)
    truth["rule"] = dict(category="relations", direct=[], changed_column=target, note=f"{target} follows {w}")
    t = draw(pool, N_T)[schema]
    cands["noise"] = t.apply(lambda c: rng.permutation(c.values))
    truth["noise"] = dict(category="broken", direct=[])
    ccol, dcol = spec["wrong"]
    t = draw(pool, N_T)
    t = t.assign(**{ccol: t[dcol].values})[schema]
    cands["wrong"] = t
    truth["wrong"] = dict(category="wrong_match", direct=[ccol], note=f"{ccol} holds {dcol}")

    d = OUT / name
    (d / "cand").mkdir(parents=True, exist_ok=True)
    q[schema].to_csv(d / "Q.csv", index=False)
    q_test[schema].to_csv(d / "Q_test.csv", index=False)
    full_test[schema].to_csv(d / "full_test.csv", index=False)
    for c, t in cands.items():
        t.reset_index(drop=True).to_csv(d / "cand" / f"{c}.csv", index=False)
    alignment = {c: {col: col for col in schema} for c in cands}
    alignment["wrong"][ccol] = dcol  # true source of each candidate column
    meta = dict(target=target, task=spec["task"], schema=schema, coverage_column=x,
                group=[gcol, ga, gb], candidates=truth, true_source=alignment,
                rows={"Q": len(q), "Q_test": len(q_test), "full_test": len(full_test),
                      **{c: len(t) for c, t in cands.items()}})
    (d / "truth.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"{name}: Q {len(q)}, pool {len(pool)}, " + ", ".join(f"{c} {len(t)}" for c, t in cands.items()))


def main():
    rng = np.random.default_rng(0)
    for name, spec in BASES.items():
        build(name, spec, rng)


if __name__ == "__main__":
    main()
