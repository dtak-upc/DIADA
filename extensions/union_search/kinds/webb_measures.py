"""
The measures of Understanding Concept Drift (Webb et al.) on our candidates: total variation on 5 equal-frequency bins over both tables.
  sigma(Z) for one column or a pair, and posterior drift sigma(y | x), equation 8. Plain estimates with no test, as in the paper.
The shuffle row is the same measure with rows reassigned to Q and T at random, to show how much is sampling noise.

Run with:  python webb_measures.py <data_dir> <out_csv>
           python webb_measures.py rule <data_dir> <out_csv>

The rule is ours, not the paper's, to see how far its numbers go without a person reading them. Over all columns and pairs, with the same shuffle:
  relation  some pair drifts more than either of its columns, by more than chance (gap = sigma(a, b) - max(sigma(a), sigma(b)))
  values    otherwise, some column drifts by more than chance
  same      otherwise
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CANDS = ["T1", "T2", "T3_level", "T3_flip", "T3_weak", "T4_blend", "T5"]
TABLES = ["drive_diagnosis", "jannis", "mice_protein", "miniboone", "students"]


def bins(c):
    if pd.api.types.is_numeric_dtype(c) and c.nunique() > 5:
        return pd.qcut(c, 5, labels=False, duplicates="drop").fillna(-1).astype(int).values
    return pd.factorize(c)[0]


def tv(s, *cols):
    z = pd.Series(list(zip(*cols)))
    p, q = z[s == 0].value_counts(normalize=True), z[s == 1].value_counts(normalize=True)
    return 0.5 * p.sub(q, fill_value=0).abs().sum()


def posterior(s, y, x):
    """Equation 8: distance of y's distribution within each value of x, weighted by x's average share."""
    total = 0.0
    for v in np.unique(x):
        m = x == v
        a, b = s[m] == 0, s[m] == 1
        wa, wb = a.sum() / (s == 0).sum(), b.sum() / (s == 1).sum()
        d = 1.0 if not a.any() or not b.any() else tv(s[m], y[m])
        total += (wa + wb) / 2 * d
    return total


def measures(s, x, y):
    return dict(x=tv(s, x), y=tv(s, y), pair=tv(s, x, y), y_given_x=posterior(s, y, x))


def main(data, out_csv):
    rows = []
    for table in TABLES:
        d = Path(data) / f"{table}_0"
        meta = json.load(open(d / "meta.json"))
        for name in CANDS:
            q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            u = pd.concat([q, t], ignore_index=True)
            x, y = bins(u[meta["x"]]), bins(u[meta["y"]])
            s = np.r_[np.zeros(len(q), dtype=int), np.ones(len(t), dtype=int)]
            rows.append(dict(table=table, candidate=name, truth=meta["candidates"][name], kind="real", **measures(s, x, y)))
            rows.append(dict(table=table, candidate=name, truth=meta["candidates"][name], kind="shuffled", **measures(np.random.default_rng(0).permutation(s), x, y)))
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def fast_tv(s, code, size):
    a, b = np.bincount(code[s == 0], minlength=size) / max((s == 0).sum(), 1), np.bincount(code[s == 1], minlength=size) / max((s == 1).sum(), 1)
    return 0.5 * np.abs(a - b).sum()


def rule(q, t, rng, reps=20, k=3):
    u = pd.concat([q, t], ignore_index=True)
    b = {c: bins(u[c]) for c in u.columns if u[c].nunique() > 1}
    b = {c: v - v.min() for c, v in b.items()}
    cols = list(b)
    sizes = {c: int(v.max()) + 1 for c, v in b.items()}
    pairs = [(i, j) for k, i in enumerate(cols) for j in cols[k + 1:]]
    joint = {(i, j): b[i] * sizes[j] + b[j] for i, j in pairs}
    s = np.r_[np.zeros(len(q), dtype=int), np.ones(len(t), dtype=int)]

    def stats(lab):
        one = {c: fast_tv(lab, b[c], sizes[c]) for c in cols}
        gap = {p: fast_tv(lab, joint[p], sizes[p[0]] * sizes[p[1]]) - max(one[p[0]], one[p[1]]) for p in pairs}
        return one, gap

    one, gap = stats(s)
    null = [stats(rng.permutation(s)) for _ in range(reps)]
    floor_one = (lambda v: np.mean(v) + k * np.std(v))([max(n[0].values()) for n in null])
    floor_gap = (lambda v: np.mean(v) + k * np.std(v))([max(n[1].values()) for n in null])
    named = [p for p in pairs if gap[p] > floor_gap]
    moved = [c for c in cols if one[c] > floor_one]
    answer = "relation" if named else "values" if moved else "same"
    return answer, "+".join(sorted({c for p in named for c in p} | set(moved)))


def apply_rule(data, out_csv):
    rows = []
    for d in sorted(p for p in Path(data).iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.load(open(d / "meta.json"))
        if meta["base"] not in TABLES and not meta["base"].startswith("cadrift"):
            continue
        for name, truth in meta["candidates"].items():
            own = d / f"q_{name}.csv"
            q, t = pd.read_csv(own if own.exists() else d / "q.csv"), pd.read_csv(d / f"{name}.csv")
            answer, cols = rule(q, t, np.random.default_rng(meta["seed"]))
            rows.append(dict(base=meta["base"], seed=meta["seed"], candidate=name, truth=truth, y=meta["y"], nodes="+".join(meta.get("nodes", [])), answer=answer, columns=cols))
    pd.DataFrame(rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    if sys.argv[1] == "rule":
        apply_rule(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2])
