"""
E2 pilot on the Kitana leave-one-out lake: compose once (gather wide tables without a target, then DIADA's graph),
then serve each query's target from the graph; scored with the Matryoshka paper's protocol (Table 5). DIADA only.
Run in the augbench image (see run.sh), after prepare.py and freyja_rank.py:
    python /diada/explorations/kitana/e2.py [n_queries]

Gather (no target involved), per-key tables from prepare.py, left joins on DBN (many-to-one, rows never grow):
  join quality, two variants
    freyja       Freyja's score of the candidate's key column for the query table's key column (freyja_rank.py)
    containment  the share of the table's keys the candidate also has
  stop           the elbow of the candidate ranking: candidates sorted by quality, the point furthest from the chord
                 between the best and the worst is the last one joined; candidates sharing no key are never joined;
                 at most MAX_COLUMNS columns per wide table (a candidate that does not fit is passed over)
  criterion 1    per table: every table T gets its own wide table (T + its elbow candidates); query T is served from it
  criterion 2    greedy, each table visited once: tables by number of keys (most first); the first unassigned one
                 seeds a wide table with its elbow candidates among the unassigned tables, all of them are assigned;
                 repeated until every table is assigned; query T is served from the wide table holding T
Compose: DIADA (edge_strength.strength: DIADA E, 10 buckets, patterns of at most 3, links z > 4) on each wide table
  holding a test query, once (timed)
Serve, for query T's target t (T's own columns are the query, so only other tables' columns are sent):
    direct links   t's linked columns
    1-hop          those and their linked columns
    top-20         the 20 direct links with the highest score
Score: matryoshka.evaluation: the query table prepared as the paper's categorical setup (key + its categorical
  features), the served columns left-joined on the key, evaluate_paper_protocol (leakage filter, imputation,
  tuned random forest, 5-fold CV); improvement = (base RMSE - augmented RMSE) / base RMSE * 100, the paper's.
Writes /kitana/results/e2_runs_<tag>.csv (one row per query, criterion, variant, rule), e2_wide.csv (the wide tables
built), e2_curves.json (each test query's quality curves), e2_groups.json (criterion 2's grouping).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path("/kitana")
OUT = ROOT / "results"
KEY = "DBN"
MAX_COLUMNS = 300
TOP_K = 20
SEED = 0
FILL = True  # missing values filled at random before DIADA (fill_missing); False = the first pilot (tag v1)


class Lake:
    def __init__(self):
        self.meta = {m["id"]: m for m in json.loads((ROOT / "meta.json").read_text())}
        self.ids = sorted(self.meta)
        self.keys = {i: set(pd.read_parquet(ROOT / "agg" / f"{i}.parquet", columns=[KEY])[KEY]) for i in self.ids}
        f = pd.read_csv(ROOT / "freyja_scores.csv")
        self.freyja = {(q, c): s for q, c, s in zip(f["query"], f.candidate, f.score)}
        self._agg = {}

    def agg(self, i: str) -> pd.DataFrame:
        if i not in self._agg:
            self._agg[i] = pd.read_parquet(ROOT / "agg" / f"{i}.parquet")
        return self._agg[i]

    def quality(self, variant: str, a: str, b: str) -> float:
        if variant == "freyja":
            return self.freyja.get((a, b), 0.0)
        return len(self.keys[a] & self.keys[b]) / max(len(self.keys[a]), 1)

    def ranked(self, variant: str, a: str, pool) -> list[tuple[str, float]]:
        cands = [b for b in pool if b != a and self.keys[a] & self.keys[b]]
        return sorted(((b, self.quality(variant, a, b)) for b in cands), key=lambda x: (-x[1], x[0]))


def elbow(scores: list[float]) -> int:
    """number of candidates up to and including the elbow of a descending curve"""
    n = len(scores)
    if n <= 2:
        return n
    y = np.asarray(scores, float)
    if y[0] == y[-1]:
        return n  # flat: no elbow, every candidate is as good
    x = np.linspace(0, 1, n)
    yn = (y - y[-1]) / (y[0] - y[-1])
    chord = 1 - x
    return int(np.argmax(np.abs(yn - chord))) + 1


def pick(lake: Lake, base: str, ranking) -> list[str]:
    """the elbow candidates that fit in MAX_COLUMNS (in ranking order)"""
    chosen, cols = [], lake.meta[base]["agg_columns"]
    for b, _ in ranking[:elbow([s for _, s in ranking])]:
        c = lake.meta[b]["agg_columns"]
        if cols + c <= MAX_COLUMNS:
            chosen.append(b)
            cols += c
    return chosen


def criterion1(lake: Lake, variant: str, t: str) -> tuple[str, list[str]]:
    return t, pick(lake, t, lake.ranked(variant, t, lake.ids))


def criterion2(lake: Lake, variant: str) -> list[tuple[str, list[str]]]:
    order = sorted(lake.ids, key=lambda i: (-len(lake.keys[i]), i))
    left, groups = set(order), []
    for seed in order:
        if seed not in left:
            continue
        left.discard(seed)
        chosen = pick(lake, seed, lake.ranked(variant, seed, sorted(left)))
        left -= set(chosen)
        groups.append((seed, chosen))
    return groups


def wide(lake: Lake, base: str, joined: list[str]) -> pd.DataFrame:
    w = lake.agg(base)
    for b in joined:
        w = w.merge(lake.agg(b), on=KEY, how="left")
    return w


def fill_missing(data: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """every missing value replaced by a value drawn at random from its column's observed values: a key absent from a
    joined table leaves all that table's columns empty for the same rows, and DIADA, which buckets 'missing' as a
    value, then links all of them (and the base table's columns) through the pattern of missing rows alone. Random
    draws make missingness carry no information, so a link needs dependence in the observed values (diluted by the
    filled rows, never created by them). Used for the graph only; serving sends the real values."""
    rng = np.random.default_rng(seed)
    out = data.copy()
    for c in out.columns:
        miss = out[c].isna().to_numpy()
        if miss.any():
            obs = out[c][~miss].to_numpy()
            out.loc[miss, c] = obs[rng.integers(0, len(obs), miss.sum())]
    return out


def compose(w: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    from compose_diada import labelled
    from edge_strength import strength
    data = w.drop(columns=[KEY]).reset_index(drop=True)
    data = data.loc[:, data.nunique(dropna=True) > 1]
    if FILL:
        data = fill_missing(data)
    for c in data.columns:
        if not pd.api.types.is_numeric_dtype(data[c]) or data[c].dtype == bool:
            data[c] = data[c].astype("category")
    t = time.perf_counter()
    edges, _ = strength(data, labelled(data), max_size=3)
    return edges, time.perf_counter() - t


def serve(edges: pd.DataFrame, target: str, own: str) -> dict[str, list[str]]:
    nb, z = {}, {}
    for a, b, s in zip(edges.a, edges.b, edges.z):
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
        z[frozenset((a, b))] = s
    other = lambda c: not c.startswith(own + "__")
    direct = {c for c in nb.get(target, ()) if other(c)}
    hop = set(direct)
    for c in nb.get(target, ()):
        hop |= {d for d in nb.get(c, ()) if other(d) and d != target}
    top = sorted(direct, key=lambda c: (-z[frozenset((target, c))], c))[:TOP_K]
    return {"direct links": sorted(direct), "1-hop": sorted(hop), "top-20": top}


def query_table(lake: Lake, t: str):
    """the paper's categorical setup: key + the query's categorical features, target numeric"""
    import polars as pl
    from matryoshka.evaluation import prepare_query_table_paper
    from prepare import read
    m = lake.meta[t]
    raw = read(ROOT / "tables" / m["file"])
    raw[m["target"]] = pd.to_numeric(raw[m["target"]], errors="coerce")
    feats = [c for c in m["features"] if c in raw.columns and c != m["target"]]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(raw[c]) or c == KEY]
    num = [c for c in feats if c not in cat]
    raw = raw[[c for c in dict.fromkeys([KEY] + feats + [m["target"]])]]
    for c in cat:
        raw[c] = raw[c].astype(str).where(raw[c].notna(), None)
    return prepare_query_table_paper(pl.from_pandas(raw), KEY, m["target"], categorical_features=cat,
                                     numeric_features=num, task="regression", setup="categorical")


def evaluate(q, served: pd.DataFrame | None, target: str) -> dict:
    import polars as pl
    from matryoshka.evaluation import evaluate_paper_protocol
    if served is not None:
        served = served.copy()
        for c in served.columns:
            if served[c].dtype == object:
                served[c] = served[c].astype("string")
    t = q if served is None or served.shape[1] <= 1 else \
        q.join(pl.from_pandas(served), on=KEY, how="left").select([c for c in q.columns if c != target] +
                                                                   [c for c in served.columns if c != KEY] + [target])
    t0 = time.perf_counter()
    r = evaluate_paper_protocol(t, KEY, target, "regression", n_jobs=8)
    return dict(rmse=r["rmse"], r2=r["r2"], leaky=len(r["leaky_columns"]), eval_s=time.perf_counter() - t0)


def test_queries(lake: Lake, n: int) -> list[str]:
    """n queries drawn with SEED among those of at most 20,000 rows; the first five drawn are the first pilot's, so
    n = 10 adds five new ones"""
    pool = [i for i in lake.ids if lake.meta[i]["query"] and lake.meta[i]["rows"] <= 20_000]
    return sorted(random.Random(SEED).sample(pool, n))


def main() -> None:
    n_queries = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    tag = sys.argv[2] if len(sys.argv) > 2 else "v2"
    OUT.mkdir(exist_ok=True)
    lake = Lake()
    tests = test_queries(lake, n_queries)
    print("test queries:", [(t, lake.meta[t]["file"][:45], lake.meta[t]["target"]) for t in tests], flush=True)
    curves = {t: {v: [s for _, s in lake.ranked(v, t, lake.ids)][:60] for v in ("freyja", "containment")}
              for t in tests}
    (OUT / f"e2_curves_{tag}.json").write_text(json.dumps(curves))
    groups = {v: criterion2(lake, v) for v in ("freyja", "containment")}
    (OUT / f"e2_groups_{tag}.json").write_text(json.dumps({v: [[s] + c for s, c in g] for v, g in groups.items()}))
    for v, g in groups.items():
        print(f"criterion 2, {v}: {len(g)} wide tables for {len(lake.ids)} tables; tables per wide table median "
              f"{np.median([1 + len(c) for _, c in g]):.0f}, max {max(1 + len(c) for _, c in g)}", flush=True)
    bases = {}
    for t in tests:
        q = query_table(lake, t)
        target = lake.meta[t]["target"]
        bases[t] = (q, evaluate(q, None, target))
        print(f"[{t}] base RMSE {bases[t][1]['rmse']:.4g} ({q.height} rows, {q.width - 2} features)", flush=True)
    runs, built, cache = [], [], {}
    for variant in ("freyja", "containment"):
        for crit in ("criterion 1", "criterion 2"):
            for t in tests:
                if crit == "criterion 1":
                    base, joined = criterion1(lake, variant, t)
                else:
                    base, joined = next((s, c) for s, c in groups[variant] if t == s or t in c)
                k = (base, tuple(joined))
                if k not in cache:
                    w = wide(lake, base, joined)
                    edges, sec = compose(w)
                    cache[k] = (w, edges, sec)
                    built.append(dict(variant=variant, criterion=crit, base=base, tables=1 + len(joined),
                                      rows=len(w), columns=w.shape[1] - 1, links=len(edges), diada_s=sec))
                    print(f"  wide table {base} + {len(joined)} tables ({variant}, {crit}): {len(w)} x {w.shape[1] - 1},"
                          f" {len(edges)} links, DIADA {sec:.1f} s", flush=True)
                w, edges, sec = cache[k]
                tcol = lake.meta[t]["target_column"]
                q, b = bases[t]
                target = lake.meta[t]["target"]
                rules = serve(edges, tcol, t) if tcol in w.columns else {r: [] for r in ("direct links", "1-hop", "top-20")}
                for rule, cols in rules.items():
                    r = evaluate(q, w[[KEY] + cols], target) if cols else dict(b)
                    imp = (b["rmse"] - r["rmse"]) / b["rmse"] * 100
                    runs.append(dict(query=t, file=lake.meta[t]["file"], target=target, variant=variant, criterion=crit,
                                     wide_base=base, wide_tables=1 + len(joined), wide_columns=w.shape[1] - 1,
                                     target_in_wide=tcol in w.columns, diada_s=sec, rule=rule, served=len(cols),
                                     base_rmse=b["rmse"], rmse=r["rmse"], improvement=imp, leaky=r.get("leaky", 0)))
                    print(f"[{t}] {variant:11s} {crit}: {rule:12s} {len(cols):3d} columns, RMSE {r['rmse']:.4g} "
                          f"({imp:+.1f}%)", flush=True)
                pd.DataFrame(runs).to_csv(OUT / f"e2_runs_{tag}.csv", index=False)
                pd.DataFrame(built).to_csv(OUT / f"e2_wide_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
