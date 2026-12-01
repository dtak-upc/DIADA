"""
"Compose once, predict anything": pilot of the reframed claim.

Claim: one target-agnostic composition gives, for ANY column taken as target, a feature set that
predicts about as well as a per-target supervised selection, while paying the discovery cost once.

Per dataset (data/base_datasets), one 80/20 train/test split (seed 0). The compositions are built
on the training rows only (DIADA's labelling, 10 buckets), once for all targets:
  DIADA V0       diada.core.LIMA (= the jar), edges with soundness > 4 (as in pc_mn_benchmark.py)
  G-test pairs   G-test on every pair, Bonferroni 0.01 (a one-shot pairwise dependence table)
  G-test level 1 the same, then drop A-C if independent given one current neighbour
  MI table       pairwise mutual information of the bucketed columns (ranked, no threshold)

Targets: the dataset's label plus N-1 random other columns. For each target, LightGBM (original
values, not buckets) on the training rows, scored on the test rows (accuracy for the label and
columns with <= 30 values, R^2 otherwise), with these feature sets (the target never among them):
  all                 every other column (reference)
  DIADA neighbours    the target's direct neighbours in DIADA's graph            -> k columns
  DIADA component     the target's connected component (CF2's group)
  G-test neighbours   direct neighbours in the G-test pairs graph
  G-test L1 neigh.    direct neighbours in the G-test level 1 graph
  MI top-k            the k columns with highest MI with the target (one-shot, same size as DIADA's)
  supervised top-k    per target: LightGBM on all columns, keep its k highest-gain columns, refit
                      (stand-in for per-target augmentation; its cost is paid for every target)
  random k            k random columns (mean of 3 draws)

Run with:  python explorations/compose_once_pilot.py [--datasets jannis] [--targets 20] [--predicates C|D]   (--targets 0: every column)
Writes results/compose_once/<dataset>_scores.csv and <dataset>_costs.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, r2_score

from diada import paths

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from compare_bnlearn import g_level1, g_pairs  # noqa: E402

OUT = paths.RESULTS_DIR / "compose_once"
BUCKETS = 10
SEED = 0
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=4, verbose=-1, random_state=SEED)


def codes_of(train: pd.DataFrame) -> dict:
    from diada.core.diada_tool import _label_columns
    lab = _label_columns(train.copy(), BUCKETS)
    return {c: pd.factorize(lab[lc].astype(str))[0].astype(np.int64) for c, lc in zip(train.columns, lab.columns)}


def mutual_info(x: np.ndarray, y: np.ndarray) -> float:
    t = np.bincount(x * (y.max() + 1) + y, minlength=(x.max() + 1) * (y.max() + 1)).reshape(x.max() + 1, -1) / len(x)
    px, py = t.sum(1, keepdims=True), t.sum(0, keepdims=True)
    m = t > 0
    return float((t[m] * np.log(t[m] / (px @ py)[m])).sum())


def compose(codes: dict, train: pd.DataFrame | None = None, predicates: str = "C") -> tuple[dict, dict]:
    """predicates: "C" = DIADA's default (10 buckets, {=, !=}); "D" = the same buckets, ordered,
    {=, !=, >, <=, <, >=}; "E" = the same buckets with the paper's {=, !=, <, >}
    (explorations/compose_once_predicates.py)"""
    from diada.core.LIMA import Dataset, LIMA
    nodes = list(codes)
    graphs, cost = {}, {}
    t = time.perf_counter()
    if predicates == "C":
        ds = Dataset(nodes, [np.ascontiguousarray(codes[c].astype(np.int32)) for c in nodes])
    else:
        from compose_once_predicates import dataset
        ds = dataset(train, {"D": "D buckets, ordered", "E": "E buckets, paper's"}[predicates])
    m = LIMA(ds, seed=42).run()
    s = np.maximum(m, m.T)
    graphs["DIADA"] = [(nodes[i], nodes[j]) for i, j in zip(*np.nonzero(np.triu(s > 4, 1)))]
    cost["DIADA"] = time.perf_counter() - t
    t = time.perf_counter()
    graphs["G-test"] = [tuple(sorted(e)) for e in g_pairs(codes, 0.01)]
    cost["G-test"] = time.perf_counter() - t
    t = time.perf_counter()
    graphs["G-test L1"] = [tuple(sorted(e)) for e in g_level1(codes)]
    cost["G-test L1"] = time.perf_counter() - t
    t = time.perf_counter()
    mi = {c: {d: mutual_info(codes[c], codes[d]) for d in nodes if d != c} for c in nodes}
    cost["MI table"] = time.perf_counter() - t
    out = {}
    for name, edges in graphs.items():
        g = nx.Graph(edges)
        g.add_nodes_from(nodes)
        out[name] = g
    return out, dict(cost=cost, mi=mi)


def classification(col: pd.Series, is_label: bool) -> bool:
    return is_label or not pd.api.types.is_numeric_dtype(col) or col.nunique() <= 30


def fit_score(train, test, target, feats, clf):
    if not feats:  # nothing related: the trivial predictor (majority class / the training mean)
        if clf:
            return float((test[target].astype(str) == train[target].astype(str).mode()[0]).mean()), 0.0, None
        return float(r2_score(test[target].values, np.full(len(test), train[target].mean()))), 0.0, None
    t = time.perf_counter()
    if clf:
        enc = {v: i for i, v in enumerate(sorted(train[target].astype(str).unique()))}
        ytr = train[target].astype(str).map(enc).values
        yte = test[target].astype(str).map(enc).fillna(-1).values
        model = lgb.LGBMClassifier(**PARAMS).fit(train[feats], ytr)
        score = accuracy_score(yte, model.predict(test[feats]))
    else:
        model = lgb.LGBMRegressor(**PARAMS).fit(train[feats], train[target].values)
        score = r2_score(test[target].values, model.predict(test[feats]))
    return float(score), time.perf_counter() - t, model


def load_split(name: str):
    """the dataset (cleaned) and its 80/20 split; also used by compose_once_matryoshka.py"""
    label = yaml.safe_load((ROOT / "benchmarks.yaml").read_text())[name]["target_column"]
    df = pd.read_csv(ROOT / "data" / "base_datasets" / f"{name}.csv")
    num = df.select_dtypes("number")
    df = df[~(num <= -999).all(axis=1)]  # miniboone: 173 rows with every value -999 (missing); they make R^2 trivial
    df = df.loc[:, df.nunique() > 1]
    for c in df.columns:  # LightGBM wants numbers or categories
        if not pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool:
            df[c] = df[c].astype("category")
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(df))
    cut = int(0.8 * len(df))
    train, test = df.iloc[idx[:cut]].reset_index(drop=True), df.iloc[idx[cut:]].reset_index(drop=True)
    return label, df, train, test, rng, idx[:cut]


def run(name: str, n_targets: int, predicates: str = "C") -> None:
    label, df, train, test, rng, _ = load_split(name)
    tag = "" if predicates == "C" else f"_{predicates}"
    print(f"{name}: {df.shape}, composing on {len(train)} training rows", flush=True)
    graphs, extra = compose(codes_of(train), train, predicates)
    print("  composition cost (s):", {k: round(v, 1) for k, v in extra["cost"].items()}, flush=True)
    print("  edges:", {k: g.number_of_edges() for k, g in graphs.items()},
          "| DIADA components:", sorted((len(c) for c in nx.connected_components(graphs["DIADA"])), reverse=True), flush=True)
    others = [c for c in df.columns if c != label]
    targets = [label] + (others if n_targets <= 0 else list(rng.choice(others, size=min(n_targets - 1, len(others)), replace=False)))
    rows = []
    for target in targets:
        clf = classification(df[target], target == label)
        allf = [c for c in df.columns if c != target]
        neigh = sorted(graphs["DIADA"].neighbors(target))
        k = len(neigh)
        sets = {
            "all": allf,
            "DIADA neighbours": neigh,
            "DIADA component": sorted(nx.node_connected_component(graphs["DIADA"], target) - {target}),
            "G-test neighbours": sorted(graphs["G-test"].neighbors(target)),
            "G-test L1 neighbours": sorted(graphs["G-test L1"].neighbors(target)),
            "MI top-k": sorted(extra["mi"][target], key=extra["mi"][target].get, reverse=True)[:k],
        }
        res = {}
        for m, feats in sets.items():
            score, sec, model = fit_score(train, test, target, feats, clf)
            res[m] = (score, len(feats), sec)
            if m == "all":
                t = time.perf_counter()
                gain = model.booster_.feature_importance("gain")
                top = [allf[i] for i in np.argsort(-gain)[:k]]
                s2, sec2, _ = fit_score(train, test, target, top, clf)
                res["supervised top-k"] = (s2, len(top), sec + sec2)  # cost: the full fit plus the refit
        rand = [fit_score(train, test, target, list(rng.choice(allf, size=k, replace=False)), clf)[0] for _ in range(3)] if k else [np.nan]
        res["random k"] = (float(np.mean(rand)), k, np.nan)
        for m, (score, n, sec) in res.items():
            rows.append(dict(dataset=name, target=target, task="clf" if clf else "reg", method=m, score=score,
                             n_features=n, fit_seconds=sec))
        line = "  ".join(f"{m.split()[0][:6]}{'/'+m.split()[1][:4] if ' ' in m else ''}={v[0]:.3f}({v[1]})" for m, v in res.items())
        print(f"  {target:>8} [{'clf' if clf else 'reg'}] {line}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}{tag}_scores.csv", index=False)
    (OUT / f"{name}{tag}_costs.json").write_text(json.dumps(dict(composition_seconds=extra["cost"],
        edges={k: g.number_of_edges() for k, g in graphs.items()}, targets=targets), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["jannis"])
    ap.add_argument("--targets", type=int, default=20)
    ap.add_argument("--predicates", choices=["C", "D", "E"], default="C", help="DIADA's predicates (see compose)")
    a = ap.parse_args()
    for name in a.datasets:
        run(name, a.targets, a.predicates)


if __name__ == "__main__":
    main()
