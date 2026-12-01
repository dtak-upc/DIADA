"""
How good are the columns each method links to the target? Cheap models predicting the target from
only the target's direct neighbours in each method's graph (MN benchmarks, explorations/pc_mn_benchmark.py).

Graphs: the edge lists saved in results/mn_benchmark (and results/pc_screened); DIADA V0 and G-test
level 1 recomputed here when not saved. References: all columns, the real columns, no column
(majority class).

Models (on the original values of data/noise_mn, not DIADA's buckets): logistic regression
(standardized numbers, one-hot categories) and scikit-learn's HistGradientBoosting; 5-fold stratified
cross-validated accuracy, seed 0.

Run with:  python explorations/mn_target_models.py [--datasets jannis students]
Writes results/mn_benchmark/target_models.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from diada import paths

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pc_mn_benchmark import role  # noqa: E402

RES = paths.RESULTS_DIR / "mn_benchmark"
GRAPHS = {"DIADA V0": "DIADA_V0", "DIADA V1 (two-sided)": "DIADA_V1_two-sided", "DIADA V1.cmi_exact": "DIADA_V1.cmi_exact",
          "DIADA V1.cmi_exact (90%)": "DIADA_V1.cmi_exact_m0.1",
          "DIADA V0 + PC-stable max1": "DIADA_V0_+_PC-stable_max1", "PC-stable max1": "PC-stable_max1", "G-test level 1": "G-test_level_1"}


def graph_edges(name: str, method: str, cache: Path):
    f = RES / f"edges_{name}_{GRAPHS[method]}.json"
    if method == "PC-stable max1" and not f.exists():
        f = paths.RESULTS_DIR / "pc_screened" / f"edges_{name}_0_complete_max1.json"
    if f.exists():
        return json.loads(f.read_text())
    z = np.load(cache / f"{name}_mn.npz")  # not saved: recompute (DIADA V0, G-test level 1)
    nodes, codes = [str(n) for n in z["nodes"]], z["codes"]
    if method == "DIADA V0":
        from diada.core.LIMA import Dataset, LIMA
        m = LIMA(Dataset(nodes, [np.ascontiguousarray(codes[:, i]) for i in range(len(nodes))]), seed=42).run()
        s = np.maximum(m, m.T)
        edges = [[nodes[i], nodes[j]] for i, j in zip(*np.nonzero(np.triu(s > 4, 1)))]
    elif method == "G-test level 1":
        from compare_bnlearn import g_level1
        edges = [sorted(e) for e in g_level1({c: codes[:, i].astype(np.int64) for i, c in enumerate(nodes)})]
    else:
        return None
    f.write_text(json.dumps(edges))
    return edges


def evaluate(df: pd.DataFrame, target: str, features: list) -> dict:
    y = df[target].astype(str).values
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    if not features:
        p = pd.Series(y).value_counts(normalize=True).iloc[0]
        return dict(logistic=round(p, 4), boosting=round(p, 4))
    X = df[features]
    cat = [c for c in features if not pd.api.types.is_numeric_dtype(X[c]) or X[c].nunique() <= 10]
    num = [c for c in features if c not in cat]
    Xs = X.copy()
    for c in cat:
        Xs[c] = Xs[c].astype(str)
    for c in num:
        Xs[c] = Xs[c].astype(float).fillna(Xs[c].median())
    lr = make_pipeline(ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat)]),
                       LogisticRegression(max_iter=2000))
    hgb = make_pipeline(ColumnTransformer([("n", "passthrough", num),
                                           ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)]),
                        HistGradientBoostingClassifier(max_iter=200, random_state=0,
                                                       categorical_features=list(range(len(num), len(num) + len(cat))) or None))
    return dict(logistic=round(cross_val_score(lr, Xs, y, cv=cv).mean(), 4), boosting=round(cross_val_score(hgb, Xs, y, cv=cv).mean(), 4))


def main() -> None:
    import tempfile
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["jannis", "students"])
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_mn_cache"))
    args = parser.parse_args()
    bench = yaml.safe_load(open(ROOT / "benchmarks.yaml"))
    rows = []
    for name in args.datasets:
        target = bench[name]["target_column"]
        df = pd.read_csv(ROOT / "data" / "noise_mn" / f"{name}_mn_noise.csv")
        cols = [c for c in df.columns if c != target]
        sets = {"no column (majority class)": [], "all columns": cols, "real columns only": [c for c in cols if role(c) == "real"]}
        for method in GRAPHS:
            e = graph_edges(name, method, Path(args.cache))
            if e is None:
                continue
            g = nx.Graph(map(tuple, e))
            sets[f"{method}: target's neighbours"] = sorted(g.neighbors(target)) if target in g else []
        for label, feats in sets.items():
            row = dict(dataset=name, features=label, n=len(feats), real=sum(role(c) == "real" for c in feats),
                       injected=sum(role(c) != "real" for c in feats), **evaluate(df, target, feats))
            rows.append(row)
            print(row, flush=True)
            pd.DataFrame(rows).to_csv(RES / "target_models.csv", index=False)


if __name__ == "__main__":
    main()
