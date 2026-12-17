"""
Shared pieces of the resubmission's experiment runners: paths, the models and their measures, the systems' outputs.

Paths (environment variables, with the defaults of the Docker wrappers in run.sh):
  KITANA   the Kitana leave-one-out lake folder (mk_lake/, meta.json, tables/)   /kitana  (host: C:/Projects/DIADA_external/kitana)
  RES      results of the AugBench-style runs (systems' outputs per lake)        <repo>/results/augbench (= /res in Docker)
  AUG      the AugBench data volume (lakes/, q/)                                  /aug
  OUT      where these runners write                                              <repo>/results/resub
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def _path(var: str, docker: str, host: Path) -> Path:
    if os.environ.get(var):
        return Path(os.environ[var])
    return Path(docker) if Path(docker).exists() else host


KITANA = _path("KITANA", "/kitana", Path("C:/Projects/DIADA_external/kitana"))
RES = Path(os.environ.get("RES", REPO / "results" / "augbench"))  # the same folder as /res in the Docker wrappers
AUG = _path("AUG", "/aug", Path("/aug"))
OUT = Path(os.environ.get("OUT", REPO / "results" / "resub"))
SEED, SPLITS = 0, 5


def save_rows(path: Path, new: pd.DataFrame, keys: list) -> None:
    """append new rows, replacing old rows with the same keys; never leaves half a file"""
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and len(new):
        k_new = set(map(tuple, new[keys].astype(str).to_numpy()))
        old = old[[tuple(r) not in k_new for r in old[keys].astype(str).to_numpy()]]
    tmp = path.with_suffix(".tmp")
    pd.concat([old, new], ignore_index=True).to_csv(tmp, index=False)
    os.replace(tmp, path)


def done_keys(path: Path, keys: list) -> set:
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    return set(map(tuple, d[keys].astype(str).to_numpy())) if len(d) else set()


# ------------------------------------------------------------------ benchmark models (DIADA tables, AugBench, real lakes)

LGBM = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=4, verbose=-1, random_state=SEED)
PERM_ROWS, PERM_REPEATS, UNUSED, GROUP_RHO = 5000, 2, 0.001, 0.7


def correlated_groups(X: pd.DataFrame) -> list:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    if X.shape[1] == 1:
        return [list(X.columns)]
    num = pd.DataFrame({c: (X[c].cat.codes.replace(-1, np.nan) if isinstance(X[c].dtype, pd.CategoricalDtype) else X[c])
                        for c in X.columns}).astype(float)
    num = num.fillna(num.median()).fillna(0.0)
    rho = np.nan_to_num(num.corr(method="spearman").values, nan=0.0)
    dist = np.clip(1 - np.abs(rho), 0, None)
    np.fill_diagonal(dist, 0)
    lab = fcluster(linkage(squareform(dist, checks=False), "average"), t=1 - GROUP_RHO, criterion="distance")
    out = {}
    for c, lb in zip(X.columns, lab):
        out.setdefault(lb, []).append(c)
    return list(out.values())


def fit_lgbm(train, test, target, feats, clf, measures=True):
    """LightGBM (300 trees, learning rate 0.05, 31 leaves): (score, seconds, zero-split features, unused, groups,
    irrelevant, redundant). Score: accuracy or R^2. Measures (permutation importance on up to 5,000 test rows, 2
    shuffles): unused = a column whose shuffle costs <= 0.001; columns grouped by |Spearman| >= 0.7 are shuffled together,
    an irrelevant group costs <= 0.001, in a needed group all but one column are redundant"""
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score, r2_score
    if not feats:
        if clf:
            return float((test[target].astype(str) == train[target].astype(str).mode()[0]).mean()), 0.0, 0, 0, 0, 0, 0
        return float(r2_score(test[target].values, np.full(len(test), train[target].mean()))), 0.0, 0, 0, 0, 0, 0
    if clf:
        enc = {v: i for i, v in enumerate(sorted(train[target].astype(str).unique()))}
        ytr = train[target].astype(str).map(enc).values
        yte = test[target].astype(str).map(enc).fillna(-1).values
        t = time.perf_counter()
        model = lgb.LGBMClassifier(**LGBM).fit(train[feats], ytr)
    else:
        yte = test[target].values
        t = time.perf_counter()
        model = lgb.LGBMRegressor(**LGBM).fit(train[feats], train[target].values)
    sec = time.perf_counter() - t
    metric = accuracy_score if clf else r2_score
    score = float(metric(yte, model.predict(test[feats])))
    if not measures:
        return score, sec, np.nan, np.nan, np.nan, np.nan, np.nan
    zero = int((model.booster_.feature_importance("split") == 0).sum())
    rng = np.random.default_rng(SEED)
    rows = rng.choice(len(test), size=min(PERM_ROWS, len(test)), replace=False)
    X = test[feats].iloc[rows].reset_index(drop=True)
    ys = yte[rows]
    base = metric(ys, model.predict(X))
    unused = 0
    for f in feats:
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = X.copy()
            Xp[f] = pd.Series(X[f].iloc[rng.permutation(len(X))].values, index=X.index)
            drops.append(base - metric(ys, model.predict(Xp)))
        unused += np.mean(drops) <= UNUSED
    irrelevant = redundant = 0
    groups = correlated_groups(X)
    for gcols in groups:
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            for f in gcols:
                Xp[f] = pd.Series(X[f].iloc[perm].values, index=X.index)
            drops.append(base - metric(ys, model.predict(Xp)))
        if np.mean(drops) <= UNUSED:
            irrelevant += len(gcols)
        else:
            redundant += len(gcols) - 1
    return score, sec, zero, int(unused), len(groups), irrelevant, redundant


def fit_rf(train, test, target, feats, clf):
    """the Matryoshka paper's random forest (depth and leaf size tuned by a halving search, 3 folds, 100 trees, log2
    features; then 50 trees); categories as codes, missing values as the training median. Same tuple as fit_lgbm,
    measures not taken"""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.metrics import accuracy_score, r2_score
    from sklearn.model_selection import HalvingGridSearchCV, KFold, StratifiedKFold
    nan = float("nan")
    if not feats:
        return fit_lgbm(train, test, target, feats, clf)[:2] + (nan,) * 5

    def X(d):
        return np.column_stack([d[c].cat.codes.replace(-1, np.nan).to_numpy(float) if isinstance(d[c].dtype, pd.CategoricalDtype)
                                else pd.to_numeric(d[c], errors="coerce").to_numpy(float) for c in feats])
    a, b = X(train), X(test)
    med = np.nan_to_num(np.nanmedian(a, 0))
    a, b = np.where(np.isnan(a), med, a), np.where(np.isnan(b), med, b)
    if clf:
        enc = {v: i for i, v in enumerate(sorted(train[target].astype(str).unique()))}
        ya = train[target].astype(str).map(enc).values
        yb = test[target].astype(str).map(enc).fillna(-1).values
        M, cv = RandomForestClassifier, StratifiedKFold(3, shuffle=True, random_state=42)
        if np.bincount(ya).min() < 3:
            cv = KFold(3, shuffle=True, random_state=42)
    else:
        ya, yb = train[target].to_numpy(float), test[target].to_numpy(float)
        M, cv = RandomForestRegressor, KFold(3, shuffle=True, random_state=42)
    t = time.perf_counter()
    g = HalvingGridSearchCV(M(100, random_state=42, n_jobs=1, max_features="log2"), {"max_depth": [5, 10, 20], "min_samples_leaf": [10, 20, 50]},
                            cv=cv, n_jobs=8, factor=3, random_state=42).fit(a, ya).best_params_
    m = M(50, random_state=42, n_jobs=8, max_features="log2", **g).fit(a, ya)
    sec = time.perf_counter() - t
    return float(accuracy_score(yb, m.predict(b)) if clf else r2_score(yb, m.predict(b))), sec, nan, nan, nan, nan, nan


# ------------------------------------------------------------------ the Kitana protocol (regression, 5-fold CV)

def kitana_leaks(X, y):
    """the Matryoshka paper's leakage filter, adapted to many columns: |correlation| > 0.99 with the target; its second
    rule (a linear fit explaining > 99.9%) on the 100 columns most correlated with the target"""
    from matryoshka.evaluation import detect_target_leakage
    z = X - X.mean(0)
    s = np.sqrt((z ** 2).sum(0))
    v = y - y.mean()
    r = np.abs((z * v[:, None]).sum(0) / np.maximum(s * np.sqrt((v ** 2).sum()), 1e-12))
    bad = set(np.flatnonzero(r > 0.99))
    top = [i for i in np.argsort(-r) if i not in bad][:min(100, len(y) // 5)]
    f = pd.DataFrame(X[:, top], columns=[str(i) for i in top])
    f["y"] = y
    return bad | {int(c) for c in detect_target_leakage(f, "y", "regression")}


def kitana_score(X, y, models=("rf", "gbm")):
    """rf: the paper's random forest (tuned depth and leaf, 5-fold CV, 50 trees, log2 features); gbm:
    HistGradientBoostingRegressor defaults, same folds. {model: rmse, r2, model_s}"""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV, KFold
    out = {}
    cv = KFold(5, shuffle=True, random_state=42)
    o = np.random.default_rng(42).permutation(len(y))
    X, y = X[o], y[o]
    t = time.perf_counter()
    g = None
    if "rf" in models:
        g = HalvingGridSearchCV(RandomForestRegressor(100, random_state=42, n_jobs=1, max_features="log2"),
                                {"max_depth": [5, 10, 20], "min_samples_leaf": [10, 20, 50]},
                                cv=KFold(3, shuffle=True, random_state=42), scoring="neg_mean_squared_error", n_jobs=8,
                                factor=3, random_state=42).fit(X, y).best_params_
    makers = {"rf": lambda: RandomForestRegressor(50, random_state=42, n_jobs=8, max_features="log2", **g),
              "gbm": lambda: HistGradientBoostingRegressor(random_state=42)}
    for name in models:
        mse, r2 = [], []
        for a, b in cv.split(X):
            e = y[b] - makers[name]().fit(X[a], y[a]).predict(X[b])
            mse.append((e ** 2).mean())
            r2.append(1 - mse[-1] / y[b].var())
        out[name] = dict(rmse=float(np.sqrt(np.mean(mse))), r2=float(np.mean(r2)), model_s=time.perf_counter() - t)
        t = time.perf_counter()
    return out


# ------------------------------------------------------------------ the augmentation systems' saved outputs

SYS_SKIP = ("DIADA", "G-test", "diag", "_")  # files that are not a system's output
SYS_HELPERS = {"rank_target"}  # COCOA's helper column: the rank of the target (leaks it)


def process_key(k) -> str:
    """Matryoshka's key normalization (matryoshka.utils.common.process_key): the systems' outputs are keyed by it"""
    import unicodedata
    k = str(k).replace(".0", "").lower().replace("\xa0", " ").replace(" ", "")
    k = unicodedata.normalize("NFKD", k).encode("ascii", "ignore").decode("utf-8")
    return "".join(ch for ch in k if ch.isalnum())


def systems(lake: str, keys: pd.Series, key: str, target: str, exclude=()) -> tuple[pd.DataFrame, dict]:
    """each system's added columns (RES/<lake>/<system>.parquet, keyed by the query key), aligned to `keys` (both
    sides matched through process_key), named sys<i>_<column>; {system: [columns]}"""
    cols, feats = {}, {}
    keys = keys.map(process_key)
    for f in sorted((RES / lake).glob("*.parquet")):
        if f.stem.startswith(SYS_SKIP):
            continue
        a = pd.read_parquet(f)
        a[key] = a[key].map(process_key)
        a = a.drop_duplicates(subset=[key]).set_index(key)
        names = []
        for c in a.columns:
            if c in (key, target) or c in exclude or c in SYS_HELPERS:
                continue
            v = a[c].reindex(keys.astype(str).values).reset_index(drop=True)
            if not pd.api.types.is_numeric_dtype(v) or v.dtype == bool:
                v = v.astype("category")
            name = "sys%d_%s" % (len(feats), re.sub(r"[^0-9A-Za-z_]", "_", str(c)))
            cols[name] = v
            names.append(name)
        feats[f.stem] = names
    return pd.DataFrame(cols), feats


def system_records(lake: str) -> pd.DataFrame:
    """each system's run record (RES/<lake>/<system>.json): offline / online seconds, errors"""
    import json
    rows = []
    for f in sorted((RES / lake).glob("*.json")):
        if f.stem.startswith("_"):
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        rows.append({"lake": lake, "system": f.stem, **{k: v for k, v in d.items() if not isinstance(v, (list, dict))}})
    return pd.DataFrame(rows)
