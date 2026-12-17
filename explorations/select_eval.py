"""
Step 3 serving options (explorations/step1/select_features.py) on DIADA's 17 noisy tables and AugBench's true-join lakes,
scored as organize_eval.py scores every system (same wide tables, leakage check, 5 splits, LightGBM and measures).

    python /diada/explorations/select_eval.py diada_students credit_tj ...      (in the augbench image)

  graph     step 2 as on Kitana: the single-row G-test on pairs (diada_st, delta = 0.005 nats, sequential), on all rows
            (the lake is described once, before any target or split, as the systems also chose on all rows)
  options   the target's linked columns, strongest first (MI):
              everything   all of them
              elbow        cut at the elbow of the strengths (step 1's rule)
              top20/top50  the strongest 20 / 50
              unique       values on >= 50% of the rows, then kept only if linked to the target and still linked given
                           each column already kept (conditional G-test, select_features.nonred), then the elbow
            regression: copies of the target (|correlation| > 0.99) are dropped first, as on Kitana
  measured  organize_eval.fit: score (accuracy, or R^2), columns sent, injected noise columns sent (DIADA's tables plant
            shuffled / noise_ columns), columns the model never uses, irrelevant and redundant groups
  --model rf  instead of LightGBM, the random forest of the Kitana runs (step1/models.py, the Matryoshka paper's): depth
            and leaf size tuned (halving search, 3 folds, 100 trees, log2 features), then 50 trees, log2 features;
            categories as codes, missing values as the training median; only the score and the training time are measured
            (writes select_runs_rf.csv)
Resumable: a lake already in select_runs.csv is skipped. Writes /res/organize_eval/select_runs.csv (one row per split and
option) and select_timings.csv (graph and selection seconds).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
for p in (HERE, HERE / "augbench", HERE / "step1"):
    sys.path.insert(0, str(p))
import organize_eval as OE  # noqa: E402

DELTA, OPTIONS = 0.005, ["everything", "elbow", "top20", "top50", "unique"]
VARIANTS = ["unique_noelbow", "unique_noelbow_d001", "unique_noelbow_b20"]  # --variants: these instead (select_runs_variants*.csv)


def save_rows(path: Path, new: pd.DataFrame) -> None:
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old): old = old[~old.lake.isin(set(new.lake))]
    tmp = path.with_suffix(".tmp"); pd.concat([old, new], ignore_index=True).to_csv(tmp, index=False); os.replace(tmp, path)


def target_links(data: pd.DataFrame, target: str, clf: bool):
    """the target's linked columns and their MI, strongest first"""
    import diada_st as S
    from compose_diada import labelled
    codes = dict(labelled(data))
    if clf: codes[target] = pd.factorize(data[target])[0].astype(np.int64)
    cat = {c for c in data.columns if isinstance(data[c].dtype, pd.CategoricalDtype)} | ({target} if clf else set())
    t = time.perf_counter(); r = S.graph(S.prepare(data, cat, codes), "G", DELTA, sequential=True, max_size=2); sec = time.perf_counter() - t
    lk = r.pairs[r.pairs.link & ((r.pairs.a == target) | (r.pairs.b == target))]
    mi = pd.Series(lk.effect.values, index=[b if a == target else a for a, b in zip(lk.a, lk.b)]).sort_values(ascending=False, kind="stable")
    return mi[~mi.index.duplicated()], sec, int(r.pairs.link.sum())


def select(data: pd.DataFrame, target: str, clf: bool, mi: pd.Series) -> tuple[dict, dict]:
    from select_features import codes, elbow, linked, nonred, nonred_lazy
    from information import ALPHA
    cols = list(mi.index)
    M = np.column_stack([data[c].cat.codes.replace(-1, np.nan).to_numpy(float) if isinstance(data[c].dtype, pd.CategoricalDtype)
                         else pd.to_numeric(data[c], errors="coerce").to_numpy(float) for c in cols]) if cols else np.zeros((len(data), 0))
    y = pd.factorize(data[target])[0].astype(float) if clf else data[target].to_numpy(float)
    order = list(range(len(cols)))
    if not clf and cols:  # copies of the target
        cr = pd.DataFrame(M).corrwith(pd.Series(y)).abs().to_numpy(); order = [i for i in order if not cr[i] > 0.99]
    s = mi.to_numpy(); out, sec = {}, {}
    t = time.perf_counter(); out["everything"] = order; sec["everything"] = 0.0
    t = time.perf_counter(); out["elbow"] = order[:elbow(s[order])] if order else []; sec["elbow"] = time.perf_counter() - t
    for k in (20, 50): out[f"top{k}"] = order[:k]; sec[f"top{k}"] = 0.0
    t = time.perf_counter()
    o = [i for i in order if np.isfinite(M[:, i]).mean() >= 0.5]
    if o:
        C = np.zeros((len(cols), len(M)), np.int8); C[o] = codes(M[:, o]); cy = codes(y[:, None])[0]
        o, _ = nonred_lazy(o, C, cy, ALPHA / max(len(cols), 1)); o = o[:elbow(s[o])] if o else o
    out["unique"] = o; sec["unique"] = time.perf_counter() - t
    if "--variants" in sys.argv:
        from select_features import nonred_lazy
        out = {}; sec = {}; base = [i for i in order if np.isfinite(M[:, i]).mean() >= 0.5]
        for v in VARIANTS:
            t = time.perf_counter(); b = 20 if v.endswith("b20") else 10; dl = 0.001 if v.endswith("d001") else DELTA; o = list(base)
            if o:
                C = np.zeros((len(cols), len(M)), np.int8); C[o] = codes(M[:, o], b); cy = codes(y[:, None], b)[0]
                o, _ = nonred_lazy(o, C, cy, ALPHA / max(len(cols), 1), dl)
            out[v] = o; sec[v] = time.perf_counter() - t
    return {k: [cols[i] for i in v] for k, v in out.items()}, sec


def fit_rf(train, test, target, feats, clf):
    """the Kitana runs' random forest; returns organize_eval.fit's tuple with the measures it does not take as NaN"""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV, KFold, StratifiedKFold
    from sklearn.metrics import accuracy_score, r2_score
    nan = float("nan")
    if not feats: return OE.fit(train, test, target, feats, clf)[:2] + (nan,) * 5
    def X(d): return np.column_stack([d[c].cat.codes.replace(-1, np.nan).to_numpy(float) if isinstance(d[c].dtype, pd.CategoricalDtype)
                                       else pd.to_numeric(d[c], errors="coerce").to_numpy(float) for c in feats])
    a, b = X(train), X(test); med = np.nan_to_num(np.nanmedian(a, 0)); a = np.where(np.isnan(a), med, a); b = np.where(np.isnan(b), med, b)
    if clf:
        enc = {v: i for i, v in enumerate(sorted(train[target].astype(str).unique()))}; ya = train[target].astype(str).map(enc).values
        yb = test[target].astype(str).map(enc).fillna(-1).values; M, cv = RandomForestClassifier, StratifiedKFold(3, shuffle=True, random_state=42)
        if np.bincount(ya).min() < 3: cv = KFold(3, shuffle=True, random_state=42)
    else:
        ya, yb = train[target].to_numpy(float), test[target].to_numpy(float); M, cv = RandomForestRegressor, KFold(3, shuffle=True, random_state=42)
    t = time.perf_counter()
    g = HalvingGridSearchCV(M(100, random_state=42, n_jobs=1, max_features="log2"), {"max_depth": [5, 10, 20], "min_samples_leaf": [10, 20, 50]},
                            cv=cv, n_jobs=8, factor=3, random_state=42).fit(a, ya).best_params_
    m = M(50, random_state=42, n_jobs=8, max_features="log2", **g).fit(a, ya); sec = time.perf_counter() - t
    return float(accuracy_score(yb, m.predict(b)) if clf else r2_score(yb, m.predict(b))), sec, nan, nan, nan, nan, nan


MODEL = "rf" if "--model" in sys.argv and sys.argv[sys.argv.index("--model") + 1] == "rf" else "lightgbm"


def run_lake(lake: str):
    from compose_diada import SPECS
    from matryoshka.evaluation import detect_target_leakage
    data, _ = OE.wide(lake); spec = SPECS[lake]; target = spec["target"]; task = spec.get("task", "classification")
    if data.columns.duplicated().any():  # two joined tables with a column of the same name (school): keep both, numbered
        seen = {}; cols = []
        for c in data.columns: seen[c] = seen.get(c, 0) + 1; cols.append(c if seen[c] == 1 else f"{c}.{seen[c]}")
        data.columns = cols
    data = data.drop(columns=detect_target_leakage(data, target, task))
    clf = task == "classification" if task in ("classification", "regression") else OE.classification(data[target])
    mi, gsec, links = target_links(data, target, clf); served, ssec = select(data, target, clf, mi)
    print(f"[{lake}] graph {gsec:.1f} s, {links} links, {len(mi)} linked to the target; " + ", ".join(f"{k} {len(v)}" for k, v in served.items()), flush=True)
    rows = []
    for split in range(OE.SPLITS):
        idx = np.random.default_rng(split).permutation(len(data)); cut = int(0.8 * len(data))
        train, test = data.iloc[idx[:cut]].reset_index(drop=True), data.iloc[idx[cut:]].reset_index(drop=True); done = {}
        for opt in (VARIANTS if "--variants" in sys.argv else OPTIONS):
            key = tuple(served[opt])
            if key not in done: done[key] = (fit_rf if MODEL == "rf" else OE.fit)(train, test, target, list(key), clf)
            score, fsec, zero, unused, ngroups, irrelevant, redundant = done[key]
            rows.append(dict(lake=lake, split=split, target=target, task="classification" if clf else "regression", model=MODEL, option=opt, features=len(key),
                             score=score, fit_s=fsec, zero_split=zero, unused=unused, groups=ngroups, irrelevant=irrelevant, redundant=redundant,
                             injected=sum(("_shuffled_" in f) or ("noise_" in f) for f in key), select_s=ssec[opt]))
    tm = dict(lake=lake, rows=len(data), columns=data.shape[1] - 1, links=links, linked=len(mi), graph_s=gsec, **{f"select_{k}_s": v for k, v in ssec.items()})
    return pd.DataFrame(rows), tm


def main() -> None:
    import diada_st as S
    S.warm_up(); OE.OUT.mkdir(parents=True, exist_ok=True); tag = ("_variants" if "--variants" in sys.argv else "") + ("_rf" if MODEL == "rf" else ""); f = OE.OUT / f"select_runs{tag}.csv"
    done = set(pd.read_csv(f).lake) if f.exists() else set()
    lakes = [a for i, a in enumerate(sys.argv[1:], 1) if a not in ("--model", "--variants") and sys.argv[i - 1] != "--model"]
    for lake in lakes:
        if lake in done: print(f"[{lake}] done, skipped", flush=True); continue
        runs, tm = run_lake(lake)
        save_rows(OE.OUT / f"select_timings{tag}.csv", pd.DataFrame([tm])); save_rows(f, runs)  # the runs last: a lake counts as done only once complete


if __name__ == "__main__":
    main()
