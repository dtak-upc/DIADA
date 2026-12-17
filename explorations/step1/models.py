"""
Models on what each discovery variant serves (run in the augbench image, kitana/run.sh aug; resumes from runs_clean.csv):

    python /diada/explorations/step1/models.py <variant> ...

  query table   the Matryoshka paper's categorical setup (key + the table's categorical features, e2.query_table)
  served        serve_clean/<variant>__<table>.parquet, row-aligned; missing values: the column's median
  leakage       the paper's filter, adapted to many columns: every column with |correlation| > 0.99 with the target is
                dropped; its second rule (a linear fit explaining > 99.9% of the target) is applied to the 100 columns most
                correlated with the target, because with more columns than rows that fit is always perfect
  models        rf   the paper's random forest (tuned depth and leaf size, 5-fold CV, 50 trees, log2 features); the tuning
                     forest also uses log2 features (all features is not feasible with thousands of columns)
                gbm  scikit-learn's HistGradientBoostingRegressor, defaults, same folds
Writes step1/runs_clean.csv: RMSE, R2 and improvement over the query table alone = (base - augmented) / base RMSE.
"""
import os, sys, time, pathlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, "/diada/explorations/kitana"); sys.path.insert(0, str(pathlib.Path(__file__).parent))
from e2 import KEY, ROOT, Lake, query_table
from prepare import read
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV, KFold
from matryoshka.evaluation import detect_target_leakage
D = ROOT / "step1"; SERVE, RUNS = "serve_clean", "runs_clean.csv"  # serve / runs.csv: the first run, before answer-revealing joins were excluded
TOTAL_ROWS = {"CITYWIDE"}  # t105 has a city total row that holds 99.8% of the target's variance


def targets():
    return sorted({p.stem.split("__")[1] for p in (D / SERVE).glob("*__*.parquet")})


def leaks(X, y):
    z = X - X.mean(0); s = np.sqrt((z ** 2).sum(0)); v = y - y.mean(); r = np.abs((z * v[:, None]).sum(0) / np.maximum(s * np.sqrt((v ** 2).sum()), 1e-12))
    bad = set(np.flatnonzero(r > 0.99)); top = [i for i in np.argsort(-r) if i not in bad][:min(100, len(y) // 5)]
    f = pd.DataFrame(X[:, top], columns=[str(i) for i in top]); f["y"] = y
    return bad | {int(c) for c in detect_target_leakage(f, "y", "regression")}


def score(X, y):
    out = {}; cv = KFold(5, shuffle=True, random_state=42); o = np.random.default_rng(42).permutation(len(y)); X, y = X[o], y[o]
    t = time.perf_counter()
    g = HalvingGridSearchCV(RandomForestRegressor(100, random_state=42, n_jobs=1, max_features="log2"), {"max_depth": [5, 10, 20], "min_samples_leaf": [10, 20, 50]},
                            cv=KFold(3, shuffle=True, random_state=42), scoring="neg_mean_squared_error", n_jobs=8, factor=3, random_state=42).fit(X, y).best_params_
    for name, make in (("rf", lambda: RandomForestRegressor(50, random_state=42, n_jobs=8, max_features="log2", **g)), ("gbm", lambda: HistGradientBoostingRegressor(random_state=42))):
        mse, r2 = [], []
        for a, b in cv.split(X):
            e = y[b] - make().fit(X[a], y[a]).predict(X[b]); mse.append((e ** 2).mean()); r2.append(1 - mse[-1] / y[b].var())
        out[name] = dict(rmse=float(np.sqrt(np.mean(mse))), r2=float(np.mean(r2)), model_s=time.perf_counter() - t); t = time.perf_counter()
    return out


def main():
    f = D / RUNS; runs = pd.read_csv(f).to_dict("records") if f.exists() else []; lake = Lake(); done = {(r["variant"], r["table"]) for r in runs}
    for t in targets():
        todo = [v for v in ["none"] + sys.argv[1:] if (v, t) not in done]
        if not todo: continue
        m = lake.meta[t]; q = query_table(lake, t).to_pandas(); raw = read(ROOT / "tables" / m["file"]); y0 = pd.to_numeric(raw[m["target"]], errors="coerce")
        keep = (y0.notna() & raw[KEY].notna()).to_numpy(); y = q[m["target"]].to_numpy(float); assert keep.sum() == len(q) and np.allclose(y0[keep], y), t
        good = ~raw[KEY][keep].astype(str).str.strip().str.upper().isin(TOTAL_ROWS).to_numpy(); y = y[good]
        Q = q.drop(columns=[KEY, m["target"]]).to_numpy(float)[good]
        for v in todo:
            p = D / SERVE / f"{v}__{t}.parquet"
            if v != "none" and not p.exists(): print("not served yet:", v, t, flush=True); continue
            S = pd.read_parquet(p) if v != "none" else None
            S = np.zeros((len(y), 0)) if S is None or S.shape[1] == 0 else S.to_numpy(float)[keep][good]
            if S.shape[1]:
                S = np.where(np.abs(S) > 1e17, np.nan, S); med = np.nan_to_num(np.nanmedian(S, 0)); S = np.where(np.isnan(S), med, S)
            X = np.hstack([Q, S]); bad = leaks(X, y); X = X[:, [i for i in range(X.shape[1]) if i not in bad]]
            for model, r in score(X, y).items():
                b = next((x["rmse"] for x in runs if x["variant"] == "none" and x["table"] == t and x["model"] == model), r["rmse"])
                runs.append(dict(variant=v, table=t, target=m["target"], model=model, rows=len(y), query_columns=Q.shape[1], served=S.shape[1], leaky=len(bad), base_rmse=b, **r,
                                 improvement=(b - r["rmse"]) / b * 100))
                print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in runs[-1].items()}, flush=True)
            tmp = f.with_suffix(".tmp"); pd.DataFrame(runs).to_csv(tmp, index=False); os.replace(tmp, f)  # a crash never leaves half a file


if __name__ == "__main__":
    main()
