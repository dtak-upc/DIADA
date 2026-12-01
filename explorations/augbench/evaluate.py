"""
Downstream utility of every system's augmentation, with the protocol of the Matryoshka paper on the AutoFeat lakes
(settings.json['autofeat']['downstream']: AutoFeat's original ensemble, mean accuracy). Run in the augbench image.

  table      the prepared query table (the base) + the system's added columns, left-joined on the key
  prepare    matryoshka.evaluation.prepare_augmented_table (sentinels masked, iterative imputation, text columns
             encoded with AutoGluon's feature generator), then detect_target_leakage (Pearson > 0.99 or
             R^2 > 0.999 with the target) drops leaking columns
  split      one 80/20 split of the query keys (random_state 10, AutoFeat's run_auto_gluon), the same rows for
             every system
  models     AutoGluon TabularPredictor with AutoFeat's models RF, GBM (LightGBM), XT, XGB, default
             hyper-parameters; each scored on the test rows; the metric is their mean accuracy

Writes /res/scores.csv (one row per lake and system).
Run with:  python evaluate.py [--lakes ...] [--systems ...]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import ORDER, Q, RES, specs  # noqa: E402

MODELS = ["RF", "GBM", "XT", "XGB"]
SPECS = specs()


def split_keys(base: pd.DataFrame, key: str) -> set:
    from sklearn.model_selection import train_test_split
    _, test = train_test_split(base[key].to_numpy(), test_size=0.2, random_state=10)
    return set(test)


def score(X: pd.DataFrame, target: str, test_mask: np.ndarray, tag: str) -> dict:
    from autogluon.tabular import TabularPredictor
    path = Path("/tmp/ag") / tag
    if path.exists():
        shutil.rmtree(path)
    tr, te = X[~test_mask], X[test_mask]
    try:
        pred = TabularPredictor(label=target, problem_type="binary", verbosity=0, path=str(path)).fit(
            train_data=tr, hyperparameters={m: {} for m in MODELS})
    except RuntimeError:  # no usable feature (a query table with its key only): every model predicts the majority
        majority = tr[target].mode().iloc[0]
        acc = float((te[target] == majority).mean())
        shutil.rmtree(path, ignore_errors=True)
        return {m: acc for m in ["ExtraTrees", "LightGBM", "RandomForest", "XGBoost"]}
    out = {}
    for m in sorted(pred.model_names()):
        if "Ensemble" in m:
            continue
        out[m] = float(pred.evaluate(data=te, model=m)["accuracy"])
    shutil.rmtree(path, ignore_errors=True)
    return out


def evaluate(lake: str, systems: list | None) -> list:
    import polars as pl
    from matryoshka.evaluation import detect_target_leakage, prepare_augmented_table
    s = SPECS[lake]
    key, target = s["key"], s["target"]
    base = pd.read_csv(Q / lake / s["query_table"], dtype={key: str})
    test_keys = split_keys(base, key)
    files = {"Base (query table)": None}
    files.update({p.stem: p for p in sorted((RES / lake).glob("*.parquet"))})
    rows = []
    for name, p in files.items():
        if systems and name not in systems and name != "Base (query table)":
            continue
        rec = json.loads((RES / lake / f"{name}.json").read_text()) if p is not None else {}
        table = base.copy()
        n_added = 0
        if p is not None:
            added = pd.read_parquet(p)
            added[key] = added[key].astype(str)
            added = added.drop_duplicates(subset=[key])
            new = [c for c in added.columns if c != key and c not in table.columns]
            added = added[[key] + new]
            added.columns = [key] + [f"aug::{c}" for c in new]
            table = table.merge(added, how="left", on=key)
            n_added = len(new)
        assert len(table) == len(base)
        t = time.perf_counter()
        table["__row__"] = np.arange(len(table))
        X = prepare_augmented_table(pl.from_pandas(table.drop(columns=["__row__"])), key, target)
        rowid = table["__row__"].to_numpy()[X.index.to_numpy()]
        leaky = detect_target_leakage(X, target, "classification")
        X = X.drop(columns=leaky).reset_index(drop=True)
        test_mask = np.isin(base[key].to_numpy()[rowid], list(test_keys))
        accs = score(X, target, test_mask, f"{lake}_{abs(hash(name))}")
        r = dict(lake=lake, system=name, n_added=n_added, n_features=X.shape[1] - 1, leaky=len(leaky),
                 rows=len(X), test_rows=int(test_mask.sum()), mean_accuracy=float(np.mean(list(accs.values()))),
                 **{f"acc_{k}": v for k, v in accs.items()}, eval_s=time.perf_counter() - t,
                 error=rec.get("error", ""))
        rows.append(r)
        print(f"[{lake}] {name:45s} +{n_added:>3} cols ({len(leaky)} leaky)  mean acc {r['mean_accuracy']:.4f}  "
              + " ".join(f"{k} {v:.3f}" for k, v in accs.items()), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", default=ORDER)
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--prefix", nargs="+", help="only the systems whose name starts with one of these (e.g. diag)")
    ap.add_argument("--contains", help="only the systems whose name contains this (e.g. 'cap ')")
    a = ap.parse_args()
    out = RES / "scores.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for lake in a.lakes:
        systems = a.systems
        if a.prefix:
            systems = [p.stem for x in a.prefix for p in sorted((RES / lake).glob(f"{x}*.parquet"))]
        if a.contains:
            systems = [p.stem for p in sorted((RES / lake).glob("*.parquet")) if a.contains in p.stem]
        rows = evaluate(lake, systems)
        if len(old):
            names = {r["system"] for r in rows}
            old = old[~((old.lake == lake) & old.system.isin(names))]
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        old.to_csv(out, index=False)


if __name__ == "__main__":
    main()
