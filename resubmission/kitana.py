"""
Experiment "one lake, many targets" (Kitana leave-one-out lake: 309 NYC school tables, joins on DBN) and the
ablations run on it (step 1 discovery variants, step 2 pairs and sampling, step 3 options).

    python resubmission/kitana.py build  <config> ...            steps 1-2 on the whole lake, once per config
    python resubmission/kitana.py serve  <config> ... [--targets N] [--options everything elbow ...]
    python resubmission/kitana.py models <config> ... [--options ...] [--systems] [--models rf gbm]   (augbench image)
    python resubmission/kitana.py list                            the configs

  configs     a name -> diada.lake.Settings (CONFIGS below). "main" is the paper's setting: containment, key columns,
              base-table pairs, delta 0.005, sequential test. FREYJA / WarpGate configs need their profiles /
              embeddings (KITANA/step1/profiles, KITANA/step1/warpgate; see RUN_EXPERIMENTS.md)
  targets     the usable queries of the benchmark (tables of at most 20,000 rows, at least 300 rows, a target not
              repeated from a copy of the same table), in the seeded order of the earlier runs; all 137 by default
  serving     the target table's own columns are not served (its query keeps only the key and its categorical
              features, the paper's categorical setup), and no join may use a column the query does not have
  models      the Matryoshka paper's protocol: query table prepared by prepare_query_table_paper (categorical setup),
              5-fold CV, leakage filter, random forest (tuned) and gradient boosting; improvement over the query
              alone = (base RMSE - RMSE) / base RMSE x 100. --systems adds every augmentation system's output found in
              RES/kitana_<table>/ (kitana_systems.py)
Outputs (OUT/kitana/): <config>/ (the build), served/<config>/<table>.parquet + .json, served_<config>.csv (per target:
links, served, seconds, columns per option, selection seconds), runs.csv (per config, option, target, model).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from resub_common import KITANA, OUT, RES, done_keys, kitana_leaks, kitana_score, save_rows  # noqa: E402

from diada.lake import Graph, Settings, build, choose  # noqa: E402
from diada.lake.select import warm_up  # noqa: E402

KEY = "DBN"
TOTAL_ROWS = {"CITYWIDE"}  # t105 has a city total row that holds 99.8% of its target's variance
D = OUT / "kitana"
FREYJA_DIR, WARPGATE_DIR = KITANA / "step1" / "profiles", KITANA / "step1" / "warpgate"
OPTIONS = ["everything", "elbow", "top20", "top50", "unique", "unique_elbow", "unique_d001", "unique_b20"]

CONFIGS = {
    # the paper's setting
    "main": Settings(),
    # step 1: discovery variants (scorer x traversal), step 2 on every pair (as first run) or base pairs
    "containment_key_all": Settings(pairs="all"),
    "containment_all_all": Settings(traversal="all", pairs="all"),
    "containment_all_base": Settings(traversal="all"),
    "freyja_key_base": Settings(scorer="freyja", scorer_data=str(FREYJA_DIR)),
    "freyja_key_all": Settings(scorer="freyja", scorer_data=str(FREYJA_DIR), pairs="all"),
    "freyja_all_all": Settings(scorer="freyja", scorer_data=str(FREYJA_DIR), traversal="all", pairs="all"),
    "freyja_all_base": Settings(scorer="freyja", scorer_data=str(FREYJA_DIR), traversal="all"),
    "warpgate_key_base": Settings(scorer="warpgate", scorer_data=str(WARPGATE_DIR)),
    "warpgate_key_all": Settings(scorer="warpgate", scorer_data=str(WARPGATE_DIR), pairs="all"),
    # step 2: sampling (on main's joins and pairs). Reference: every row, one look
    "rows_all": Settings(max_rows=None, sequential=False),
    "rows_all_g0": Settings(max_rows=None, sequential=False, delta=0.0),  # the plain G-test (any dependence)
    "rows_1000": Settings(max_rows=None, sample=1000, sequential=False),
    "rows_5000": Settings(max_rows=None, sample=5000, sequential=False),
    "rows_20000": Settings(max_rows=None, sample=20000, sequential=False),
    "share_0.01": Settings(max_rows=None, sample=0.01, sequential=False),
    "share_0.05": Settings(max_rows=None, sample=0.05, sequential=False),
    "share_0.1": Settings(max_rows=None, sample=0.1, sequential=False),
    "share_0.2": Settings(max_rows=None, sample=0.2, sequential=False),
    "threshold_all": Settings(max_rows=None, decision="threshold"),  # estimated MI >= delta on every row, no test
    "sequential_all": Settings(max_rows=None),  # the sequential test with no row cap
    # step 2: delta
    "delta_0.002": Settings(delta=0.002),
    "delta_0.01": Settings(delta=0.01),
}


def targets(n: int | None = None) -> tuple[list, dict]:
    meta = {m["id"]: m for m in json.loads((KITANA / "meta.json").read_text())}
    pool = [i for i in sorted(meta) if meta[i]["query"] and meta[i]["rows"] <= 20_000]
    out, seen = [], set()
    for t in random.Random(0).sample(pool, len(pool)):
        k = (meta[t]["target"], meta[t]["rows"], meta[t]["keys"])
        if meta[t]["rows"] >= 300 and k not in seen:
            out.append(t)
            seen.add(k)
        if n and len(out) == n:
            break
    return out, meta


def query_join_columns(meta: dict, raw: pd.DataFrame) -> set:
    """the columns the query keeps (key + categorical features): the only ones a join may use on its side"""
    return {c for c in raw.columns if c == KEY or (c in meta["features"] and not pd.api.types.is_numeric_dtype(raw[c]))}


def cmd_build(configs):
    for c in configs:
        out = D / c
        if (out / "build.json").exists():
            print(f"[{c}] built already: {out}")
            continue
        print(f"[{c}] building {out}", flush=True)
        build(KITANA / "mk_lake", out, CONFIGS[c])


def cmd_serve(configs, n, options, preload=True):
    from diada.lake.io import read_table
    warm_up()
    ts, meta = targets(n)
    for c in configs:
        src = c
        g = Graph(D / src, lake=KITANA / "mk_lake")
        if preload:  # a warm service: the lake's tables in memory before the first target (read_s is then ~0)
            print(f"[{c}] tables read in {g.preload():.1f} s", flush=True)
        sdir = D / "served" / c
        sdir.mkdir(parents=True, exist_ok=True)
        summary = D / f"served_{c}.csv"
        done = {k[0] for k in done_keys(summary, ["table"])}
        for t in ts:
            if t in done:
                continue
            m = meta[t]
            raw = read_table(KITANA / "mk_lake" / f"{t}.csv")
            frame, mi, info = g.serve(t, m["target"], join_columns=query_join_columns(m, raw))
            y = pd.to_numeric(raw[m["target"]], errors="coerce")
            rows = (y.notna() & raw[KEY].notna() & ~raw[KEY].astype(str).str.strip().str.upper().isin(TOTAL_ROWS)).to_numpy()
            chosen, sec, tests = choose(frame, mi, y, options, rows=rows)
            frame.to_parquet(sdir / f"{t}.parquet", index=False)
            (sdir / f"{t}.json").write_text(json.dumps({"mi": mi.to_dict(), "options": chosen, "info": info}, default=float))
            rec = {**info, **{f"sent_{o}": len(v) for o, v in chosen.items()}, **{f"select_{o}_s": s for o, s in sec.items()},
                   **{f"tests_{o}": x for o, x in tests.items()}, "config": c}
            save_rows(summary, pd.DataFrame([rec]), ["table"])
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if not k.startswith(("select_", "tests_"))}, flush=True)


def query_table(t: str, m: dict):
    """the Matryoshka paper's categorical setup: key + the query's categorical features, target numeric"""
    import polars as pl
    from matryoshka.evaluation import prepare_query_table_paper
    from diada.lake.io import read_table
    raw = read_table(KITANA / "mk_lake" / f"{t}.csv")
    raw[m["target"]] = pd.to_numeric(raw[m["target"]], errors="coerce")
    feats = [c for c in m["features"] if c in raw.columns and c != m["target"]]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(raw[c]) or c == KEY]
    num = [c for c in feats if c not in cat]
    raw = raw[list(dict.fromkeys([KEY] + feats + [m["target"]]))]
    for c in cat:
        raw[c] = raw[c].astype(str).where(raw[c].notna(), None)
    return prepare_query_table_paper(pl.from_pandas(raw), KEY, m["target"], categorical_features=cat, numeric_features=num,
                                     task="regression", setup="categorical").to_pandas(), raw


def served_matrix(frame: pd.DataFrame, cols: list) -> np.ndarray:
    if not cols:
        return np.zeros((len(frame), 0))
    S = np.column_stack([frame[c].cat.codes.replace(-1, np.nan).to_numpy(float) if isinstance(frame[c].dtype, pd.CategoricalDtype)
                         else frame[c].to_numpy(float) for c in cols])
    S = np.where(np.abs(S) > 1e17, np.nan, S)
    med = np.nan_to_num(np.nanmedian(S, 0))
    return np.where(np.isnan(S), med, S)


def system_matrix(t: str, keys: pd.Series) -> dict:
    """each system's added columns for target t (RES/kitana_<t>/<system>.parquet), on the query's rows"""
    from resub_common import systems
    extra, feats = systems(f"kitana_{t}", keys, KEY, "__none__")
    out = {}
    for name, cols in feats.items():
        out[f"system:{name}"] = served_matrix(extra, cols) if cols else np.zeros((len(keys), 0))
    return out


def cmd_models(configs, options, with_systems, models):
    from diada.lake.io import read_table
    runs = D / "runs.csv"
    ts, meta = targets()
    have = done_keys(runs, ["config", "option", "table", "model"])
    for t in ts:
        m = meta[t]
        todo = [(c, o) for c in configs for o in options if (D / "served" / c / f"{t}.json").exists()]
        todo = [("none", "none")] + todo
        if with_systems:
            todo += [("systems", s.stem) for s in sorted((RES / f"kitana_{t}").glob("*.parquet")) if not s.stem.startswith("_")]
        todo = [x for x in todo if any((x[0], x[1], t, md) not in have for md in models)]
        if not todo:
            continue
        q, raw = query_table(t, m)
        y0 = pd.to_numeric(raw[m["target"]], errors="coerce")
        keep = (y0.notna() & raw[KEY].notna()).to_numpy()
        y = q[m["target"]].to_numpy(float)
        assert keep.sum() == len(q) and np.allclose(y0[keep], y), t
        good = ~raw[KEY][keep].astype(str).str.strip().str.upper().isin(TOTAL_ROWS).to_numpy()
        y = y[good]
        Q = q.drop(columns=[KEY, m["target"]]).to_numpy(float)[good]
        sysm = system_matrix(t, q[KEY].astype(str).reset_index(drop=True)) if with_systems else {}
        base = {}
        rows = []
        for c, o in todo:
            if c == "none":
                S = np.zeros((len(y), 0))
                sent = 0
            elif c == "systems":
                S = sysm.get(f"system:{o}", np.zeros((int(keep.sum()), 0)))[good]
                sent = S.shape[1]
            else:
                info = json.loads((D / "served" / c / f"{t}.json").read_text())
                cols = info["options"].get(o)
                if cols is None:
                    continue
                frame = pd.read_parquet(D / "served" / c / f"{t}.parquet", columns=cols) if cols else pd.DataFrame(index=range(len(raw)))
                S = served_matrix(frame, cols)[keep][good] if cols else np.zeros((len(y), 0))
                sent = len(cols)
            X = np.hstack([Q, S])
            bad = kitana_leaks(X, y)
            X = X[:, [i for i in range(X.shape[1]) if i not in bad]]
            for md, r in kitana_score(X, y, models).items():
                if c == "none":
                    base[md] = r["rmse"]
                b = base.get(md) or _base(runs, t, md) or r["rmse"]
                rows.append(dict(config=c, option=o, table=t, target=m["target"], model=md, rows=len(y), query_columns=Q.shape[1],
                                 sent=sent, leaky=len(bad), base_rmse=b, **r, improvement=(b - r["rmse"]) / b * 100))
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        save_rows(runs, pd.DataFrame(rows), ["config", "option", "table", "model"])


def _base(runs: Path, t: str, model: str):
    if not runs.exists():
        return None
    d = pd.read_csv(runs)
    d = d[(d.config == "none") & (d.table == t) & (d.model == model)]
    return float(d.rmse.iloc[0]) if len(d) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "serve", "models", "list"])
    ap.add_argument("configs", nargs="*", default=["main"])
    ap.add_argument("--targets", type=int, default=None, help="the first N targets only (default: all 137)")
    ap.add_argument("--options", nargs="*", default=OPTIONS)
    ap.add_argument("--systems", action="store_true")
    ap.add_argument("--cold", action="store_true", help="serve: do not read the lake's tables before the first target")
    ap.add_argument("--models", nargs="*", default=["rf", "gbm"])
    a = ap.parse_args()
    if a.cmd == "list":
        for k, v in CONFIGS.items():
            print(f"{k:22s} {v}")
        return
    bad = [c for c in a.configs if c not in CONFIGS]
    if bad:
        sys.exit(f"unknown configs {bad}; see: python resubmission/kitana.py list")
    t0 = time.perf_counter()
    {"build": lambda: cmd_build(a.configs), "serve": lambda: cmd_serve(a.configs, a.targets, a.options, not a.cold),
     "models": lambda: cmd_models(a.configs, a.options, a.systems, a.models)}[a.cmd]()
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
