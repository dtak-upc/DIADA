"""
Experiment "real data lakes": NYC Open Data (Matryoshka's snapshot, 1,069 tables) and LakeBench Canada/UK/USA (cuk,
11,801 tables). Steps 1-2 run once per lake; every query is then served from the same graph.

  Part A  the published queries, with the papers' own settings: the Matryoshka paper's in-the-wild queries on these
          lakes (energy, fire, realestate, trees on nyc; jobs, arrest, hospital on cuk; itw_queries.json). Query table
          prepared as the paper (prepare_query_table_paper, categorical setup); scored with its protocol
          (evaluate_paper_protocol: imputation, leakage filter, tuned random forest, 5-fold CV, RMSE / weighted F1) and
          on our 5 shared splits (LightGBM and the random forest, common.py)
  Part B  our own queries, found by a random search (candidates): tables in a random order; a table is kept when it
          has >= 1,000 rows, a join column that >= 3 tables join at containment >= 0.5 (step 1), and a usable target
          among its other columns: numbers with >= 20 values, or 2-20 classes with >= 1% of the rows each; <= 5%
          missing; not a key (< 95% distinct), not a date, not named as an identifier, code, place or time (CODE_NAME);
          one drawn at random among those that pass. The search stops
          at --want queries per lake (10 + 10 = 20). Then DIADA and the systems run on them (eval, layout + run_all.sh);
          check says, per query, whether any method improves on the query alone. If none does, search again with the
          next --round (new tables only)

    python resubmission/real.py build      nyc --lake /data/nyc --queries /data/itw_queries    (steps 1-2, once)
    python resubmission/real.py candidates nyc [--want 10] [--round 1]                        (Part B: the queries)
    python resubmission/real.py check      nyc                                                (Part B: any gain?)
    python resubmission/real.py layout     nyc [--part b]      the systems' lakes (then explorations/augbench/run_all.sh)
    python resubmission/real.py eval       nyc [energy fire ... | --part b] [--protocol paper splits]

  --lake     the lake's folder of tables (.csv / .parquet)
  --queries  the folder of the Part A query tables (<query_table> of itw_queries.json: energy.csv, fire.csv ...)
  lake build the lake's tables, minus every Part A query's exclude_tables (its copy in the lake), plus the Part A query
             tables (named q_<query>); one build serves every query of the lake
  methods    query alone; whole (every column of the query's step 1 wide table); DIADA everything / unique / elbow /
             unique_elbow; system: <name> for every system output found in RES/real_<query>/<system>.parquet (written by
             run_all.sh on the layout lakes; for Part B the query name a:b becomes real_a_b)
Outputs (OUT/real/<lake>/): build/, queries_b.json, tried_b.csv, check_b.csv, serve.csv, runs_paper.csv, runs_splits.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from resub_common import OUT, RES, SPLITS, fit_lgbm, fit_rf, save_rows, systems  # noqa: E402

from diada.lake import Graph, Settings, build, choose  # noqa: E402
from diada.lake.io import read_table, table_paths  # noqa: E402
from diada.lake.select import warm_up  # noqa: E402

ITW = Path(__import__("os").environ.get("ITW_QUERIES", "/mk/benchmarks/paper/itw_queries.json"))
OPTIONS = ["everything", "unique", "elbow", "unique_elbow"]
MIN_ROWS, MIN_VALUES, MAX_CLASSES, MIN_CLASS, MAX_MISSING, MIN_JOINS, MIN_CONTAINMENT = 1000, 20, 20, 0.01, 0.05, 3, 0.5
# names of identifiers, codes, places and times: not targets (an "administrative district" is a number, not a quantity)
CODE_NAME = __import__("re").compile(r"(?i)(\bid\b|_id\b|\bids?$|code|\bkey\b|\bno\.?$|number|\bnum\b|zip|postal|district|"
                                     r"borough|county|bbl|bin\b|block|\blot\b|lat(itude)?\b|lon(gitude)?\b|\bx\b|\by\b|"
                                     r"year|date|time|month|day\b|phone|address|street|name)")


def D(lake):
    return OUT / "real" / lake


def part_a(lake) -> list:
    return [q for q in json.loads(ITW.read_text())["queries"] if q["lake"] == lake]


def cmd_build(lake, lake_dir, query_dir):
    out = D(lake) / "build"
    if (out / "build.json").exists():
        print(f"[{lake}] built already: {out}")
        return
    qs = part_a(lake)
    exclude = {Path(t).stem for q in qs for t in q.get("exclude_tables", [])}
    paths = table_paths(lake_dir, exclude)
    missing = [e for e in exclude if e not in table_paths(lake_dir)]
    if missing:
        print(f"[{lake}] warning: exclude_tables not found in the lake: {missing}")
    for q in qs:
        f = Path(query_dir) / q["query_table"]
        if not f.exists():
            sys.exit(f"{f}: the Part A query table is missing (--queries)")
        paths[f"q_{q['name']}"] = f
    D(lake).mkdir(parents=True, exist_ok=True)
    (D(lake) / "lake.json").write_text(json.dumps({"lake": str(lake_dir), "queries": str(query_dir), "excluded": sorted(exclude)}, indent=1))
    print(f"[{lake}] {len(paths)} tables ({len(exclude)} excluded, {len(qs)} query tables added)")
    build(paths, out, Settings())


# ------------------------------------------------------------------ Part B: candidates and labels

def target_task(s: pd.Series, n: int):
    """'regression' / 'classification' if the column is a usable target, else None (the rules of the docstring)"""
    if s.isna().mean() > MAX_MISSING or s.nunique() >= 0.95 * n or CODE_NAME.search(str(s.name)):
        return None
    num = pd.api.types.is_numeric_dtype(s) and s.dtype != bool
    if not num and pd.to_datetime(s.dropna().astype(str).head(200), errors="coerce", format="mixed").notna().mean() > 0.8:
        return None  # a date
    k = s.nunique()
    if num and k >= MIN_VALUES:
        return "regression"
    if 2 <= k <= MAX_CLASSES and s.value_counts(normalize=True).min() >= MIN_CLASS:
        return "classification"
    return None


def cmd_candidates(lake, want, rnd):
    """Part B search: tables in a random order (seed = round); a table is kept when it has a join column that >= 3
    tables join at containment >= 0.5 and >= 1,000 rows, and one of its other columns passes target_task (one drawn
    at random among those that pass); stop at `want` queries. Tables tried in earlier rounds are not tried again.
    Appends to queries_b.json (with the round) and logs every table tried to tried_b.csv"""
    g = Graph(D(lake) / "build")
    j = g.joins[g.joins.chosen & (g.joins.score >= MIN_CONTAINMENT)]
    joined = j.groupby(["base", "base_column"]).added.nunique()
    qf, tf = D(lake) / "queries_b.json", D(lake) / "tried_b.csv"
    queries = json.loads(qf.read_text()) if qf.exists() else []
    tried = pd.read_csv(tf) if tf.exists() else pd.DataFrame(columns=["round", "table", "result"])
    if rnd in set(tried["round"]):
        sys.exit(f"round {rnd} was run already: use --round {int(tried['round'].max()) + 1}")
    seen = set(tried.table)
    rows_of = g.nodes.groupby("table").rows.first()
    rng = np.random.default_rng(rnd)
    log, found = [], []
    for t in rng.permutation([t for t in g.tab if not t.startswith("q_") and t not in seen]):
        if len(found) >= want:
            break
        why = None
        if rows_of[t] < MIN_ROWS:
            why = "rows"
        else:
            jt = joined[joined.index.get_level_values(0) == t]
            jt = jt[jt >= MIN_JOINS]
            if not len(jt):
                why = "joins"
            else:
                key = jt.idxmax()[1]
                df = read_table(g.paths[t])
                ok = [(c, task) for c in df.columns if c != key for task in [target_task(df[c], len(df))] if task]
                if not ok:
                    why = "no target"
                else:
                    c, task = ok[rng.integers(len(ok))]
                    found.append(dict(name=f"{t}:{c}", lake=lake, table=t, target=c, key=key, task=task, rows=int(len(df)),
                                      joins=int(jt.max()), round=rnd))
                    why = "kept"
        log.append(dict(round=rnd, table=t, result=why))
    queries += found
    qf.write_text(json.dumps(queries, indent=1))
    pd.concat([tried, pd.DataFrame(log)], ignore_index=True).to_csv(tf, index=False)
    print(pd.DataFrame(log).result.value_counts().to_string())
    print(pd.DataFrame(found).to_string(index=False) if found else "no query found")
    if len(found) < want:
        print(f"only {len(found)} of {want}: the lake has no more tables that pass")


def gain_test(gain: np.ndarray) -> bool:
    """an improvement: mean gain over the splits above 2 standard errors"""
    se = gain.std(ddof=1) / np.sqrt(len(gain)) if len(gain) > 1 else 0.0
    return bool(gain.mean() > 0 and gain.mean() > 2 * se)


def cmd_layout(lake, names, part):
    """the systems' layout (as AugBench, explorations/augbench/run_all.sh): /aug/lakes/real_<query>/ = the lake's tables
    (symlinks; without the query's own table and its exclude_tables), /aug/q/real_<query>/<query>.csv and splits.json;
    specs in resubmission/augbench_queries.json"""
    from resub_common import AUG
    meta = json.loads((D(lake) / "lake.json").read_text())
    specs_f = Path(__file__).parent / "augbench_queries.json"
    specs = {q["name"]: q for q in (json.loads(specs_f.read_text())["queries"] if specs_f.exists() else [])}
    qs = part_a(lake) if part == "a" else json.loads((D(lake) / "queries_b.json").read_text())
    for q in [q for q in qs if not names or q["name"] in names]:
        name = "real_" + "".join(ch if ch.isalnum() else "_" for ch in q["name"])
        ld, qd = AUG / "lakes" / name, AUG / "q" / name
        ld.mkdir(parents=True, exist_ok=True)
        qd.mkdir(parents=True, exist_ok=True)
        drop = {Path(t).stem for t in q.get("exclude_tables", [])} | ({q["table"]} if part == "b" else set())
        for t, f in table_paths(meta["lake"]).items():
            if t not in drop and not (ld / Path(f).name).exists():
                (ld / Path(f).name).symlink_to(Path(f).resolve())
        if part == "a":
            src, cat, num = Path(meta["queries"]) / q["query_table"], q["categorical_features"], q["numeric_features"]
            df = read_table(src)
        else:
            df = read_table(table_paths(meta["lake"])[q["table"]])
            feats = [c for c in df.columns if c != q["target"]]
            cat = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c]) or c == q["key"]]
            num = [c for c in feats if c not in cat]
        df.to_csv(qd / f"{name}.csv", index=False)
        task = "regression" if q["task"] == "regression" else "binary" if df[q["target"]].nunique() == 2 else "multiclass"
        (qd / "splits.json").write_text(json.dumps([dict(features=list(dict.fromkeys([q["key"]] + cat)), target=q["target"],
                                                         target_type=task, categorical_features=list(dict.fromkeys([q["key"]] + cat)),
                                                         numeric_features=num, query_col=q["key"])], indent=1))
        specs[name] = dict(name=name, dataset=q["name"], lake=name, task=q["task"], query_table=f"{name}.csv", key=q["key"],
                           target=q["target"], categorical_features=list(dict.fromkeys([q["key"]] + cat)), numeric_features=num)
        print(f"[{name}] {len(list(ld.iterdir()))} lake tables, query {df.shape}", flush=True)
    specs_f.write_text(json.dumps(dict(description="AugBench-layout lakes for the resubmission's systems runs",
                                       queries=list(specs.values())), indent=1))


# ------------------------------------------------------------------ evaluation

def query_frame(spec, g, part):
    """(table of the query's rows: key, target, own features; the rows of the served frame they come from)"""
    if part == "a":
        import polars as pl
        from matryoshka.evaluation import prepare_query_table_paper
        f = g.paths[f"q_{spec['name']}"]
        raw = read_table(f)
        q = prepare_query_table_paper(pl.read_csv(f, ignore_errors=True), spec["key"], spec["target"],
                                      categorical_features=spec["categorical_features"],
                                      numeric_features=spec["numeric_features"], task=spec["task"], setup="categorical").to_pandas()
        keep = (raw[spec["key"]].notna() & raw[spec["target"]].notna()).to_numpy()
        if keep.sum() != len(q):
            raise RuntimeError(f"{spec['name']}: the prepared query has {len(q)} rows, the raw one {keep.sum()} usable: "
                               "rows cannot be matched")
        return q.reset_index(drop=True), np.flatnonzero(keep)
    raw = read_table(g.paths[spec["table"]])
    keep = (raw[spec["key"]].notna() & raw[spec["target"]].notna()).to_numpy()
    q = raw[keep].reset_index(drop=True)
    for c in q.columns:
        if c != spec["target"] and (not pd.api.types.is_numeric_dtype(q[c]) or q[c].dtype == bool):
            q[c] = q[c].astype("category")
    return q, np.flatnonzero(keep)


def coded(frame):
    return pd.DataFrame({c: (frame[c].cat.codes.replace(-1, np.nan).astype(float) if isinstance(frame[c].dtype, pd.CategoricalDtype)
                             else frame[c].astype(float)) for c in frame.columns}, index=frame.index)


def cmd_eval(lake, names, part, protocols):
    warm_up()
    g = Graph(D(lake) / "build")
    specs = part_a(lake) if part == "a" else json.loads((D(lake) / "queries_b.json").read_text())
    specs = [s for s in specs if not names or s["name"] in names]
    for s in specs:
        name, key, target, clf = s["name"], s["key"], s["target"], s["task"] == "classification"
        table = f"q_{name}" if part == "a" else s["table"]
        q, rows = query_frame(s, g, part)
        own = [c for c in q.columns if c not in (key, target)]
        t0 = time.perf_counter()
        frame, mi, info = g.serve(table, target)
        y = q[target]
        chosen, sec, _ = choose(frame.iloc[rows].reset_index(drop=True), mi, y, OPTIONS, classification=clf)
        serve_s = time.perf_counter() - t0
        whole, whole_s = g.whole(table)
        served = frame.iloc[rows].reset_index(drop=True)
        whole = whole.iloc[rows].reset_index(drop=True).add_prefix("w:")
        extra, sysf = systems("real_" + "".join(ch if ch.isalnum() else "_" for ch in name), q[key].astype(str), key, target)
        full = pd.concat([q, served, whole, extra], axis=1)
        full = full.loc[:, ~full.columns.duplicated()]
        sets = {"query alone": own, "whole": own + list(whole.columns),
                **{f"DIADA {o}": own + v for o, v in chosen.items()}, **{f"system: {k}": own + v for k, v in sysf.items()}}
        save_rows(D(lake) / "serve.csv", pd.DataFrame([{**info, "query": name, "part": part, "serve_select_s": serve_s,
                                                        "whole_columns": whole.shape[1], "whole_s": whole_s,
                                                        **{f"sent_{o}": len(v) for o, v in chosen.items()}}]), ["query"])
        print(f"[{name}] {info['served']} served of {info['linked']} linked, {serve_s:.2f} s; " +
              ", ".join(f"{m} {len(c) - len(own)}" for m, c in sets.items()), flush=True)
        if "paper" in protocols and part == "a":
            from matryoshka.evaluation import evaluate_paper_protocol
            out, base = [], None
            for m, feats in sets.items():
                t = time.perf_counter()
                X = pd.concat([q[[key, target] + own], coded(full[[f for f in feats if f not in own]])], axis=1)
                r = evaluate_paper_protocol(X, key, target, s["task"])
                score = r["rmse"] if not clf else r.get("f1_weighted", r.get("f1"))
                base = score if m == "query alone" else base
                imp = (base - score) / base * 100 if not clf else (score - base) / abs(base) * 100
                out.append(dict(lake=lake, query=name, method=m, added=len(feats) - len(own), score=score,
                                improvement=imp, leaky=len(r["leaky_columns"]), seconds=time.perf_counter() - t))
                print(f"[{name} paper] {m}: {score:.4f} ({imp:+.1f}%)", flush=True)
            save_rows(D(lake) / "runs_paper.csv", pd.DataFrame(out), ["query", "method"])
        if "splits" in protocols:
            out = []
            for split in range(SPLITS):
                idx = np.random.default_rng(split).permutation(len(full))
                cut = int(0.8 * len(full))
                tr, te = full.iloc[idx[:cut]].reset_index(drop=True), full.iloc[idx[cut:]].reset_index(drop=True)
                for model, fit in (("lgbm", fit_lgbm), ("rf", fit_rf)):
                    done = {}
                    for m, feats in sets.items():
                        k = tuple(feats)
                        if k not in done:
                            done[k] = fit(tr, te, target, list(k), clf) if model == "rf" else fit(tr, te, target, list(k), clf, measures=False)
                        out.append(dict(lake=lake, query=name, part=part, split=split, model=model, method=m,
                                        added=len(feats) - len(own), score=done[k][0], fit_s=done[k][1]))
            r = pd.DataFrame(out)
            save_rows(D(lake) / "runs_splits.csv", r, ["query", "split", "model", "method"])
            print(r.groupby(["model", "method"]).score.mean().unstack(0).round(4).to_string(), flush=True)


def cmd_check(lake):
    """Part B, after eval and the systems: per query and method, the mean gain over the query alone (LightGBM, 5
    splits) and whether it is an improvement (gain_test). If no method improves any query, search again (--round)"""
    r = pd.read_csv(D(lake) / "runs_splits.csv")
    r = r[(r.part == "b") & (r.model == "lgbm")]
    p = r.pivot_table(index=["query", "split"], columns="method", values="score")
    out = []
    for qn, d in p.groupby(level=0):
        for m in [m for m in d.columns if m != "query alone"]:
            gain = (d[m] - d["query alone"]).dropna().to_numpy()
            if len(gain):
                out.append(dict(query=qn, method=m, gain=gain.mean(), improves=gain_test(gain)))
    t = pd.DataFrame(out)
    t.to_csv(D(lake) / "check_b.csv", index=False)
    w = t.pivot_table(index="query", columns="method", values="gain").round(4)
    w["any improves"] = t.groupby("query").improves.any()
    print(w.to_string())
    n = int(w["any improves"].sum())
    print(f"{n} of {len(w)} queries improved by at least one method" +
          ("" if n else ": none, so search again: real.py candidates " + lake + " --round <next>"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "candidates", "check", "layout", "eval"])
    ap.add_argument("lake")
    ap.add_argument("queries_", nargs="*")
    ap.add_argument("--lake", dest="lake_dir")
    ap.add_argument("--queries", dest="query_dir")
    ap.add_argument("--part", default="a", choices=["a", "b"])
    ap.add_argument("--protocol", nargs="*", default=["paper", "splits"])
    ap.add_argument("--want", type=int, default=10, help="candidates: queries to find in this lake (10 + 10 = 20)")
    ap.add_argument("--round", type=int, default=1, help="candidates: the search round (its seed)")
    a = ap.parse_args()
    if a.cmd == "build":
        cmd_build(a.lake, a.lake_dir, a.query_dir)
    elif a.cmd == "candidates":
        cmd_candidates(a.lake, a.want, a.round)
    elif a.cmd == "check":
        cmd_check(a.lake)
    elif a.cmd == "layout":
        cmd_layout(a.lake, a.queries_, a.part)
    else:
        cmd_eval(a.lake, a.queries_, a.part, a.protocol)


if __name__ == "__main__":
    main()
