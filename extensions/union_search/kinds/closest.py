"""
The systems closest to ours, in this environment, on the same candidates.

  cdm         conditional drift magnitude (Webb et al.): total variation of a column, alone and given another column, between Q and
              T, on shared buckets, with a shuffle floor. The numbers are for a person to read; the reading here is ours:
              a pair over its floor in both directions: relation; a column alone over its floor: values; else same.
  salesforce  causalai TabularDistributionShiftDetector, the authors' code: domain index plus discrete PC. No root: same. A root with
              a parent of its own: relation. Otherwise: values.
  stablerca   written from the paper, because the published link has expired: KS/chi2 screening, a boundary of up to 5 columns
              chosen on Q (the paper's stable learning is replaced by a gradient boosting's importance), risk of predicting the column from
              its boundary on Q versus T, with importance weighting. A candidate column whose risk grows by more than a factor 1.5 is a
              root cause. The paper ranks; the cut is ours. Reading: same / differs, naming columns.

Run with:  python extensions/union_search/kinds/closest.py export <data_dir> [seeds]   exports candidates for ext_env.py
           python extensions/union_search/kinds/closest.py run <data_dir> <out_csv> [tables]    tables: comma separated, default all
           python extensions/union_search/kinds/closest.py all <data_dir> <out_csv> [methods]     all the methods of others.py on CaDrift streams
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import types
import warnings
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
EXT = HERE.parent / "external"
sys.path.insert(0, str(HERE))


def buckets(u):
    return {c: (pd.qcut(u[c], 10, labels=False, duplicates="drop") if pd.api.types.is_numeric_dtype(u[c]) and u[c].nunique() > 10 else pd.factorize(u[c])[0]) for c in u.columns}


def tv(s, x):
    a, b = np.bincount(x[s == 0], minlength=x.max() + 1) / max((s == 0).sum(), 1), np.bincount(x[s == 1], minlength=x.max() + 1) / max((s == 1).sum(), 1)
    return 0.5 * np.abs(a - b).sum()


def cond_tv(s, x, z):
    total, n = 0.0, len(s)
    for v in np.unique(z):
        m = z == v
        if (s[m] == 0).sum() and (s[m] == 1).sum():
            total += tv(s[m], x[m]) * m.sum() / n
    return total


def m_cdm(q, t, ctx):
    rng = ctx["rng"]
    u = pd.concat([q, t], ignore_index=True)
    b = {c: np.nan_to_num(np.asarray(v, dtype=float)).astype(int) for c, v in buckets(u).items()}
    s = np.r_[np.zeros(len(q), dtype=int), np.ones(len(t), dtype=int)]
    cols = list(q.columns)
    def over(stat):
        return stat(s) > (lambda n: np.mean(n) + 3 * np.std(n))([stat(rng.permutation(s)) for _ in range(20)])
    alone = [c for c in cols if over(lambda v, c=c: tv(v, b[c]))]
    pairs = []
    for i, x in enumerate(cols):
        for y in cols[i + 1:]:
            if over(lambda v: cond_tv(v, b[x], b[y])) and over(lambda v: cond_tv(v, b[y], b[x])):
                pairs.append(f"{x}|{y}")
    answer = "relation" if pairs else "values" if alone else "same"
    return dict(answer=answer, columns="+".join(sorted({c for p in pairs for c in p.split("|")} | set(alone))), detail=f"{len(alone)} columns, {len(pairs)} pairs")


def load_salesforce():
    for name in ("ray", "ges", "lingam", "ccit", "flask", "flask_cors"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                sys.modules[name] = types.ModuleType(name)
    sys.modules["ray"].remote = getattr(sys.modules["ray"], "remote", lambda f: f)
    sys.path.insert(0, str(EXT / "causalai"))
    from causalai.application.distribution_shift_detection import TabularDistributionShiftDetector as D
    from causalai.data.tabular import TabularData
    return D, TabularData


def m_salesforce(q, t, ctx):
    D, TabularData = load_salesforce()
    u = pd.concat([q, t], ignore_index=True)
    cols = [c for c in u.columns if u[c].nunique() > 1]
    data = np.column_stack([np.nan_to_num(np.asarray(pd.qcut(u[c], 5, labels=False, duplicates="drop") if pd.api.types.is_numeric_dtype(u[c]) and u[c].nunique() > 5 else pd.factorize(u[c])[0], dtype=float)).astype(int) for c in cols])
    s = np.r_[np.zeros(len(q), dtype=int), np.ones(len(t), dtype=int)].reshape(-1, 1)
    names = cols + ["domain_index"]
    obj = TabularData(np.hstack([data, s]).astype(float), var_names=names)
    stdout, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        roots, graph = D(obj, names, "domain_index").run(pvalue_thres=0.01, max_condition_set_size=3, return_graph=True)
    finally:
        sys.stdout = stdout
    parents = {n: [p for p, ch in graph.items() if n in ch and p != "domain_index"] for n in roots}
    answer = "same" if not roots else "relation" if any(parents[r] for r in roots) else "values"
    return dict(answer=answer, columns="+".join(roots), detail=str(parents)[:150])


def m_stablerca(q, t, ctx):
    from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
    from sklearn.inspection import permutation_importance
    cols = list(q.columns)
    u = pd.concat([q, t], ignore_index=True)
    code = pd.DataFrame({c: (u[c] if pd.api.types.is_numeric_dtype(u[c]) else pd.factorize(u[c])[0]) for c in cols}).astype(float)
    a, b = code.iloc[: len(q)].reset_index(drop=True), code.iloc[len(q):].reset_index(drop=True)
    candidates = [c for c in cols if stats.ks_2samp(a[c], b[c]).pvalue < 0.05 / len(cols)]
    scores = {}
    for c in candidates:
        others = [o for o in cols if o != c]
        tr = ctx["rng"].random(len(a)) < 0.7
        full = R(max_iter=60, random_state=0).fit(a.loc[tr, others], a.loc[tr, c])
        imp = permutation_importance(full, a.loc[~tr, others], a.loc[~tr, c], n_repeats=2, random_state=0).importances_mean
        boundary = [others[i] for i in np.argsort(imp)[::-1][:5] if imp[i] > 0.001] or others[:1]
        m = R(max_iter=60, random_state=0).fit(a.loc[tr, boundary], a.loc[tr, c])
        lq, lt = (m.predict(a.loc[~tr, boundary]) - a.loc[~tr, c]) ** 2, (m.predict(b[boundary]) - b[c]) ** 2
        x = pd.concat([a.loc[~tr, boundary], b[boundary]])
        p = C(max_iter=50, random_state=0).fit(x, np.r_[np.ones(len(lq)), np.zeros(len(lt))]).predict_proba(b[boundary])[:, 1]
        w = np.clip(p / np.clip(1 - p, 1e-3, None), 0, 20)
        scores[c] = float(np.average(lt, weights=w + 1e-9) / max(lq.mean(), 1e-12))
    named = [c for c, v in sorted(scores.items(), key=lambda kv: -kv[1]) if v > 1.5]
    return dict(answer="differs" if candidates else "same", columns="+".join(named or candidates[:1]), detail=str({k: round(v, 2) for k, v in scores.items()})[:150])


METHODS = dict(cdm=m_cdm, salesforce=m_salesforce, stablerca=m_stablerca)
LIMIT = dict(salesforce=180)  # seconds per candidate: its PC ran for over 50 minutes without finishing on miniboone


def _call(conn, f, q, t, ctx):
    conn.send(f(q, t, ctx))


def limited(m, f, q, t, ctx):
    """Run f in its own process, so a method that runs too long can be stopped. Other methods run directly."""
    if m not in LIMIT:
        return f(q, t, ctx)
    a, b = mp.Pipe(False)
    ctx = {k: v for k, v in ctx.items() if k != "q_edges"}  # a lambda cannot cross to another process
    p = mp.Process(target=_call, args=(b, f, q, t, ctx))
    p.start()
    b.close()
    try:
        if a.poll(LIMIT[m]):
            return a.recv()
        return dict(answer="timeout", columns="", detail=f"no answer in {LIMIT[m]} s")
    finally:
        p.terminate()
        p.join()
BASES = ["flats", "drive_diagnosis", "jannis", "mice_protein", "miniboone", "students"]


def export(out, seeds):
    from generate import EXTRA, KINDS, build, edges
    out = Path(out)
    for base in BASES:
        for seed in range(seeds):
            r = build(base, seed, hard=False, strict=True, extras=True)
            if r is None:
                continue
            d = out / f"{base}_{seed}"
            d.mkdir(parents=True, exist_ok=True)
            r["q"].to_csv(d / "q.csv", index=False)
            for c, t in r["cands"].items():
                t.to_csv(d / f"{c}.csv", index=False)
                if c in r["own_q"]:
                    r["own_q"][c].to_csv(d / f"q_{c}.csv", index=False)
            e = sorted(edges(r["q"]) | {tuple(sorted((r["x"], r["y"]))), tuple(sorted((r["w"], r["y"])))})
            json.dump(dict(base=base, seed=seed, x=r["x"], y=r["y"], w=r["w"], edges=e, candidates={c: {**KINDS, **EXTRA}[c] for c in r["cands"]}), open(d / "meta.json", "w"))
            print(d.name, flush=True)


def run(data, out_csv, tables=None):
    data, rows = Path(data), []
    for d in sorted(p for p in data.iterdir() if p.is_dir() and (p / "meta.json").exists() and not p.name.startswith("cadrift")):
        meta = json.load(open(d / "meta.json"))
        if tables and meta["base"] not in tables:
            continue
        late = 0
        ctx = dict(rng=np.random.default_rng(meta["seed"]), y=meta["y"], x=meta["x"], w=meta["w"])
        for name in meta["candidates"]:
            q = pd.read_csv(d / f"q_{name}.csv" if (d / f"q_{name}.csv").exists() else d / "q.csv")
            t = pd.read_csv(d / f"{name}.csv")
            for m, f in METHODS.items():
                t0 = time.time()
                if m in LIMIT and late >= 3:  # three in a row over the limit: the rest of this table would be too
                    res = dict(answer="timeout", columns="", detail="skipped after 3 timeouts")
                else:
                    try:
                        res = limited(m, f, q, t, ctx)
                    except Exception as e:
                        res = dict(answer="error", columns="", detail=repr(e)[:200])
                    if m in LIMIT:
                        late = late + 1 if res["answer"] == "timeout" else 0
                rows.append(dict(method=m, base=meta["base"], seed=meta["seed"], candidate=name, truth=meta["candidates"][name], y=meta["y"], x=meta["x"], w=meta["w"], seconds=round(time.time() - t0, 2), **res))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(d.name, pd.DataFrame(rows).groupby("method").seconds.median().round(2).to_dict(), flush=True)


def cadrift(data, out_csv, only=None):
    """Every method on the streams of the independent generator."""
    from others import METHODS as OTHERS
    from generate import edges
    data, rows = Path(data), []
    all_methods = {k: v for k, v in OTHERS.items() if k not in ("nts", "icp", "disde", "proxy", "fsd", "mmd")}  # the slow detectors add nothing here
    all_methods.update(METHODS)
    all_methods = {k: v for k, v in all_methods.items() if not only or k in only}
    for d in sorted(p for p in data.iterdir() if p.name.startswith("cadrift")):
        meta = json.load(open(d / "meta.json"))
        q, t = pd.read_csv(d / "q.csv"), pd.read_csv(d / "t.csv")
        if q.shape[1] < 3 or min(len(q), len(t)) < 500:
            continue
        cache = {}
        ctx = dict(rng=np.random.default_rng(meta["rep"]), y="y", q_edges=lambda z: cache.setdefault(id(z), edges(z)))
        for m, f in all_methods.items():
            t0 = time.time()
            try:
                res = limited(m, f, q, t, ctx)
            except Exception as e:
                res = dict(answer="error", columns=[], detail=repr(e)[:200])
            names = res.get("columns", "")
            names = "+".join(map(str, names)) if isinstance(names, list) else (names or "")
            rows.append(dict(method=m, stream=d.name, drift=meta["drift"], nodes="+".join(meta["nodes"]), answer=res["answer"], columns=names, seconds=round(time.time() - t0, 2), detail=res.get("detail", res.get("error", ""))))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(d.name, flush=True)


if __name__ == "__main__":
    {"export": lambda: export(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1),
     "run": lambda: run(sys.argv[2], sys.argv[3], sys.argv[4].split(",") if len(sys.argv) > 4 else None), "all": lambda: cadrift(sys.argv[2], sys.argv[3], sys.argv[4].split(",") if len(sys.argv) > 4 else None)}[sys.argv[1]]()
