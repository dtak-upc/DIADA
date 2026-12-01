"""
Models on the table designs of organize.py: what each design sends to a model, per target, and what the model makes
of it. Run in the augbench image (the wide tables are the benchmark's true-join relations):
    python /diada/explorations/organize_eval.py credit_tj steel_tj jannis_tj

  data      the true-join wide table (school, which has none: the FREYJA-guided joins) (keys and join columns dropped, constant columns dropped, columns that leak the
            target dropped as in evaluate.py: matryoshka.evaluation.detect_target_leakage); 80/20 row splits,
            SPLITS of them (seeds 0..4), everything below redone per split
  graph     DIADA E (10 buckets, {=, !=, <, >}, patterns of at most 3 predicates, edges z > 4) on ALL rows (the lake
            is organized once, before any target or split; the systems also chose on all rows), with the link scores (edge_strength.strength); the base design by organize.organize
  target    the benchmark's original target (class) only
  configurations (the columns sent for target v):
    whole            every other column
    per column       per-column tables ({u} + its linked columns), served by the same rule as every design (all
                     tables containing v): v's neighbours and their neighbours
    components       v's connected component (DIADA's current output)
    neighbours       v's linked columns (DIADA's current output)
    pruned ...       neighbours / base 0-hop / base 1-hop on the graph after triangle breaking (prune.py)
    base 0-hop       the base design's tables containing v
    base 1-hop       those, plus every base table sharing a column with them
    system: <name>   each augmentation system's output on this lake (results/augbench/<lake>/<system>.parquet): the
                     query table's own features + the columns the system added (target-aware; chosen on all rows)
  model     LightGBM (compose_once_pilot.PARAMS: 300 trees, learning rate 0.05, 31 leaves, 4 threads); accuracy if the
            target is categorical or has <= 30 values, else R^2; no feature: the majority class / the training mean
  measured  score; training time; features the model does not use: never split on ("zero splits"), and with a
            permutation importance <= 0.001 on (up to) 5,000 test rows, 2 shuffles ("unused"); grouped: the columns
            sent are clustered by |Spearman| >= 0.7 (average linkage) and each group is shuffled as a whole; a group
            that does not lower the score is "irrelevant", in a needed group all but one column are "redundant"
Identical feature sets of one target are fitted once.
Writes /res/organize_eval/runs.csv (one row per split and configuration) and summary.csv (means over the splits).
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "augbench"))
OUT = Path("/res/organize_eval") if Path("/res").exists() else HERE.parent / "results" / "organize_eval"
SEED, SPLITS, PERM_ROWS, PERM_REPEATS, UNUSED, GROUP_RHO = 0, 5, 5000, 2, 0.001, 0.7
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=4, verbose=-1, random_state=SEED)
CONFIGS = ["whole", "per column", "components", "neighbours", "base 0-hop", "base 1-hop", "pruned neighbours",
           "pruned base 0-hop", "pruned base 1-hop", "top-5", "top-10", "top-20", "pruned top-5", "pruned top-10",
           "pruned top-20", "markov blanket", "pruned markov blanket", "pruned dedup top-20", "adaptive 0.05",
           "adaptive 0.1", "adaptive 0.2"]
PRUNE_MARGIN, PRUNE_EXPLAINERS, PRUNED_COPY_WEIGHT = 0.2, 10, 0.5  # the sweep's recommended setting
LAKE_CACHE = {}
LINK_MI = {}  # the links with their mutual information, per lake (selection_audit.py)  # the graph, pruning, designs and served sets: one per lake (all rows), not per split
SYS_SKIP = ("DIADA", "G-test", "diag")  # not augmentation systems
TIMINGS = []


def wide(lake: str) -> tuple[pd.DataFrame, pd.Series]:
    """the wide table, and the query keys of its rows (as strings, to attach the systems' outputs)"""
    from compose_diada import SPECS, materialize
    s = SPECS[lake]
    if lake.endswith("_tj") or lake.startswith("diada_"):  # the true joins (diada_: one-table lakes, build_diada.py)
        joins = [dict(left_table=f"query_{lake}", left_column=s["key"], right_table=f.stem, right_column=s["key"])
                 for f in sorted(Path(f"/lakes/{lake}").glob("*.csv"))]
    else:  # no true-join version (school): FREYJA's candidates resolved by guided_joins.py
        from guided_joins import resolve
        joins = resolve(lake)["joins"]
    w, origin, join_cols, kq = materialize(lake, joins)
    keys = w[s["key"]].astype(str).reset_index(drop=True)
    data = w.drop(columns=[kq] + [c for c in join_cols if c in w.columns])
    data = data.loc[:, data.nunique(dropna=True) > 1]
    data.columns = [c.split(".", 1)[-1] for c in data.columns]  # table_2_5.duration -> duration
    for c in data.columns:
        if not pd.api.types.is_numeric_dtype(data[c]) or data[c].dtype == bool:
            data[c] = data[c].astype("category")
    return data.reset_index(drop=True), keys


SYS_HELPERS = {"rank_target"}  # COCOA's helper: the rank of the target (left in its output; leaks the target)


def systems(lake: str, keys: pd.Series, target: str, exclude=()) -> tuple[pd.DataFrame, dict]:
    """each augmentation system's added columns (its saved output on this lake), aligned to the wide table's rows,
    named sys<i>_<column>; the base features (the query table's own) are added by the caller"""
    from compose_diada import SPECS
    key = SPECS[lake]["key"]
    cols, feats = {}, {}
    for f in sorted(Path(f"/res/{lake}").glob("*.parquet")):
        if f.stem.startswith(SYS_SKIP):
            continue
        a = pd.read_parquet(f)
        a[key] = a[key].astype(str)
        a = a.drop_duplicates(subset=[key]).set_index(key)
        names = []
        for c in a.columns:
            if c in (key, target) or c in exclude or c in SYS_HELPERS:  # exclude: the wide table's leaking
                continue  # columns (steel); SYS_HELPERS: a system's internal columns
            v = a[c].reindex(keys.values).reset_index(drop=True)
            if not pd.api.types.is_numeric_dtype(v) or v.dtype == bool:
                v = v.astype("category")
            name = "sys%d_%s" % (len(feats), re.sub(r"[^0-9A-Za-z_]", "_", str(c)))  # LightGBM-safe names
            cols[name] = v
            names.append(name)
        feats[f.stem] = names
    return pd.DataFrame(cols), feats


def classification(col: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(col) or col.nunique() <= 30


def fit(train, test, target, feats, clf):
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
        model = lgb.LGBMClassifier(**PARAMS).fit(train[feats], ytr)
        sec = time.perf_counter() - t
        sc = lambda X: accuracy_score(yte_s, model.predict(X))
    else:
        t = time.perf_counter()
        model = lgb.LGBMRegressor(**PARAMS).fit(train[feats], train[target].values)
        sec = time.perf_counter() - t
        sc = lambda X: r2_score(yte_s, model.predict(X))
    yte_full = yte if clf else test[target].values
    score = float(accuracy_score(yte_full, model.predict(test[feats])) if clf else r2_score(yte_full, model.predict(test[feats])))
    zero = int((model.booster_.feature_importance("split") == 0).sum())
    # permutation importance on a sample of the test rows
    rng = np.random.default_rng(SEED)
    rows = rng.choice(len(test), size=min(PERM_ROWS, len(test)), replace=False)
    X = test[feats].iloc[rows].reset_index(drop=True)
    yte_s = yte_full[rows]
    base = sc(X)
    unused = 0
    for f in feats:
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = X.copy()
            Xp[f] = pd.Series(X[f].iloc[rng.permutation(len(X))].values, index=X.index)
            drops.append(base - sc(Xp))
        unused += np.mean(drops) <= UNUSED
    # grouped: columns that move together (|Spearman| >= GROUP_RHO, average-linkage clusters) are shuffled together;
    # a group whose shuffle does not lower the score is irrelevant; in a needed group, all but one column are redundant
    groups = correlated_groups(X)
    irrelevant = redundant = 0
    for gcols in groups:
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            for f in gcols:  # the same row order for the whole group: its columns stay consistent with each other
                Xp[f] = pd.Series(X[f].iloc[perm].values, index=X.index)
            drops.append(base - sc(Xp))
        if np.mean(drops) <= UNUSED:
            irrelevant += len(gcols)
        else:
            redundant += len(gcols) - 1
    return score, sec, zero, int(unused), len(groups), irrelevant, redundant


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
    for c, l in zip(X.columns, lab):
        out.setdefault(l, []).append(c)
    return list(out.values())


def feature_sets(g, designs: dict, v: str) -> dict:
    import organize as O
    cols = set(g.cols)
    comp = next(c for c in O.components(g) if v in c)
    two_hop = set(g.N[v]).union(*(g.N[u] for u in g.N[v])) - {v} if g.N[v] else set()
    out = {"whole": cols - {v}, "per column": two_hop, "components": set(comp) - {v}, "neighbours": set(g.N[v])}
    for name, tables in designs.items():
        zero = O.served(tables, v)
        near = zero | {v}
        one = set().union(*[t for t in tables if t & near]) - {v} if near else set()
        out[f"{name} 0-hop"], out[f"{name} 1-hop"] = zero, one
    return {k: sorted(s) for k, s in out.items()}


def run(lake: str, split: int) -> pd.DataFrame:
    import organize as O
    from compose_diada import SPECS, labelled
    from edge_strength import strength
    data, keys = wide(lake)
    # the benchmark evaluation's leakage check (evaluate.py): columns that give the target away are dropped
    # (steel: the six fault indicators, of which the target is a function)
    from matryoshka.evaluation import detect_target_leakage
    task = SPECS[lake].get("task", "classification")
    leaky = detect_target_leakage(data, SPECS[lake]["target"], task)
    data = data.drop(columns=leaky)
    if split == 0:
        print(f"[{lake}] leaking columns dropped: {leaky}", flush=True)
    target = SPECS[lake]["target"]
    base_feats = [c for c in SPECS[lake]["categorical_features"] if c in data.columns and c != target]
    extra, sys_feats = systems(lake, keys, target, exclude=set(leaky))
    for name, fs in sys_feats.items():  # the same leakage check on each system's features
        leak = detect_target_leakage(pd.concat([data[[target] + base_feats], extra[fs]], axis=1), target, task)
        sys_feats[name] = base_feats + [c for c in fs if c not in leak]
    full = pd.concat([data, extra], axis=1)
    rng = np.random.default_rng(split)
    idx = rng.permutation(len(full))
    cut = int(0.8 * len(full))
    train, test = full.iloc[idx[:cut]].reset_index(drop=True), full.iloc[idx[cut:]].reset_index(drop=True)
    if lake not in LAKE_CACHE:
        LAKE_CACHE[lake] = organize_lake(lake, data, target)
    g, gp, designs, served, serve_s = LAKE_CACHE[lake]
    print(f"[{lake} split {split}] {data.shape[1]} columns, {len(train)} training rows", flush=True)
    rows = []
    for v in [SPECS[lake]["target"]]:
        # the benchmark's declared task when it has one (pol's regression target has few values, so the value rule
        # alone would score it as classification); else the value rule
        task = SPECS[lake].get("task")
        clf = task == "classification" if task in ("classification", "regression") else classification(data[v])
        sets = {**served, **{f"system: {k}": sorted(f) for k, f in sys_feats.items()}}
        done = {}
        for cfg in CONFIGS + [k for k in sets if k.startswith("system: ")]:
            key = tuple(sets[cfg])
            if key not in done:
                done[key] = fit(train, test, v, list(key), clf)
            score, sec, zero, unused, ngroups, irrelevant, redundant = done[key]
            rows.append(dict(lake=lake, split=split, target=v, task="classification" if clf else "regression", config=cfg,
                             features=len(key), score=score, fit_s=sec, zero_split=zero, unused=unused,
                             groups=ngroups, irrelevant=irrelevant, redundant=redundant, serve_s=serve_s.get(cfg, 0.0),
                             injected=sum(("_shuffled_" in f) or ("noise_" in f) for f in key)))
            r = rows[-1]
            print(f"[{lake} split {split}] {cfg:15s} {r['features']:>3} features  score {score:.4f}  "
                  f"unused {unused:>3}  zero splits {zero:>3}  fit {sec:.2f} s", flush=True)
    return pd.DataFrame(rows)


def organize_lake(lake: str, data: pd.DataFrame, target: str):
    """once per lake, on all rows: DIADA's graph, pruning (the recommended setting), the base design on both graphs,
    and every configuration's columns for the target (serving times measured)"""
    import organize as O
    from compose_diada import labelled
    from edge_strength import strength
    from prune import Tester, prune
    from serve import markov_blanket, top_k
    t = time.perf_counter()
    codes = labelled(data)
    edges, _ = strength(data, codes, max_size=3)
    g = O.Graph(list(data.columns), edges)
    compose_s = time.perf_counter() - t
    # DIADA detects the links; their strength is the mutual information of the two columns (Miller-Madow, the
    # pruning test's estimator), not DIADA's score: it orders the pruning (weaker explained by stronger) and top-k
    t = time.perf_counter()
    tester = Tester(codes)
    medges = edges.assign(z=[tester.mi(a, b) for a, b in zip(edges.a, edges.b)])
    mi_s = time.perf_counter() - t
    pedges, pstats = prune(medges, codes, margin=PRUNE_MARGIN, max_explainers=PRUNE_EXPLAINERS)
    pstats["seconds"] += mi_s
    gm = O.Graph(list(data.columns), medges)
    gp = O.Graph(list(data.columns), pedges)
    designs, design_s = {}, {}
    for name, gg, copy in [("base", g, 1.0), ("pruned", gp, PRUNED_COPY_WEIGHT)]:
        O.C_COPY = copy
        tables, sec = O.organize(gg, False)
        designs[name], design_s[name] = [t for t in tables if len(t) > 1], sec
        sc = O.score(gg, tables)
        print(f"[{lake}] {name}: {len(gg.z)} links, {sc['tables']} tables, {sc['copies_per_column']:.2f} copies per "
              f"column, organize {sec:.2f} s", flush=True)
    O.C_COPY = 1.0
    print(f"[{lake}] DIADA {compose_s:.1f} s, prune: {pstats}", flush=True)
    served = {**feature_sets(g, {"base": designs["base"]}, target),
              **{f"pruned {k}": f for k, f in feature_sets(gp, {"base": designs["pruned"]}, target).items()}}
    serve_s = {}
    for prefix, gg in [("", gm), ("pruned ", gp)]:
        for k in (5, 10, 20):
            t = time.perf_counter()
            served[f"{prefix}top-{k}"] = sorted(top_k(gg, target, k))
            serve_s[f"{prefix}top-{k}"] = time.perf_counter() - t
        t = time.perf_counter()
        served[f"{prefix}markov blanket"] = markov_blanket(Tester(codes), target, gg.N[target])
        serve_s[f"{prefix}markov blanket"] = time.perf_counter() - t
        print(f"[{lake}] {prefix}markov blanket: {len(served[prefix + 'markov blanket'])} of {len(gg.N[target])} "
              f"linked columns, {serve_s[prefix + 'markov blanket']:.1f} s", flush=True)
    from serve import adaptive, duplicate_groups
    t = time.perf_counter()
    rep = duplicate_groups(gp, tester)
    dup_s = time.perf_counter() - t
    print(f"[{lake}] near-duplicate groups: {len(set(rep.values()))} groups, {len(rep) - len(set(rep.values()))} "
          f"columns set aside, {dup_s:.1f} s", flush=True)
    t = time.perf_counter()
    served["pruned dedup top-20"] = sorted(top_k(O.Graph(list(data.columns), pedges[[rep.get(a, a) == a and
                                                 rep.get(b, b) == b for a, b in zip(pedges.a, pedges.b)]]), target, 20))
    serve_s["pruned dedup top-20"] = time.perf_counter() - t + dup_s
    for stop in (0.05, 0.1, 0.2):
        t = time.perf_counter()
        served[f"adaptive {stop}"] = adaptive(tester, target, gp.N[target], stop, rep)
        serve_s[f"adaptive {stop}"] = time.perf_counter() - t + dup_s
        print(f"[{lake}] adaptive {stop}: {len(served[f'adaptive {stop}'])} columns, {serve_s[f'adaptive {stop}']:.1f} s",
              flush=True)
    TIMINGS.append(dict(lake=lake, diada_s=compose_s, prune_s=pstats["seconds"], organize_s=design_s["base"],
                        organize_pruned_s=design_s["pruned"], tables=len(designs["base"]),
                        tables_pruned=len(designs["pruned"]), **{f"serve_{k}": v for k, v in serve_s.items()},
                        **{k: v for k, v in pstats.items() if k != "seconds"}))
    LINK_MI[lake] = medges
    return g, gp, designs, served, serve_s


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    whole = df[df.config == "whole"].set_index(["lake", "split"]).score
    df = df.assign(vs_whole=df.score - df.set_index(["lake", "split"]).index.map(whole).values,
                   unused_share=np.where(df.features > 0, df.unused / df.features.clip(lower=1), np.nan),
                   used=df.features - df.unused)
    g = df.groupby(["lake", "config"], sort=False)
    out = g.agg(splits=("split", "size"), score=("score", "mean"), score_sd=("score", "std"),
                features=("features", "mean"), used=("used", "mean"),
                unused=("unused", "mean"), unused_share=("unused_share", "mean"), zero_split=("zero_split", "mean"),
                groups=("groups", "mean"), irrelevant=("irrelevant", "mean"), redundant=("redundant", "mean"),
                injected=("injected", "mean"),
                vs_whole=("vs_whole", "mean"), fit_s=("fit_s", "mean")).reset_index()
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = [run(lake, split) for lake in sys.argv[1:] for split in range(SPLITS)]
    runs = pd.concat(frames, ignore_index=True)
    if (OUT / "runs.csv").exists():  # keep the other lakes' runs
        old = pd.read_csv(OUT / "runs.csv")
        runs = pd.concat([old[~old.lake.isin(runs.lake.unique())], runs], ignore_index=True)
    runs.to_csv(OUT / "runs.csv", index=False)
    tm = pd.DataFrame(TIMINGS)
    if (OUT / "timings.csv").exists():
        prev = pd.read_csv(OUT / "timings.csv")
        tm = pd.concat([prev[~prev.lake.isin(tm.lake.unique())], tm], ignore_index=True)
    tm.to_csv(OUT / "timings.csv", index=False)
    s = summarize(runs)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
