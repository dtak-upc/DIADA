"""
Experiments "remove noise" (the DIADA paper's 17 noisy tables, lakes diada_<name>) and "find and select" (AugBench:
the Matryoshka paper's AutoFeat lakes, <lake> and their true-join copies <lake>_tj), with every method on the same
query rows, splits and models. Run in the augbench image (explorations/augbench/run.sh):

    python /diada/resubmission/bench.py build  diada_bank credit ...     steps 1-2 per lake (lake tables + query table)
    python /diada/resubmission/bench.py eval   diada_bank credit ... [--model lgbm|rf] [--options ...]
    python /diada/resubmission/bench.py sizes  diada_bank credit ...     structure sizes and offline seconds per system

  lake      /aug/lakes/<lake>/*.csv plus the raw query table /aug/q/<lake>/raw_<query>.csv (named "query"); DIADA
            discovers the joins itself (step 1) and never sees the target before step 3
  target    the benchmark's target column of the query table
  methods   query alone (the prepared query table's own features: what every system starts from),
            whole (query + every column of the query's step-1 wide table),
            DIADA <option> (query + the served columns; options as in diada.lake.select),
            system: <name> (query + the columns the system added: RES/<lake>/<system>.parquet, run_all.sh)
  leakage   matryoshka.evaluation.detect_target_leakage on each method's columns (as evaluate.py)
  splits    80/20, seeds 0-4, the same for every method
  models    lgbm (default): LightGBM with the measures (zero splits, unused, irrelevant / redundant groups, injected
            noise sent); rf: the Matryoshka paper's random forest (score only)
Outputs (OUT/bench/): <lake>/ (the DIADA build), runs[_rf].csv (lake, split, method, columns, score, measures),
serve.csv (per lake: links, served, seconds per option), sizes.csv.
Known limit: with base pairs (the default), a column two joins away from the query table is never tested against the
target, so it cannot be served. On the original (multi-hop) AugBench lakes use the _tj copies, or a pairs = all build
(--pairs all), see RUN_EXPERIMENTS.md.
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
from resub_common import AUG, OUT, REPO, RES, SPLITS, fit_lgbm, fit_rf, save_rows, systems  # noqa: E402

from diada.lake import Graph, Settings, build, choose  # noqa: E402
from diada.lake.io import read_table  # noqa: E402
from diada.lake.select import warm_up  # noqa: E402

D = OUT / "bench"
OPTIONS = ["everything", "elbow", "top20", "top50", "unique", "unique_elbow"]
INJECTED = ("_shuffled_", "noise_")


def spec(lake: str) -> dict:
    """the benchmark's query (explorations/augbench/common.py specs(): the Matryoshka paper's AutoFeat queries, their
    _tj copies, the DIADA tables)"""
    import importlib.util
    f = REPO / "explorations" / "augbench" / "common.py"
    m = importlib.util.spec_from_file_location("augbench_common", f)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return mod.specs()[lake]


def lake_paths(lake: str) -> dict:
    s = spec(lake)
    paths = {f.stem: f for f in sorted((AUG / "lakes" / lake).glob("*.csv"))}
    raw = AUG / "q" / lake / f"raw_{s['query_table']}"
    if not raw.exists():
        raise FileNotFoundError(f"{raw}: run the systems' prepare step first (run_all.sh '{lake}' prepare)")
    paths["query"] = raw
    return paths


def out_dir(lake: str, pairs: str) -> Path:
    return D / (lake if pairs == "base" else f"{lake}__pairs_all")


def cmd_build(lakes, pairs):
    for lake in lakes:
        out = out_dir(lake, pairs)
        if (out / "build.json").exists():
            print(f"[{lake}] built already")
            continue
        build(lake_paths(lake), out, Settings(pairs=pairs))


def data_of(lake: str):
    """the prepared query table (the rows every method is scored on: the raw query's rows with a key and a target, in
    order), its keys, its own features, and which raw rows they are"""
    s = spec(lake)
    q = pd.read_csv(AUG / "q" / lake / s["query_table"], low_memory=False)
    raw = read_table(lake_paths(lake)["query"])
    keep = np.flatnonzero((raw[s["key"]].notna() & raw[s["target"]].notna()).to_numpy())
    if len(keep) != len(q):
        raise RuntimeError(f"{lake}: prepared query {len(q)} rows, raw query {len(keep)} usable: rows cannot be matched")
    keys = q[s["key"]].astype(str).reset_index(drop=True)
    own = [c for c in q.columns if c not in (s["key"], s["target"])]
    for c in own:
        if not pd.api.types.is_numeric_dtype(q[c]) or q[c].dtype == bool:
            q[c] = q[c].astype("category")
    return q.reset_index(drop=True), keys, own, keep


def cmd_eval(lakes, model, options, pairs):
    from matryoshka.evaluation import detect_target_leakage
    warm_up()
    fit = fit_rf if model == "rf" else fit_lgbm
    runs_f = D / ("runs.csv" if model == "lgbm" else f"runs_{model}.csv")
    for lake in lakes:
        s = spec(lake)
        target, task = s["target"], s.get("task", "classification")
        clf = task != "regression"
        g = Graph(out_dir(lake, pairs))
        q, keys, own, rows = data_of(lake)
        frame, mi, info = g.serve("query", target)
        served = frame.iloc[rows].reset_index(drop=True)
        y = q[target]
        chosen, sec, tests = choose(served, mi, y, options, classification=clf)
        whole, whole_s = g.whole("query")
        whole = whole.iloc[rows].reset_index(drop=True)
        extra, sysf = systems(lake, keys, s["key"], target)
        cols = {"query alone": [], "whole": [f"w:{c}" for c in whole.columns],
                **{f"DIADA {o}": list(v) for o, v in chosen.items()},
                **{f"system: {k}": v for k, v in sysf.items()}}
        full = pd.concat([q[own + [target]], served, whole.add_prefix("w:"), extra], axis=1)
        full = full.loc[:, ~full.columns.duplicated()]
        sets = {}
        for m, c in cols.items():
            leak = detect_target_leakage(full[[target] + own + c], target, task) if c else []
            sets[m] = own + [x for x in c if x not in set(leak)]
        rec = {**info, "lake": lake, "whole_columns": whole.shape[1], "whole_s": whole_s,
               **{f"sent_{o}": len(v) for o, v in chosen.items()}, **{f"select_{o}_s": t for o, t in sec.items()}}
        save_rows(D / "serve.csv", pd.DataFrame([rec]), ["lake"])
        print(f"[{lake}] served {info['served']} of {info['linked']} linked in {info['seconds']:.2f} s; " +
              ", ".join(f"{o} {len(v)}" for o, v in chosen.items()), flush=True)
        rows = []
        for split in range(SPLITS):
            idx = np.random.default_rng(split).permutation(len(full))
            cut = int(0.8 * len(full))
            tr, te = full.iloc[idx[:cut]].reset_index(drop=True), full.iloc[idx[cut:]].reset_index(drop=True)
            tr, te = tr[tr[target].notna()], te[te[target].notna()]
            done = {}
            for m, feats in sets.items():
                k = tuple(feats)
                if k not in done:
                    done[k] = fit(tr, te, target, list(k), clf)
                score, fsec, zero, unused, ngroups, irr, red = done[k]
                added = [f for f in feats if f not in own]
                rows.append(dict(lake=lake, split=split, target=target, task=task, model=model, method=m,
                                 columns=len(feats), added=len(added), score=score, fit_s=fsec, zero_split=zero,
                                 unused=unused, groups=ngroups, irrelevant=irr, redundant=red,
                                 injected=sum(any(t in f for t in INJECTED) for f in added)))
            print(f"[{lake} split {split}] " + ", ".join(f"{r['method']} {r['score']:.3f}" for r in rows[-len(sets):]), flush=True)
        save_rows(runs_f, pd.DataFrame(rows), ["lake", "split", "method", "model"])


def cmd_sizes(lakes, pairs):
    """DIADA: steps 1-2 seconds and the stored structures (graph, joins, nodes); systems: offline seconds and
    their indexes (RES/<lake>/_index_*.json, _lsh.json, _index_sizes.txt when run_diada_rest.sh wrote it)"""
    rows = []
    for lake in lakes:
        b = json.loads((out_dir(lake, pairs) / "build.json").read_text())
        rows.append(dict(lake=lake, method="DIADA", offline_s=b["step1_s"] + b["step2_s"], step1_s=b["step1_s"],
                         step2_s=b["step2_s"], bytes=sum(b["structure_bytes"].values()), links=b["edges"]))
        for f in sorted((RES / lake).glob("_index_*.json")):
            rows.append(dict(lake=lake, method=f.stem[len("_index_"):], offline_s=json.loads(f.read_text()).get("offline_s")))
        if (RES / lake / "_lsh.json").exists():
            rows.append(dict(lake=lake, method="lsh", offline_s=json.loads((RES / lake / "_lsh.json").read_text())["index_s"]))
        sz = RES / lake / "_index_sizes.txt"
        if sz.exists():
            for line in sz.read_text().split():
                name, _, n = line.rpartition("|")
                rows.append(dict(lake=lake, method=f"size:{name}", bytes=int(n)))
    save_rows(D / "sizes.csv", pd.DataFrame(rows), ["lake", "method"])
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "sizes"])
    ap.add_argument("lakes", nargs="+")
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "rf"])
    ap.add_argument("--options", nargs="*", default=OPTIONS)
    ap.add_argument("--pairs", default="base", choices=["base", "all"])
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.cmd == "build":
        cmd_build(a.lakes, a.pairs)
    elif a.cmd == "eval":
        cmd_eval(a.lakes, a.model, a.options, a.pairs)
    else:
        cmd_sizes(a.lakes, a.pairs)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
