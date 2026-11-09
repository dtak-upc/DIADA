"""
Follow-ups to test 2 of the CF3 validation (explorations/cf3_planted.py), on the two cases it left open.

Part E, noisy keys: the one case left where predicates could still beat values. A star join of 1M rows from a
host table: a dimension of k rows, three real columns as D1, D2, D3, fact rows picking a key K at random; each D
of each row is replaced with probability nu by the value of another random host row (dirty attributes); F is a
noisy map of the observed D1. k is swept from 10 to 1M, nu over 1%, 5%, 20%. The value tests then face a
true bias: few rows per key make the plug-in CMI large, df / (2 n) with df growing with k.
All edges of the 5 columns are candidates (a complete graph, no LIMA): test 2 already measured the graph
at high cardinality (it loses edges and takes minutes), and this asks only whether the test decides correctly.
Truth, as in Part B of test 2:
  must go    D_i-D_j (independent given K, by construction even with noise), F-D2, F-D3
  must stay  K-D_i
  either-or  F-K or F-D1: at least one must stay. Likewise K-D_j or D_i-D_j when K is a function of the clean D_i
Methods: blind, pair (V1.cmi_exact), value (plug-in), value_mm (Miller-Madow), and
  value_shuffle   added here: CMI and MI minus their noise (the mean of 3 shuffles, of A within each value of B
                  for the CMI and of A overall for the MI), compared as usual. Much slower: about 40 s against 2 s in a trial
Decision rule, fixed before the run, on k >= 10,000, where the bias is expected:
  - if some value test reaches at least 90% of must-go removed and 90% of must-stay kept, values also handle noisy keys
  - if no value test does and V1.cmi does, predicates are needed for high-cardinality separators
  - if none does, noisy high-cardinality keys are an open problem for CF3, and all methods are reported as such
The budget of test 1 is reported too, but it is computed on the same biased values at high k, so the truth decides.

Part F, row sampling for the CF3 test: can the value test stop reading every row?
Accuracy: the planted tables of test 2 Part A at eta = 0.1, same truth, same LIMA graph on the full table. Methods:
  mm_full   value_mm on all rows, the reference
  mm_<m>    value_mm on one shared uniform sample of m rows (as in Sergi's note, one sample for all tests; here one
            per table, not one per component), for m in 1,000, 5,000, 20,000, 50,000 when below half the table
  sequential  V1.value_space_sample (explorations/v1_value.py): sequential, its own stream per triangle
Budgets are always computed on the full table. Also reported: the agreement of the cut set with mm_full (Jaccard).
Scale: drive_diagnosis bootstrapped to 1M, 3M and 10M rows (no new distinct rows, so only time and agreement with
mm_full at 1M are meaningful): graph, then mm_<m> and sequential. mm_full only at 1M. Limit of 20 minutes per size.
Decision rule, fixed before the run: sampling is adopted at the smallest m where, pooled over the tables at least
2m rows long,
  1. real-column cuts within the full-table budget >= 90%
  2. must-go removed and must-stay kept each within 2 points of mm_full on those same tables
  3. at 1M rows, end to end, at least 5 times faster than mm_full
Otherwise the CF3 test keeps reading every row.

Run with:  python explorations/cf3_keys_sampling.py [--parts E F G] [--cache DIR]  (G = the scale part of F)
Writes results/cf3_keys_sampling/{partE.csv, partF.csv, partG.csv, log}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from diada import paths  # noqa: E402

ROOT = HERE.parent
OUT = paths.RESULTS_DIR / "cf3_keys_sampling"
MARGIN = 0.2
SHUFFLES = 3
STAR_ROWS = 1_000_000
STAR_HOSTS = ["diamonds", "bank", "covertype"]
KEYS = [100_000, 1_000_000, 10_000, 1_000, 100, 10]  # the high cardinalities the rule judges come first
NOISES = [0.05, 0.2, 0.01]
SAMPLES = [1_000, 5_000, 20_000, 50_000]
ETA = 0.1
SCALE_HOST = "drive_diagnosis"
SCALE_ROWS = [1_000_000, 3_000_000, 10_000_000]
SCALE_SAMPLES = [5_000, 20_000, 50_000]
TABLE_TIMEOUT = 1800
SCALE_TIMEOUT = 1200
MEMORY_LIMIT_GB = 10.0


def noisy_star(host: dict, k: int, nu: float, n: int, name: str) -> tuple:
    import cf3_planted as cp
    rng = cp.rng_for("noisy-star", name, k, nu, n)
    names = sorted(host, key=lambda c: -cp.entropy_of(host[c])[0])
    d_cols = [c for c in names if int(host[c].max()) >= 2][:3]
    size = len(host[d_cols[0]])
    row = rng.integers(0, size, k)
    key = rng.integers(0, k, n).astype(np.int32)
    raw = {"K": np.unique(key, return_inverse=True)[1].astype(np.int32)}
    clean = {}
    for i, c in enumerate(d_cols):
        v = host[c][row][key]
        clean[f"D{i + 1}"] = np.unique(v, return_inverse=True)[1].astype(np.int32)
        if nu > 0:
            v = v.copy()
            swap = rng.random(n) < nu
            v[swap] = host[c][rng.integers(0, size, int(swap.sum()))]
        raw[f"D{i + 1}"] = np.unique(v, return_inverse=True)[1].astype(np.int32)
    raw["F"] = cp.noisy_map(raw["D1"], 4, 0.2, rng)
    truth = {frozenset(e): "go" for e in [("D1", "D2"), ("D1", "D3"), ("D2", "D3"), ("F", "D2"), ("F", "D3")]}
    truth.update({frozenset(e): "stay" for e in [("K", "D1"), ("K", "D2"), ("K", "D3")]})
    either = [(frozenset(("F", "K")), frozenset(("F", "D1")))]
    for i in ("D1", "D2", "D3"):  # K is a function of the clean D_i: they are copies of each other, up to the noise
        if cp.entropy_of(raw["K"], clean[i])[0] - cp.entropy_of(clean[i])[0] < 1e-9:
            truth.pop(frozenset(("K", i)), None)
            for j in ("D1", "D2", "D3"):
                if j != i:
                    truth.pop(frozenset((i, j)), None)
                    truth.pop(frozenset(("K", j)), None)
                    either.append((frozenset(("K", j)), frozenset((i, j))))
    return raw, truth, either


def shuffle_test(ref):
    """value test on what is left after subtracting the noise of the CMI and of the MI"""
    def test(cols, a, b, c, margin=MARGIN):
        t = ref.triple(a, b, c)
        cmi0, mi0 = ref.noise(a, b, c, reps=SHUFFLES)
        cmi, mi = max(0.0, t["v_cmi"] - cmi0), max(0.0, t["v_mi"] - mi0)
        s = cmi / mi if mi > 0 else 0.0
        return dict(cmi=cmi, mi=mi, s=s, d=cmi - margin * mi, decision="small" if cmi < margin * mi or mi <= 0 else "large", order=s,
                    pairs=0, batches=0, how="exact")
    return test


def worker_e(name: str, k: int, nu: float, cache: str) -> None:
    import cf3_planted as cp
    import v1_cmi
    from cf3_definition_check import Reference, blind_test, cut_rows
    host = cp.host_codes(name, Path(cache))
    raw, truth, either = noisy_star(host, k, nu, STAR_ROWS, name)
    nodes = list(raw)
    base = nx.complete_graph(nodes)
    cols = v1_cmi.Columns(raw)
    ref = Reference(cols)
    fns = cp.tests_of(cols, blind_test)
    fns["value_shuffle"] = shuffle_test(ref)
    record = dict(star_host=name, k=k, nu=nu, n=STAR_ROWS, k_seen=int(raw["K"].max()) + 1)
    rows, noise = [], {}
    for method, fn in fns.items():
        t0 = time.perf_counter()
        g, splits, tests = v1_cmi.find_splits(base, cols, fn, MARGIN, "stable", 1)
        seconds = time.perf_counter() - t0
        cuts = pd.DataFrame(cut_rows(method, splits, ref, cols, cp.role_b, noise)) if splits else pd.DataFrame()
        rows.append(dict(record, method=method, seconds=round(seconds, 3), cuts=len(cuts), within=int(cuts.within_corrected.sum()) if len(cuts) else 0,
                         within_noise=int(cuts.within_above_noise.sum()) if len(cuts) else 0, **cp.judge(g, base, truth, either),
                         kept=json.dumps(sorted(" - ".join(sorted(e)) for e in g.edges))))
    print(json.dumps(dict(rows=rows), default=float))


def sample_columns(raw: dict, m: int, seed_parts: tuple) -> dict:
    import cf3_planted as cp
    n = len(next(iter(raw.values())))
    idx = cp.rng_for("sample", *seed_parts, m).choice(n, m, replace=False)
    out = {}
    for c, v in raw.items():
        x = np.unique(v[idx], return_inverse=True)[1]  # the codes must be contiguous in the sample
        out[c] = x.astype(np.int32)
    return out


def worker_f(name: str, cache: str) -> None:
    import cf3_planted as cp
    import v1_cmi
    import v1_value
    from cf3_definition_check import Reference, blind_test, cut_rows
    cols0 = cp.host_codes(name, Path(cache))
    hubs = cp.choose_hubs(cols0, cp.rng_for("hubs", name))
    if not hubs:
        print(json.dumps(dict(rows=[])))
        return
    raw, truth, either, plants, excluded = cp.plant(cols0, hubs, ETA, (name, ETA))
    nodes = list(raw)
    base, base_seconds = cp.graph_of(nodes, raw)
    n = len(next(iter(raw.values())))
    full = v1_cmi.Columns(raw)
    ref = Reference(full)
    mm = cp.tests_of(full, blind_test)["value_mm"]
    record = dict(host=name, n=n, columns=len(nodes), base_seconds=round(base_seconds, 3), base_edges=base.number_of_edges())
    rows, noise, reference = [], {}, None

    def report(method: str, m: int, g, splits, tests, seconds: float) -> None:
        nonlocal reference
        cuts = pd.DataFrame(cut_rows(method, splits, ref, full, cp.role_a, noise)) if splits else pd.DataFrame()
        real = cuts[cuts.kind == "real-real"] if len(cuts) else cuts
        cut_set = {frozenset((t["a"], t["c"])) for t in splits}
        if reference is None:
            reference = cut_set
        jac = len(cut_set & reference) / max(1, len(cut_set | reference))
        rows.append(dict(record, method=method, m=m, seconds=round(seconds, 3), cuts=len(cuts), within=int(cuts.within_corrected.sum()) if len(cuts) else 0,
                         within_noise=int(cuts.within_above_noise.sum()) if len(cuts) else 0, cuts_real=len(real),
                         within_real=int(real.within_corrected.sum()) if len(real) else 0, jaccard=round(jac, 4),
                         rows_read=int(sum(t.get("pairs", 0) for t in tests)), **cp.judge(g, base, truth, either)))

    t0 = time.perf_counter()
    g, splits, tests = v1_cmi.find_splits(base, full, mm, MARGIN, "stable", 1)
    report("mm_full", n, g, splits, tests, time.perf_counter() - t0)
    for m in SAMPLES:
        if m * 2 > n:
            continue
        t0 = time.perf_counter()
        small = v1_cmi.Columns(sample_columns(raw, m, (name,)))
        mm_small = cp.tests_of(small, blind_test)["value_mm"]
        g, splits, tests = v1_cmi.find_splits(base, small, mm_small, MARGIN, "stable", 1)
        report(f"mm_{m}", m, g, splits, tests, time.perf_counter() - t0)
    t0 = time.perf_counter()
    g, splits, tests = v1_cmi.find_splits(base, full, v1_value.sample_test, MARGIN, "stable", 1)
    report("sequential", 0, g, splits, tests, time.perf_counter() - t0)
    print(json.dumps(dict(rows=rows), default=float))


def worker_g(size: int, cache: str) -> None:
    import cf3_planted as cp
    import v1_cmi
    import v1_value
    from cf3_definition_check import blind_test
    host = cp.host_codes(SCALE_HOST, Path(cache))
    idx = cp.rng_for("rows", size).integers(0, len(next(iter(host.values()))), size)  # the same rows as test 2 Part C
    raw = {c: np.ascontiguousarray(v[idx]) for c, v in host.items()}
    nodes = list(raw)
    base, base_seconds = cp.graph_of(nodes, raw)
    print(json.dumps(dict(stage="graph", seconds=base_seconds, edges=base.number_of_edges())), flush=True)
    results = {}
    for m in SCALE_SAMPLES:
        t0 = time.perf_counter()
        small = v1_cmi.Columns(sample_columns(raw, m, (SCALE_HOST, size)))
        _, splits, tests = v1_cmi.find_splits(base, small, cp.tests_of(small, blind_test)["value_mm"], MARGIN, "stable", 1)
        results[f"mm_{m}"] = {frozenset((t["a"], t["c"])) for t in splits}
        print(json.dumps(dict(stage=f"mm_{m}", seconds=time.perf_counter() - t0, cuts=len(splits), triples=len(tests))), flush=True)
    full = v1_cmi.Columns(raw)
    t0 = time.perf_counter()
    _, splits, tests = v1_cmi.find_splits(base, full, v1_value.sample_test, MARGIN, "stable", 1)
    results["sequential"] = {frozenset((t["a"], t["c"])) for t in splits}
    print(json.dumps(dict(stage="sequential", seconds=time.perf_counter() - t0, cuts=len(splits),
                          rows_read=int(sum(t.get("pairs", 0) for t in tests)))), flush=True)
    if size == SCALE_ROWS[0]:
        t0 = time.perf_counter()
        _, splits, tests = v1_cmi.find_splits(base, full, cp.tests_of(full, blind_test)["value_mm"], MARGIN, "stable", 1)
        reference = {frozenset((t["a"], t["c"])) for t in splits}
        print(json.dumps(dict(stage="mm_full", seconds=time.perf_counter() - t0, cuts=len(splits))), flush=True)
        for method, cut_set in results.items():
            print(json.dumps(dict(stage=f"{method}_agreement", jaccard=len(cut_set & reference) / max(1, len(cut_set | reference)))), flush=True)


def call(args: list, timeout: int, env: dict) -> tuple:
    """a worker with a time and a memory limit: (status, stdout)"""
    import cf3_planted as cp
    proc = subprocess.Popen([sys.executable, "-W", "ignore", __file__, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    stop, hit = threading.Event(), {}
    threading.Thread(target=cp.watch_memory, args=(proc.pid, MEMORY_LIMIT_GB, stop, hit), daemon=True).start()
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        return "timeout", out
    stop.set()
    if hit:
        return f"memory {hit['memory']:.1f} GB", out
    return ("ok" if proc.returncode == 0 else "error: " + err[-400:]), out


def save(rows: list, path: Path) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="*", default=["E", "F", "G"])
    parser.add_argument("--hosts", nargs="*")
    parser.add_argument("--keys", nargs="*", type=int, default=KEYS)
    parser.add_argument("--noises", nargs="*", type=float, default=NOISES)
    parser.add_argument("--sizes", nargs="*", type=int, default=SCALE_ROWS)
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_mn_cache"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--worker", nargs="*")
    args = parser.parse_args()
    if args.worker:
        kind = args.worker[0]
        if kind == "E":
            worker_e(args.worker[1], int(args.worker[2]), float(args.worker[3]), args.worker[4])
        elif kind == "F":
            worker_f(args.worker[1], args.worker[2])
        else:
            worker_g(int(args.worker[1]), args.worker[2])
        return
    bench = yaml.safe_load(open(ROOT / "benchmarks.yaml"))
    sizes = {n: os.path.getsize(ROOT / "data" / "base_datasets" / f"{n}.csv") for n in bench}
    hosts = args.hosts or sorted([n for n in bench if n != "superconductivity"], key=sizes.get)
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if "E" in args.parts:
        rows = []
        for k in args.keys:
            start = time.perf_counter()
            status = "ok"
            for name in (args.hosts or STAR_HOSTS):
                for nu in args.noises:
                    st, text = call(["--worker", "E", name, str(k), str(nu), str(cache)], TABLE_TIMEOUT, env)
                    if st == "ok":
                        rows += json.loads(text.strip().splitlines()[-1])["rows"]
                    else:
                        status = f"{name} nu={nu}: {st}"
                        rows.append(dict(star_host=name, k=k, nu=nu, method="-", status=st))
                    save(rows, out / "partE.csv")
            print(f"E k={k}: {status} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "F" in args.parts:
        rows = []
        for name in hosts:
            start = time.perf_counter()
            st, text = call(["--worker", "F", name, str(cache)], TABLE_TIMEOUT, env)
            if st == "ok":
                rows += json.loads(text.strip().splitlines()[-1])["rows"]
            else:
                rows.append(dict(host=name, method="-", status=st))
            save(rows, out / "partF.csv")
            print(f"F {name}: {st} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "G" in args.parts:
        rows = []
        for size in args.sizes:
            start = time.perf_counter()
            st, text = call(["--worker", "G", str(size), str(cache)], SCALE_TIMEOUT, env)
            row = dict(rows=size, status=st)
            for line in (text or "").strip().splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                row.update({f"{d['stage']}_{k}": v for k, v in d.items() if k != "stage"})
            rows.append(row)
            save(rows, out / "partG.csv")
            print(f"G rows={size}: {st} ({time.perf_counter() - start:.0f} s)", flush=True)
            if st != "ok":
                break


if __name__ == "__main__":
    main()
