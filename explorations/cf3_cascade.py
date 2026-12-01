"""
Step 1 of the CF3 plan: one CF3 test instead of several variants, built from what the earlier sweeps found
(explorations/cf3_definition_check.py, cf3_planted.py, cf3_keys_sampling.py).

The cascade decides each test A-C given B with the cheapest step that can be trusted:
  0 shortcut  B determines C (or A) exactly in the table: the CMI is 0, no test (Sergi's rule 1, read off the rows)
  1 sample    value test with the Miller-Madow correction on one shared sample of m rows, if the sample has at least
              R rows per cell of the grid: m / (kA * kB * kC) >= R
  2 full MM   the same on all rows, if n / (kA * kB * kC) >= R
  3 shuffle   all rows, with the noise of the CMI and of the MI removed by shuffling (3 shuffles)
m = 20,000 for tables of at least 40,000 rows, otherwise no sample. R = 20.
The threshold R was chosen from the earlier results, so this is not an independent test of its value: 20,000 rows on
1,000 cells (20 per cell) was accurate and 5,000 rows (5 per cell) was not, and Miller-Madow stopped being enough on noisy
keys between 100 and 10 rows per cell. What is new is the combination, on tables and regimes run together.

Part H, noisy keys with sampling, the combination left open. The star join of cf3_keys_sampling.py at 1M rows, on a complete
graph, for k in 1,000, 10,000, 100,000, 1M and nu in 0, 5%, 20%. Methods: cascade, mm_20000 and shuffle_20000 (each test on
the shared sample, whatever the cardinality). Same truth as Part E.

Part I, normal tables: the planted tables of cf3_planted.py at eta = 0.1. Methods: mm_full, cascade. Then a bootstrap
of drive_diagnosis at 1M and 10M rows for time, and the agreement with mm_full at 1M.

Part J, two conditioning columns. In each of 8 hosts, two independent real columns B1 and B2 (the pair with the least
information, each with at least 3 values), and planted A and C, both noisy maps of the pair (B1, B2) with eta = 0.1. So A-C is
explained only by the two columns together. Truth: A-C must go; A-B1, A-B2, C-B1, C-B2 must stay. A control, A2 (a map of the pair
with eta = 0.5) and D2 (80% a map of A2, otherwise random): A2-D2 must stay, if the CMI given the pair is at least half of the MI.
Methods: pair (V1.cmi_exact), mm_full and cascade, each at level 1 and at level 2.

Part K, a direct link that a key cannot explain (added after Part H, where shuffling on the sample scored 100%). In Part H every edge
explained by K is meant to go, so a method that says "K explains everything" looks perfect. Here D2 copies a map of D1 on a share rho of
the rows (20%, 50%), row by row, so D1-D2 must stay. The other attributes get 5% noise as in Part H. D1-D2 is judged only if, at
k = 100 with the same rho and host, the CMI given K is at least 20% of the MI (the budget), computed with the shuffle correction.
k in 1,000, 10,000, 100,000, 1M. Methods: cascade, mm_20000, shuffle_20000, mm_full, shuffle_full.
Rule, fixed before Part K ran: shuffling on the sample replaces the full-row steps only if, at k >= 10,000, it keeps at least
90% of the judged D1-D2 links, and removes at least 90% of the must-go edges.

Part L, a direct link a key really cannot explain (added because Part K was wrong by design: D1 is a function of K, so a copy of D1 is
explained by K, and its gate passed only 5 borderline tables). G is a noisy map (20% random) of the row-level F, which is itself a noisy
map of D1. So F-G must stay, because F varies within each key. G is separated from every other column by F: those edges must go. Same k and
methods as Part K, 5% noise on the attributes. F-G is judged only if the CMI given K, from k = 100 with shuffling removed, is at least 30% of
the MI of the table tested, 1.5 times the budget (set after a trial on bank, where a gate of 50% excluded a ratio of 0.45). Rule, fixed before Part L ran: as in Part K, on F-G.

Decision rules, fixed before the run.
Cascade adopted if all hold:
  H1. Part H, k >= 10,000, nu > 0: must-go removed >= 90% and must-stay kept >= 90%
  H2. Part H, nu = 0: must-go removed >= 90% and must-stay kept >= 90% at every k
  I1. Part I: real-column cuts within the full-table budget >= 90%
  I2. Part I: must-go removed and must-stay kept each within 2 points of mm_full
  I3. at 1M rows, end to end, at least 5 times faster than mm_full
Level 2 becomes the default if, for the cascade, must-go (A-C) removed >= 90%, must-stay kept >= 90%, real-column level-2 cuts
within budget >= 90%, and the time is at most 10 times that of level 1. Otherwise order k stays a parameter, defaulting to 1.

Run with:  python explorations/cf3_cascade.py [--parts H I J K L] [--cache DIR]
Writes results/cf3_cascade/{partH.csv, partI.csv, partIscale.csv, partJ.csv, log}
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from diada import paths  # noqa: E402

ROOT = HERE.parent
OUT = paths.RESULTS_DIR / "cf3_cascade"
MARGIN = 0.2
SAMPLE = 20_000
MIN_ROWS_TO_SAMPLE = 40_000
PER_CELL = 20
SHUFFLES = 3
ETA = 0.1
STAR_ROWS = 1_000_000
STAR_HOSTS = ["diamonds", "bank", "covertype"]
KEYS = [100_000, 1_000_000, 10_000, 1_000]
NOISES = [0.05, 0.2, 0.0]
SCALE_HOST = "drive_diagnosis"
SCALE_ROWS = [1_000_000, 10_000_000]
LEVEL2_HOSTS = ["students", "pendigits", "avocado_sales", "house_sales", "covertype", "bank", "nasa", "pol"]
TABLE_TIMEOUT = 1800
SCALE_TIMEOUT = 1500
MEMORY_LIMIT_GB = 10.0


class Cascade:
    """the cascade as a test function for v1_cmi.find_splits; `full` is the table, `small` its shared sample or None"""

    def __init__(self, full, small):
        from cf3_definition_check import Reference
        self.full, self.small, self.ref = full, small, Reference(full)
        self.stages = Counter()
        self.functional = {}

    def determines(self, b: str, c: str) -> bool:
        key = (b, c)
        if key not in self.functional:
            x = self.full.codes[b].astype(np.int64) * self.full.k[c] + self.full.codes[c]
            self.functional[key] = len(np.unique(x)) == self.full.k[b]
        return self.functional[key]

    def _mm(self, cols, a, b, c, margin):
        import v1_value as v
        cmi = v.information(*v.strata(*v._rows(cols, a, b, c)), corrected=True)[0]
        mi = v.information(*v.strata(*v._rows(cols, a, None, c)), corrected=True)[0]
        s = cmi / mi if mi > 0 else 0.0
        return dict(cmi=cmi, mi=mi, s=s, d=cmi - margin * mi, decision="small" if cmi < margin * mi or mi <= 0 else "large", order=s,
                    pairs=0, batches=0, how="exact")

    def __call__(self, cols, a, b, c, margin=MARGIN):
        import v1_cmi
        full, small = self.full, self.small
        if self.determines(b, c) or self.determines(b, a):
            self.stages["shortcut"] += 1
            return dict(cmi=0.0, mi=0.0, s=0.0, d=0.0, decision="small", order=0.0, pairs=0, batches=0, how="shortcut")
        if small is not None:
            extra = small.pair(*b.split(v1_cmi.PAIR)) if v1_cmi.PAIR in b else None
            cells = small.k[a] * small.k[b] * small.k[c]
            trusted = small.n / cells >= PER_CELL
            out = self._mm(small, a, b, c, margin) if trusted else None
            if extra:
                small.forget(extra)
            if trusted:
                self.stages["sample"] += 1
                return out
        if full.n / (full.k[a] * full.k[b] * full.k[c]) >= PER_CELL:
            self.stages["full"] += 1
            return self._mm(full, a, b, c, margin)
        self.stages["shuffle"] += 1
        t = self.ref.triple(a, b, c)
        cmi0, mi0 = self.ref.noise(a, b, c, reps=SHUFFLES)
        cmi, mi = max(0.0, t["v_cmi"] - cmi0), max(0.0, t["v_mi"] - mi0)
        s = cmi / mi if mi > 0 else 0.0
        return dict(cmi=cmi, mi=mi, s=s, d=cmi - margin * mi, decision="small" if cmi < margin * mi or mi <= 0 else "large", order=s,
                    pairs=0, batches=0, how="shuffle")


def small_columns(raw: dict, name, m: int):
    import cf3_keys_sampling as ks
    import v1_cmi
    return v1_cmi.Columns(ks.sample_columns(raw, m, (name,)))


def worker_h(name: str, k: int, nu: float, cache: str) -> None:
    import cf3_keys_sampling as ks
    import cf3_planted as cp
    import v1_cmi
    from cf3_definition_check import Reference, blind_test
    host = cp.host_codes(name, Path(cache))
    raw, truth, either = ks.noisy_star(host, k, nu, STAR_ROWS, name)
    base = nx.complete_graph(list(raw))
    full = v1_cmi.Columns(raw)
    small = small_columns(raw, name, SAMPLE)
    record = dict(star_host=name, k=k, nu=nu, n=STAR_ROWS, k_seen=int(raw["K"].max()) + 1, k_in_sample=small.k["K"])
    cascade = Cascade(full, small)
    fns = dict(cascade=cascade, mm_20000=cp.tests_of(small, blind_test)["value_mm"], shuffle_20000=ks.shuffle_test(Reference(small)))
    rows = []
    for method, fn in fns.items():
        t0 = time.perf_counter()
        cols = full if method == "cascade" else small
        g, splits, tests = v1_cmi.find_splits(base, cols, fn, MARGIN, "stable", 1)
        rows.append(dict(record, method=method, seconds=round(time.perf_counter() - t0, 3), cuts=len(splits), triples=len(tests),
                         stages=json.dumps(cascade.stages if method == "cascade" else {}), **cp.judge(g, base, truth, either)))
    print(json.dumps(dict(rows=rows), default=float))


def worker_i(name: str, cache: str) -> None:
    import cf3_planted as cp
    import v1_cmi
    from cf3_definition_check import Reference, blind_test, cut_rows
    cols0 = cp.host_codes(name, Path(cache))
    hubs = cp.choose_hubs(cols0, cp.rng_for("hubs", name))
    if not hubs:
        print(json.dumps(dict(rows=[])))
        return
    raw, truth, either, _, _ = cp.plant(cols0, hubs, ETA, (name, ETA))
    nodes = list(raw)
    base, base_seconds = cp.graph_of(nodes, raw)
    full = v1_cmi.Columns(raw)
    ref = Reference(full)
    small = small_columns(raw, name, SAMPLE) if full.n >= MIN_ROWS_TO_SAMPLE else None
    record = dict(host=name, n=full.n, columns=len(nodes), base_seconds=round(base_seconds, 3), base_edges=base.number_of_edges(), sampled=small is not None)
    cascade = Cascade(full, small)
    rows, noise, reference = [], {}, None
    for method, fn in (("mm_full", cp.tests_of(full, blind_test)["value_mm"]), ("cascade", cascade)):
        t0 = time.perf_counter()
        g, splits, tests = v1_cmi.find_splits(base, full, fn, MARGIN, "stable", 1)
        seconds = time.perf_counter() - t0
        cuts = pd.DataFrame(cut_rows(method, splits, ref, full, cp.role_a, noise)) if splits else pd.DataFrame()
        real = cuts[cuts.kind == "real-real"] if len(cuts) else cuts
        cut_set = {frozenset((t["a"], t["c"])) for t in splits}
        reference = cut_set if reference is None else reference
        rows.append(dict(record, method=method, seconds=round(seconds, 3), cuts=len(cuts), within=int(cuts.within_corrected.sum()) if len(cuts) else 0,
                         within_noise=int(cuts.within_above_noise.sum()) if len(cuts) else 0, cuts_real=len(real),
                         within_real=int(real.within_corrected.sum()) if len(real) else 0, triples=len(tests),
                         jaccard=round(len(cut_set & reference) / max(1, len(cut_set | reference)), 4),
                         stages=json.dumps(cascade.stages if method == "cascade" else {}), **cp.judge(g, base, truth, either)))
    print(json.dumps(dict(rows=rows), default=float))


def worker_iscale(size: int, cache: str) -> None:
    import cf3_planted as cp
    import v1_cmi
    from cf3_definition_check import blind_test
    host = cp.host_codes(SCALE_HOST, Path(cache))
    idx = cp.rng_for("rows", size).integers(0, len(next(iter(host.values()))), size)
    raw = {c: np.ascontiguousarray(v[idx]) for c, v in host.items()}
    base, base_seconds = cp.graph_of(list(raw), raw)
    print(json.dumps(dict(stage="graph", seconds=base_seconds, edges=base.number_of_edges())), flush=True)
    full = v1_cmi.Columns(raw)
    t0 = time.perf_counter()
    small = small_columns(raw, f"{SCALE_HOST}{size}", SAMPLE)
    cascade = Cascade(full, small)
    _, splits, tests = v1_cmi.find_splits(base, full, cascade, MARGIN, "stable", 1)
    cut_set = {frozenset((t["a"], t["c"])) for t in splits}
    print(json.dumps(dict(stage="cascade", seconds=time.perf_counter() - t0, cuts=len(splits), triples=len(tests), counts=dict(cascade.stages))), flush=True)
    if size == SCALE_ROWS[0]:
        t0 = time.perf_counter()
        _, splits, _ = v1_cmi.find_splits(base, full, cp.tests_of(full, blind_test)["value_mm"], MARGIN, "stable", 1)
        reference = {frozenset((t["a"], t["c"])) for t in splits}
        print(json.dumps(dict(stage="mm_full", seconds=time.perf_counter() - t0, cuts=len(splits),
                              jaccard=len(cut_set & reference) / max(1, len(cut_set | reference)))), flush=True)


def direct_star(host: dict, k: int, rho: float, name: str, n: int = STAR_ROWS) -> tuple:
    import cf3_keys_sampling as ks
    import cf3_planted as cp
    raw, truth, either = ks.noisy_star(host, k, 0.05, n, name)
    rng = cp.rng_for("direct", name, k, rho, n)
    table = rng.integers(0, int(raw["D2"].max()) + 1, int(raw["D1"].max()) + 1)
    swap = rng.random(n) < rho
    d2 = raw["D2"].copy()
    d2[swap] = table[raw["D1"][swap]]
    raw["D2"] = np.unique(d2, return_inverse=True)[1].astype(np.int32)
    truth.pop(frozenset(("D1", "D2")), None)
    return raw, truth, either


def worker_k(name: str, k: int, rho: float, cache: str) -> None:
    import cf3_keys_sampling as ks
    import cf3_planted as cp
    import v1_cmi
    from cf3_definition_check import Reference, blind_test
    host = cp.host_codes(name, Path(cache))
    cal, _, _ = direct_star(host, 100, rho, name, 200_000)
    cal_cols = v1_cmi.Columns(cal)
    cal_ref = Reference(cal_cols)
    t = cal_ref.triple("D1", "K", "D2")
    c0, m0 = cal_ref.noise("D1", "K", "D2", reps=SHUFFLES)
    ratio = max(0.0, t["v_cmi"] - c0) / max(1e-12, t["v_mi"] - m0)
    raw, truth, either = direct_star(host, k, rho, name)
    if ratio >= MARGIN:
        truth[frozenset(("D1", "D2"))] = "hard"
    base = nx.complete_graph(list(raw))
    full = v1_cmi.Columns(raw)
    small = small_columns(raw, name, SAMPLE)
    record = dict(star_host=name, k=k, rho=rho, n=STAR_ROWS, direct_ratio=round(ratio, 4), judged=ratio >= MARGIN, k_in_sample=small.k["K"])
    cascade = Cascade(full, small)
    fns = dict(cascade=(full, cascade), mm_20000=(small, cp.tests_of(small, blind_test)["value_mm"]), shuffle_20000=(small, ks.shuffle_test(Reference(small))),
               mm_full=(full, cp.tests_of(full, blind_test)["value_mm"]), shuffle_full=(full, ks.shuffle_test(Reference(full))))
    rows = []
    for method, (cols, fn) in fns.items():
        t0 = time.perf_counter()
        g, splits, tests = v1_cmi.find_splits(base, cols, fn, MARGIN, "stable", 1)
        rows.append(dict(record, method=method, seconds=round(time.perf_counter() - t0, 3), cuts=len(splits), triples=len(tests),
                         direct_kept=bool(g.has_edge("D1", "D2")), **cp.judge(g, base, truth, either)))
    print(json.dumps(dict(rows=rows), default=float))


def worker_l(name: str, k: int, cache: str) -> None:
    import cf3_keys_sampling as ks
    import cf3_planted as cp
    import v1_cmi
    from cf3_definition_check import Reference, blind_test

    def table(key_count: int, n: int):
        raw, truth, either = ks.noisy_star(host, key_count, 0.05, n, name)
        raw["G"] = cp.noisy_map(raw["F"], 4, 0.2, cp.rng_for("direct-g", name, key_count, n))
        for x in ("K", "D1", "D2", "D3"):
            truth[frozenset(("G", x))] = "go"
        return raw, truth, either

    host = cp.host_codes(name, Path(cache))
    cal, _, _ = table(100, 200_000)
    ref0 = Reference(v1_cmi.Columns(cal))
    t = ref0.triple("F", "K", "G")
    c0, _ = ref0.noise("F", "K", "G", reps=SHUFFLES)
    raw, truth, either = table(k, STAR_ROWS)
    cmi = max(0.0, t["v_cmi"] - c0)
    mi = cp.plug_in_mi(raw["F"], raw["G"])
    judged = cmi >= 0.3 * mi and mi > 0
    if judged:
        truth[frozenset(("F", "G"))] = "hard"
    base = nx.complete_graph(list(raw))
    full = v1_cmi.Columns(raw)
    small = small_columns(raw, name, SAMPLE)
    record = dict(star_host=name, k=k, n=STAR_ROWS, cmi_k100=round(cmi, 4), mi_table=round(mi, 4), judged=bool(judged), k_in_sample=small.k["K"])
    cascade = Cascade(full, small)
    fns = dict(cascade=(full, cascade), mm_20000=(small, cp.tests_of(small, blind_test)["value_mm"]), shuffle_20000=(small, ks.shuffle_test(Reference(small))),
               mm_full=(full, cp.tests_of(full, blind_test)["value_mm"]), shuffle_full=(full, ks.shuffle_test(Reference(full))))
    rows = []
    for method, (cols, fn) in fns.items():
        t0 = time.perf_counter()
        g, splits, tests = v1_cmi.find_splits(base, cols, fn, MARGIN, "stable", 1)
        rows.append(dict(record, method=method, seconds=round(time.perf_counter() - t0, 3), cuts=len(splits), triples=len(tests),
                         direct_kept=bool(g.has_edge("F", "G")), **cp.judge(g, base, truth, either)))
    print(json.dumps(dict(rows=rows), default=float))


def plant_two(cols: dict, name: str) -> tuple:
    """planted A, C explained only by a pair of independent host columns, and a direct control"""
    import cf3_planted as cp
    names = [c for c in cols if int(cols[c].max()) >= 2]
    b1, b2 = min(itertools.combinations(names, 2), key=lambda p: cp.plug_in_mi(cols[p[0]], cols[p[1]]))
    rng = cp.rng_for("two", name)
    pair = np.unique(cols[b1].astype(np.int64) * (int(cols[b2].max()) + 1) + cols[b2], return_inverse=True)[1].astype(np.int32)
    out = dict(cols)
    out["two_A"] = cp.noisy_map(pair, 4, ETA, rng)
    out["two_C"] = cp.noisy_map(pair, 4, ETA, rng)
    out["two_A2"] = cp.noisy_map(pair, 4, 0.5, rng)
    d2 = cp.noisy_map(out["two_A2"], 4, 0.0, rng)
    u = rng.random(len(d2)) < 0.2
    d2 = d2.copy()
    d2[u] = rng.integers(0, 4, int(u.sum()))
    out["two_D2"] = np.unique(d2, return_inverse=True)[1].astype(np.int32)
    truth = {frozenset(("two_A", "two_C")): "go"}
    for edge in (("two_A", b1), ("two_A", b2), ("two_C", b1), ("two_C", b2)):
        truth[frozenset(edge)] = "stay"
    pair_d = out["two_D2"]
    excluded = 0
    if cp.plug_in_cmi(out["two_A2"], pair_d, pair) >= 0.5 * cp.plug_in_mi(out["two_A2"], pair_d):
        truth[frozenset(("two_A2", "two_D2"))] = "stay"
    else:
        excluded = 1
    return out, truth, b1, b2, excluded


def worker_j(name: str, cache: str) -> None:
    import cf3_planted as cp
    import v1_cmi
    from cf3_definition_check import Reference, blind_test, cut_rows
    cols0 = cp.host_codes(name, Path(cache))
    raw, truth, b1, b2, excluded = plant_two(cols0, name)
    nodes = list(raw)
    base, base_seconds = cp.graph_of(nodes, raw)
    full = v1_cmi.Columns(raw)
    ref = Reference(full)
    small = small_columns(raw, name, SAMPLE) if full.n >= MIN_ROWS_TO_SAMPLE else None
    record = dict(host=name, n=full.n, columns=len(nodes), b1=b1, b2=b2, direct_excluded=excluded, base_seconds=round(base_seconds, 3),
                  base_edges=base.number_of_edges(), base_has_ac=base.has_edge("two_A", "two_C"))
    rows, noise = [], {}
    mm = cp.tests_of(full, blind_test)["value_mm"]
    for method, make in (("pair", lambda: "exact"), ("mm_full", lambda: mm), ("cascade", lambda: Cascade(full, small))):
        for level in (1, 2):
            fn = make()
            t0 = time.perf_counter()
            g, splits, tests = v1_cmi.find_splits(base, full, fn, MARGIN, "stable", level)
            seconds = time.perf_counter() - t0
            added = [t for t in splits if t["level"] == 2]
            cuts = pd.DataFrame(cut_rows(f"{method}{level}", added, ref, full, cp.role_a, noise)) if added else pd.DataFrame()
            real = cuts[cuts.kind == "real-real"] if len(cuts) else cuts
            rows.append(dict(record, method=method, level=level, seconds=round(seconds, 3), triples=len(tests), cuts=len(splits), cuts_level2=len(added),
                             within2=int(cuts.within_corrected.sum()) if len(cuts) else 0, cuts2_real=len(real),
                             within2_real=int(real.within_corrected.sum()) if len(real) else 0,
                             stages=json.dumps(fn.stages if isinstance(fn, Cascade) else {}), **cp.judge(g, base, truth, [])))
    print(json.dumps(dict(rows=rows), default=float))


def call(args: list, timeout: int, env: dict) -> tuple:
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
    parser.add_argument("--parts", nargs="*", default=["H", "I", "J"])
    parser.add_argument("--hosts", nargs="*")
    parser.add_argument("--keys", nargs="*", type=int, default=KEYS)
    parser.add_argument("--noises", nargs="*", type=float, default=NOISES)
    parser.add_argument("--sizes", nargs="*", type=int, default=SCALE_ROWS)
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "diada_mn_cache"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--worker", nargs="*")
    args = parser.parse_args()
    if args.worker:
        w = args.worker
        if w[0] == "H":
            worker_h(w[1], int(w[2]), float(w[3]), w[4])
        elif w[0] == "I":
            worker_i(w[1], w[2])
        elif w[0] == "K":
            worker_k(w[1], int(w[2]), float(w[3]), w[4])
        elif w[0] == "L":
            worker_l(w[1], int(w[2]), w[3])
        elif w[0] == "Iscale":
            worker_iscale(int(w[1]), w[2])
        else:
            worker_j(w[1], w[2])
        return
    bench = yaml.safe_load(open(ROOT / "benchmarks.yaml"))
    sizes = {n: os.path.getsize(ROOT / "data" / "base_datasets" / f"{n}.csv") for n in bench}
    hosts = sorted([n for n in bench if n != "superconductivity"], key=sizes.get)
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if "L" in args.parts:
        rows = []
        for k in [100_000, 10_000, 1_000_000, 1_000]:
            start = time.perf_counter()
            status = "ok"
            for name in (args.hosts or STAR_HOSTS):
                st, text = call(["--worker", "L", name, str(k), str(cache)], TABLE_TIMEOUT, env)
                if st == "ok":
                    rows += json.loads(text.strip().splitlines()[-1])["rows"]
                else:
                    status = f"{name}: {st}"
                    rows.append(dict(star_host=name, k=k, method="-", status=st))
                save(rows, out / "partL.csv")
            print(f"L k={k}: {status} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "K" in args.parts:
        rows = []
        for k in [100_000, 10_000, 1_000_000, 1_000]:
            start = time.perf_counter()
            status = "ok"
            for name in (args.hosts or STAR_HOSTS):
                for rho in (0.5, 0.2):
                    st, text = call(["--worker", "K", name, str(k), str(rho), str(cache)], TABLE_TIMEOUT, env)
                    if st == "ok":
                        rows += json.loads(text.strip().splitlines()[-1])["rows"]
                    else:
                        status = f"{name} rho={rho}: {st}"
                        rows.append(dict(star_host=name, k=k, rho=rho, method="-", status=st))
                    save(rows, out / "partK.csv")
            print(f"K k={k}: {status} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "H" in args.parts:
        rows = []
        for k in args.keys:
            start = time.perf_counter()
            status = "ok"
            for name in (args.hosts or STAR_HOSTS):
                for nu in args.noises:
                    st, text = call(["--worker", "H", name, str(k), str(nu), str(cache)], TABLE_TIMEOUT, env)
                    if st == "ok":
                        rows += json.loads(text.strip().splitlines()[-1])["rows"]
                    else:
                        status = f"{name} nu={nu}: {st}"
                        rows.append(dict(star_host=name, k=k, nu=nu, method="-", status=st))
                    save(rows, out / "partH.csv")
            print(f"H k={k}: {status} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "I" in args.parts:
        rows = []
        for name in (args.hosts or hosts):
            start = time.perf_counter()
            st, text = call(["--worker", "I", name, str(cache)], TABLE_TIMEOUT, env)
            rows += json.loads(text.strip().splitlines()[-1])["rows"] if st == "ok" else [dict(host=name, method="-", status=st)]
            save(rows, out / "partI.csv")
            print(f"I {name}: {st} ({time.perf_counter() - start:.0f} s)", flush=True)
        rows = []
        for size in args.sizes:
            start = time.perf_counter()
            st, text = call(["--worker", "Iscale", str(size), str(cache)], SCALE_TIMEOUT, env)
            row = dict(rows=size, status=st)
            for line in (text or "").strip().splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                row.update({f"{d['stage']}_{k}": v for k, v in d.items() if k != "stage"})
            rows.append(row)
            save(rows, out / "partIscale.csv")
            print(f"Iscale rows={size}: {st} ({time.perf_counter() - start:.0f} s)", flush=True)
    if "J" in args.parts:
        rows = []
        for name in (args.hosts or LEVEL2_HOSTS):
            start = time.perf_counter()
            st, text = call(["--worker", "J", name, str(cache)], TABLE_TIMEOUT, env)
            rows += json.loads(text.strip().splitlines()[-1])["rows"] if st == "ok" else [dict(host=name, method="-", status=st)]
            save(rows, out / "partJ.csv")
            print(f"J {name}: {st} ({time.perf_counter() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
