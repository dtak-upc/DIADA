"""
V1-V3 against exact functional dependencies: the HPI/Metanome FD discovery datasets
(data/benchmarks/fd_metanome/*.csv, https://hpi.de/naumann/projects/repeatability/data-profiling/fds.html).

The truth: if B -> C holds exactly (each value of B has one value of C), then given B, C is fixed,
so A and C are independent given B for ANY A: B explains A-C. So every test "does B explain
A-C?" (V2, triangles) or "are A and C unrelated given B?" (V3, open paths) with B -> A or B -> C
must answer yes. Only unary FDs (one column on the left) are needed, since the tests condition on
one column. They are computed on the values DIADA sees: after _label_columns (10 buckets), with
missing values ("?") as one more value.

Not every "yes" has an FD behind it, so only these positives are checked (no false-positive rate).
A column with all values distinct (a key) determines everything but no two rows share its value,
so no pair can be used to test it; such tests are reported apart.

Unary FDs that survive bucketing are found almost only in the wide tables (ncvoter, plista,
flight, uniprot); the narrow classic tables (iris, abalone, letter, ...) have none: their FDs need
several columns on the left.

Per dataset: V1 (seed 42), then V2/V3 fixed (explorations/v3_split.py) and sequential with the
give-up rule (explorations/sequential_split.py) on V1's graph.

Run with:  python explorations/ground_truth_fd.py [--datasets iris abalone ...]
Writes results/ground_truth/fd/{fds.csv, tests.csv, summary.csv}
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from diada import paths
from diada.core.dataset_builder import build_soundness_graph
from diada.core.diada_tool import _label_columns

sys.path.insert(0, str(Path(__file__).parent))
import sequential_split  # noqa: E402
import v2_exact  # noqa: E402
import v3_split  # noqa: E402
from v1_two_sided import run  # noqa: E402

SOURCE = paths.DATA_DIR / "benchmarks" / "fd_metanome"
OUT = paths.RESULTS_DIR / "ground_truth" / "fd"
DATASETS = ["iris", "balance-scale", "chess", "abalone", "nursery", "breast-cancer-wisconsin", "bridges", "echocardiogram",
            "adult", "letter", "ncvoter_1001r_19c", "hepatitis", "horse", "plista_1k", "flight_1k", "uniprot_1001r_223c"]


HEADER = {"ncvoter_1001r_19c", "flight_1k", "uniprot_1001r_223c"}  # the files whose first line names the columns


def load(name: str) -> pd.DataFrame:
    """the table with columns c000, c001, ...; the original names (if any) in df.attrs["names"]"""
    path = SOURCE / f"{name}.csv"
    first = path.open(encoding="utf-8", errors="replace").readline()
    df = pd.read_csv(path, sep=";" if first.count(";") > first.count(",") else ",", header=0 if name in HEADER else None,
                     na_values=["?"], encoding="utf-8", encoding_errors="replace", low_memory=False)
    df = df.dropna(axis=1, how="all")  # a trailing separator gives an empty last column
    names = [str(c) for c in df.columns] if name in HEADER else [f"c{i:03d}" for i in range(df.shape[1])]
    df.columns = [f"c{i:03d}" for i in range(df.shape[1])]
    df.attrs["names"] = dict(zip(df.columns, names))
    return df


def unary_fds(seen: pd.DataFrame) -> set:
    """(B, C) with B -> C exactly, C not constant, on the values as strings"""
    out = set()
    for c in seen.columns:
        if seen[c].nunique() <= 1:
            continue
        for b in seen.columns:
            if b != c and seen.groupby(b)[c].nunique().max() == 1:
                out.add((b, c))
    return out


def evaluate(name: str, methods=("fixed", "sequential")) -> tuple:
    df = load(name)
    seen = _label_columns(df.copy(), 10).astype(str)
    seen.columns = df.columns
    fds = unary_fds(seen)
    distinct = seen.nunique()
    key = {c for c in seen.columns if distinct[c] == len(seen)}
    out = dict(dataset=name, rows=len(df), cols=df.shape[1], unary_fds=len(fds),
               fds_from_keys=sum(b in key for b, _ in fds), keys=len(key))
    r = run(df, two_sided=True, seed=42)
    g = build_soundness_graph(r["soundness"], threshold=4)
    edges = {frozenset(e) for e in g.edges}
    useful = {(b, c) for b, c in fds if b not in key}
    out["V1 edges"] = len(edges)
    out["non-key FDs found as an edge %"] = round(100 * sum(frozenset(f) in edges for f in useful) / max(1, len(useful)), 1)
    out["V1 seconds"] = round(r["seconds"], 2)
    rows = []
    for method in methods:
        start = time.perf_counter()
        if method == "fixed":
            v = v3_split.run_v2_v3(r["lima"], g)
        elif method == "exact":
            v = v2_exact.run_v2_v3(r["lima"], g)
        else:
            v = sequential_split.run_v2_v3(r["lima"], g, give_up=True)
        out[f"{method} seconds"] = round(time.perf_counter() - start, 2)
        for t in v["v3"]["tests"] + v["v3"]["open_tests"]:
            a, b, c = t["a"], t["b"], t["c"]
            kind = "triangle" if "explained" in t else "open"
            small = t["explained"] if kind == "triangle" else t["unrelated"]
            rows.append(dict(dataset=name, method=method, kind=kind, a=a, b=b, c=c,
                             decision=t.get("decision") or ("small" if small else "keep"), pairs=t.get("pairs", 1 << 20),
                             share_upper=t["share_upper"], fd_b_to_a=(b, a) in fds, fd_b_to_c=(b, c) in fds,
                             b_values=int(distinct[b]), b_is_key=b in key))
    tests = pd.DataFrame(rows)
    if len(tests):
        tests["fd_truth"] = tests.fd_b_to_a | tests.fd_b_to_c
        for method in methods:
            m = tests[(tests.method == method) & tests.fd_truth & ~tests.b_is_key]
            out[f"{method} tests"] = int((tests.method == method).sum())
            out[f"{method} FD tests"] = len(m)
            for d in ("small", "keep", "large", "unsure"):
                if (m.decision == d).any():
                    out[f"{method} FD tests {d}"] = int((m.decision == d).sum())
    names = df.attrs["names"]
    if len(tests):
        for col in ("a", "b", "c"):
            tests[f"{col}_name"] = tests[col].map(names)
    fd_table = pd.DataFrame([dict(dataset=name, b=b, c=c, b_name=names[b], c_name=names[c], b_values=int(distinct[b]), b_is_key=b in key,
                                  edge=frozenset((b, c)) in edges) for b, c in sorted(fds)])
    return fd_table, tests, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--methods", nargs="*", default=["fixed", "sequential"], help="fixed, sequential, exact (full counts)")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fds, tests, summary = [], [], []
    for name in args.datasets:
        start = time.perf_counter()
        f, t, s = evaluate(name, methods=args.methods)
        fds.append(f)
        tests.append(t)
        summary.append(s)
        pd.concat(fds).to_csv(out / "fds.csv", index=False)
        pd.concat(tests).to_csv(out / "tests.csv", index=False)
        pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
        print(f"{name}: done in {time.perf_counter() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
