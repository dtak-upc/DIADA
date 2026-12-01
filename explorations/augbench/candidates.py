"""
Candidate joins from two other generic (target-agnostic) discoveries, in the format of FREYJA's
_freyja_candidates.json, for the target-guided resolution (guided_joins.py --source). Run in the augbench image.

  lsh        the LSH Ensemble index the LSH-based systems use (ARDA, AutoFeat, Kitana, METAM;
             baselines.discovery.aurum_join_discovery.AurumJoinDiscovery.find_joinable_tables): MinHash query at
             min_containment 0.1, then exact containment |Q & X| / |Q| on the candidates' values (stripped
             strings); ranked by containment
  mkoverlap  Matryoshka's key-overlap seeker (matryoshka.index._seek_key_overlaps): COUNT(DISTINCT key) of the query
             values among each (table, key column) of its PostgreSQL index (ab_<lake>_matryoshka_fs_index, keys
             normalized with process_key); score = overlap / |Q| (its joinability); its index's key columns
             only (its own choice of key columns, _identify_key_columns), mapped back to column names by value

Queried columns, as for FREYJA: the query key (raw values) and every non-float column of every lake table; the top
CAND_K = 50 candidates per column, other tables only. Writes /res/<lake>/_<source>_candidates.json with
profile_s (the index's build time, recorded when it was built), online_s (the queries), candidates, unique.

Run with:  python candidates.py --source lsh mkoverlap --lakes credit steel ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import LAKES, LSH, Q, RES, specs  # noqa: E402

CAND_K, MIN_CONTAINMENT = 50, 0.1
SPECS = specs()


def lake_tables(lake: str) -> dict:
    s = SPECS[lake]
    tabs = {f.stem: pd.read_csv(f, low_memory=False) for f in sorted((LAKES / lake).glob("*.csv"))}
    raw = pd.read_csv(Q / lake / f"raw_{s['query_table']}", usecols=[s["key"]])
    return {f"query_{lake}": raw, **tabs}


def query_columns(tabs: dict):
    for t, d in tabs.items():
        for c in d.columns:
            if not pd.api.types.is_float_dtype(d[c]):
                yield t, c


def lsh_candidates(lake: str, tabs: dict) -> tuple[dict, float]:
    from baselines.discovery.aurum_join_discovery import AurumJoinDiscovery
    ajd = AurumJoinDiscovery(index_dir=str(LSH / lake))
    sets = {}  # (table, column) -> its values as the index's exact step reads them (stripped strings)

    def values(t, c):
        if (t, c) not in sets:
            v = tabs[t][c].dropna().astype(str).str.strip()
            sets[(t, c)] = set(v[v != ""])
        return sets[(t, c)]
    out, sec = {}, 0.0
    for t, c in query_columns(tabs):
        t0 = time.perf_counter()
        q = values(t, c)
        res = []
        if q:
            mh = ajd._LSHMinHash(num_perm=ajd.num_perm, seed=ajd.seed)
            mh.update_batch(list(q))
            eff = max(1, int(round(len(q) * MIN_CONTAINMENT / max(ajd.threshold, 1e-6))))
            for key in ajd.lsh_ensemble.query(mh, eff):
                info = ajd.column_map.get(key)
                if info is None:
                    continue
                T, col = Path(info["file_path"]).stem, info["column_name"]
                if T == t or T not in tabs or col not in tabs[T].columns:
                    continue
                cont = len(q & values(T, col)) / len(q)
                if cont >= MIN_CONTAINMENT:
                    res.append([T, col, cont])
        res = sorted({(a, b): x for a, b, x in res}.items(), key=lambda kv: -kv[1])[:CAND_K]
        out[f"{t}\t{c}"] = [[a, b, x] for (a, b), x in res]
        sec += time.perf_counter() - t0
    return out, sec


def mkoverlap_candidates(lake: str, tabs: dict) -> tuple[dict, float]:
    import psycopg
    from matryoshka.utils.common import process_key
    fs = f"ab_{lake}_matryoshka_fs_index"
    norm = {}

    def nvalues(t, c):
        if (t, c) not in norm:
            norm[(t, c)] = set(tabs[t][c].dropna().map(lambda v: str(process_key(v))))
        return norm[(t, c)]
    with psycopg.connect(os.environ["MATRYOSHKA_DSN"]) as conn, conn.cursor() as cur:
        # its key columns: (table_index, key_col_index) -> (table, column), by their values
        cur.execute(f"SELECT DISTINCT table_index, table_name FROM {fs}")
        names = {ti: Path(n).stem for ti, n in cur.fetchall()}
        cur.execute(f"SELECT table_index, key_col_index, array_agg(DISTINCT key) FROM {fs} GROUP BY 1, 2")
        colmap = {}
        for ti, kci, keys in cur.fetchall():
            T = names.get(ti)
            if T not in tabs:
                continue
            ks = set(keys)
            best = max(tabs[T].columns, key=lambda c: (len(ks & nvalues(T, c)) / max(len(ks), 1),
                                                       -abs(len(nvalues(T, c)) - len(ks))))
            colmap[(ti, kci)] = (T, best)
        out, sec = {}, 0.0
        for t, c in query_columns(tabs):
            t0 = time.perf_counter()
            q = sorted(nvalues(t, c))
            res = []
            if q:
                cur.execute(f"SELECT table_index, key_col_index, COUNT(DISTINCT key) AS overlap FROM {fs} "
                            "WHERE key = ANY(%s::text[]) GROUP BY table_index, key_col_index "
                            "ORDER BY overlap DESC LIMIT %s", [q, 4 * CAND_K])
                for ti, kci, ov in cur.fetchall():
                    T, col = colmap.get((ti, kci), (None, None))
                    if T is None or T == t:
                        continue
                    res.append([T, col, ov / len(q)])
            out[f"{t}\t{c}"] = res[:CAND_K]
            sec += time.perf_counter() - t0
    return out, sec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", nargs="+", choices=["lsh", "mkoverlap"], required=True)
    ap.add_argument("--lakes", nargs="+", required=True)
    a = ap.parse_args()
    for lake in a.lakes:
        tabs = lake_tables(lake)
        unique = {f"{t}\t{c}": bool(d[c].dropna().is_unique) for t, d in tabs.items() for c in d.columns}
        for src in a.source:
            if src == "lsh":
                cands, sec = lsh_candidates(lake, tabs)
                prof = json.loads((RES / lake / "_lsh.json").read_text())["index_s"]
            else:
                cands, sec = mkoverlap_candidates(lake, tabs)
                prof = json.loads((RES / lake / "_index_matryoshka.json").read_text())["offline_s"]
            (RES / lake / f"_{src}_candidates.json").write_text(json.dumps(dict(
                profile_s=prof, online_s=sec, queries=len(cands), top_k=CAND_K, candidates=cands, unique=unique)))
            n = sum(len(v) for v in cands.values())
            print(f"[{lake}] {src}: {len(cands)} queries, {n} candidates, {sec:.1f} s", flush=True)


if __name__ == "__main__":
    main()
