"""
Step 3 (serve): for each test target and discovery variant, every lake column linked to the target in the merged graph,
brought to the rows of the target's table.

    python serve.py <lake dir> <step1 dir> <variant> ...

  targets    10 of the 256, in e2.py's seeded draw order (tables of at most 20,000 rows), skipping tables under 300 rows
             and targets repeated from a copy of the same table (t190 = t143)
  columns    a link found in the target's own wide table: the column as joined there. A link found only in the wide
             table of another base U (the target's table was joined to U): U's wide column, reduced to one row per value
             of U's join column, joined back. Several wide tables: the target's own first, then the strongest link
  left out   the target table's other columns (the query table keeps only its categorical features, as in the paper),
             and any column that could only arrive through a join that reveals the answer: on the target itself, on a
             column the query table does not have (its numeric features are hidden in the paper's setup), or, in
             another base, on a copy of the target (|correlation| > 0.99 once on the target's rows)
Writes serve_clean/<variant>__<target table>.parquet (row-aligned with the table, categories as ordered codes) and
serve_clean/<variant>.csv (columns linked, served, left out, where they came from). serve/ holds the first run, which
only excluded joins on the target itself.
"""
import json, os, random, sys, time, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from information import Table

KEY = "DBN"
MIN_ROWS, N, OUT = 300, int(os.environ.get("N_TARGETS", 10)), "serve_clean"  # N_TARGETS: more targets, same order (the first 10 stay)


def test_targets(lake):
    meta = json.loads((lake.parent / "meta.json").read_text()); d = {m["id"]: m for m in meta}; out, seen = [], set()
    pool = [i for i in sorted(d) if d[i]["query"] and d[i]["rows"] <= 20_000]
    for t in random.Random(0).sample(pool, len(pool)):
        k = (d[t]["target"], d[t]["rows"], d[t]["keys"])
        if d[t]["rows"] >= MIN_ROWS and k not in seen: out.append(t); seen.add(k)
        if len(out) == N: return out, d
    return out, d


def save(frame, meta, path, rec, table):
    """resumable: the target's columns, then its strengths, then its line in the summary; a crash leaves no half file"""
    tmp = path.with_suffix(".tmp"); frame.to_parquet(tmp, index=False); os.replace(tmp, path)
    j = path.with_suffix(".json"); tmp = j.with_suffix(".jtmp"); json.dump(meta, open(tmp, "w")); os.replace(tmp, j)
    old = pd.read_csv(table) if table.exists() else pd.DataFrame(); new = pd.concat([old[old.table != rec["table"]] if len(old) else old, pd.DataFrame([rec])])
    tmp = table.with_suffix(".ctmp"); new.to_csv(tmp, index=False); os.replace(tmp, table)


def done(path, table, t):
    return path.with_suffix(".json").exists() and table.exists() and t in set(pd.read_csv(table).table)


def raw(lake, t, memo={}):
    if t not in memo: memo[t] = pd.read_csv(lake / f"{t}.csv", low_memory=False)
    return memo[t]


def reduce(x, num, g, m):
    """x per value of g (0..m-1; -1 = none): mean or most frequent"""
    if num:
        o = (g >= 0) & np.isfinite(x)
        with np.errstate(all="ignore"): return np.bincount(g[o], x[o].astype(float), m) / np.bincount(g[o], minlength=m)
    o = (g >= 0) & (x >= 0); y = np.full(m, -1, np.int64)
    if not o.any(): return y
    q = int(x.max()) + 1; w, n = np.unique(g[o].astype(np.int64) * q + x[o], return_counts=True)
    w = w[np.lexsort((-n, w // q))]; k, f = np.unique(w // q, return_index=True); y[k] = w[f] % q; return y


def main():
    lake, d = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); (d / OUT).mkdir(exist_ok=True); targets, meta = test_targets(lake); print(targets)
    for var in sys.argv[3:]:
        j = pd.read_csv(d / f"joins_{var.removesuffix('_base')}.csv", dtype={"base_column": str, "added_column": str}); j = j[j.chosen]
        J = {(a, b): (x, y) for a, b, x, y in zip(j.base, j.added, j.base_column, j.added_column)}
        need = {}
        for (a, b), (x, y) in J.items(): need.setdefault(a, set()).add(x); need.setdefault(b, set()).add(y)
        info = json.load(open(d / f"nodes_{var}.json")); nodes = info["nodes"]; L = pd.read_parquet(d / f"links_{var}.parquet"); cache = {}; rec = []
        def tab(t):
            if t not in cache: cache[t] = Table(lake / f"{t}.csv", need.get(t, set()))
            return cache[t]
        for t in targets:
            if done(d / OUT / f"{var}__{t}.parquet", d / OUT / f"{var}.csv", t): continue
            t0 = time.perf_counter(); y = meta[t]["target"]; l = L[L.target == t].copy(); l["own"] = l.base == t
            l["t2"] = [nodes[i][0] for i in l.node]; linked = l[l.t2 != t].node.nunique(); l = l[l.t2 != t]
            # the column of t the link would be joined on
            l["on"] = [J[(t, o)][0] if b == t else J[(b, t)][1] for b, o in zip(l.base, l.t2)]
            T = tab(t); yv = pd.to_numeric(raw(lake, t)[y], errors="coerce").to_numpy(float)
            hidden = {c for c in T.cols if c != KEY and (pd.api.types.is_numeric_dtype(raw(lake, t)[c]) or c not in meta[t]["features"])} | {y}
            seen = {}
            def copy_of_target(b, o):  # many tables join b on the same column: check each column once
                if b in (t, o): return False
                k = (b, J[(b, o)][0])
                if k not in seen: seen[k] = is_copy(*k)
                return seen[k]
            def is_copy(b, c):  # column c of base b, on the rows of t
                B = tab(b); v = pd.to_numeric(raw(lake, b)[c], errors="coerce").to_numpy(float)
                if np.isfinite(v).sum() < 10: return False
                bc, tc = J[(b, t)]; gk, u = B.key[bc]; gt, ut = T.key[tc]; r = reduce(v, True, gk, len(u)); p = np.append(u.get_indexer(ut), -1)[gt]
                x = np.where(p >= 0, r[p], np.nan); k = np.isfinite(x) & np.isfinite(yv)
                return k.sum() > 10 and x[k].std() > 0 and yv[k].std() > 0 and abs(np.corrcoef(x[k], yv[k])[0, 1]) > 0.99
            copies = {p for p in set(zip(l.base, l.t2)) if copy_of_target(*p)}; via_copy = np.array([p in copies for p in zip(l.base, l.t2)], bool)
            via_hidden = l.on.isin(hidden).to_numpy()
            good = l[~via_hidden & ~via_copy].sort_values(["own", "mi"], ascending=False).drop_duplicates("node"); out = {}; mi = {}
            for (b, o), g in good.groupby(["base", "t2"]):
                B, A = tab(b), tab(o)
                def at_base(i):  # column i of table o on the rows of base b
                    if o == b: return B.v[i], B.num[i]
                    bc, ac = J[(b, o)]; gk, u = B.key[bc]; keep, vals = A.per_key(ac); v = vals[keep.index(i)]
                    pos = np.append(A.key[ac][1].get_indexer(u), -1)[gk]
                    return np.where(pos >= 0, v[pos], np.nan if A.num[i] else -1), A.num[i]
                for n, m in zip(g.node, g.mi):
                    c = nodes[n][1]; x, num = at_base(A.cols.index(c))
                    if b != t:
                        bc, tc = J[(b, t)]; gk, u = B.key[bc]; r = reduce(x if num else x.astype(np.int64), num, gk, len(u)); Q = tab(t); gt, ut = Q.key[tc]
                        pos = np.append(u.get_indexer(ut), -1)[gt]; x = np.where(pos >= 0, r[pos], np.nan if num else -1)
                    x = np.asarray(x, float); x = np.where(x < 0, np.nan, x) if not num else x
                    if np.isfinite(x).sum() and np.nanstd(x) > 0: out[f"{o}__{c}"] = x.astype(np.float32); mi[f"{o}__{c}"] = float(m)
            f = pd.DataFrame(out)
            rec.append(dict(variant=var, table=t, target=y, rows=meta[t]["rows"], linked=linked, served=f.shape[1], own_wide=int(good.own.sum()), other_wide=int((~good.own).sum()),
                            left_out=linked - len(good), via_hidden=int(l[via_hidden].node.nunique()), via_copy=int(l[via_copy].node.nunique()), tables=good.t2.nunique(), seconds=time.perf_counter() - t0)); print(rec[-1], flush=True)
            save(f, mi, d / OUT / f"{var}__{t}.parquet", rec[-1], d / OUT / f"{var}.csv")
            if len(cache) > 320: cache.clear()
            for T in cache.values(): T.agg.clear()


if __name__ == "__main__":
    main()
