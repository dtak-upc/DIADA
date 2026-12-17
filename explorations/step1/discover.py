"""
Step 1 (relate data): join discovery over a whole lake, every table as a base. Two traversals x three scorers.

    python discover.py <lake dir of csv> <out dir> <containment|freyja|warpgate> [profiles or embeddings dir] [key,all]

  traversal
    all   every column against every column of every other table
    key   Sergi's two phases. Phase 1: column pairs where at least one side is a key column. Phase 2: the tables left
          without any join (no score >= MIN in either direction) compare their non-key columns with the non-key columns
          of every other table.
            candidate column   no decimals, booleans, arrays or long text (more than MAX_WORDS words on average)
            key column         a candidate column with distinct / rows >= 0.95 and at most 5% missing
    A pair of columns is visited once; the visit gives both directions, A -> B and B -> A
  scorer (score(a -> b): a is the base table's column, b the added table's)
    containment   share of a's distinct values found in b; minimum 0.5
    warpgate      cosine of the column embeddings; minimum 0.7 (the paper's)
    freyja        FREYJA's model on the two profiles, raw output; minimum 0.002 (chosen on FREYJA's own benchmarks)
  selection   per base table, the best column pair with each other table (ties: most shared values for containment, then
              column order), score >= MIN; tables sorted by score and cut at the elbow
Single-threaded. Writes joins_<scorer>_<traversal>.csv (every table above the minimum; chosen = kept by the elbow) and
times_discovery_<scorer>.json (seconds per stage, column comparisons).
"""
import json, sys, time, pathlib, warnings
import numpy as np, pandas as pd
from scipy import sparse
warnings.filterwarnings("ignore")

MIN = {"containment": 0.5, "freyja": 0.002, "warpgate": 0.7}
UNIQUE, NULLS, MAX_WORDS = 0.95, 0.05, 5
FREYJA = r"C:/Projects/DIADA_external/FREYJA"


def norm(s):
    """values as joined: trimmed, upper case, 5.0 = 5"""
    return s.dropna().astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)


def elbow(y):
    """candidates up to the point furthest from the chord of the descending curve (e2.elbow)"""
    n = len(y)
    if n <= 2 or y[0] == y[-1]:
        return n
    y = np.asarray(y, float)
    return int(np.argmax(np.abs((y - y[-1]) / (y[0] - y[-1]) - (1 - np.linspace(0, 1, n))))) + 1


class Lake:
    def __init__(self, path):
        self.files = sorted(pathlib.Path(path).glob("*.csv")); self.tab = [f.stem for f in self.files]
        t0 = time.perf_counter()
        self.df = [pd.read_csv(f, low_memory=False) for f in self.files]
        self.read_s = time.perf_counter() - t0
        rows = [(i, c, len(d)) for i, d in enumerate(self.df) for c in d.columns if d[c].notna().any()]
        self.c = pd.DataFrame(rows, columns=["t", "col", "rows"])
        self.t = self.c.t.values
        self.start = np.searchsorted(self.t, np.arange(len(self.tab) + 1))

    def distinct(self):
        t0 = time.perf_counter()
        self.sets = [norm(self.df[t][c]).unique() for t, c in zip(self.c.t, self.c.col)]
        self.size = np.array([max(len(s), 1) for s in self.sets])
        return time.perf_counter() - t0

    def light_stats(self):
        """key and candidate flags from the data: distinct values (already there), missing values, words, type"""
        t0 = time.perf_counter(); out = []
        for k, (t, c, n) in enumerate(zip(self.c.t, self.c.col, self.c.rows)):
            s = self.df[t][c]; num = pd.api.types.is_numeric_dtype(s) and s.dtype != bool
            if s.dtype == bool:
                ok = False
            elif num:
                v = s.dropna().to_numpy(float); ok = bool(np.all(v % 1 == 0))
            else:
                u = self.sets[k]; w = np.mean([x.count(" ") + 1 for x in u]); arr = np.mean([x[:1] in "[{" for x in u])
                ok = w <= MAX_WORDS and arr < 0.5
            out.append((ok, ok and len(self.sets[k]) / n >= UNIQUE and s.isna().mean() <= NULLS))
        self.ok, self.key = (np.array(x) for x in zip(*out))
        return time.perf_counter() - t0


class Containment:
    def __init__(self, lake):
        t0 = time.perf_counter(); voc = {}
        r = np.repeat(np.arange(len(lake.sets)), [len(s) for s in lake.sets])
        q = np.fromiter((voc.setdefault(w, len(voc)) for s in lake.sets for w in s), np.int64, len(r))
        self.B = sparse.csr_matrix((np.ones(len(r), np.float32), (r, q)), shape=(len(lake.sets), len(voc)))
        self.n = lake.size.astype(float); self.setup_s = time.perf_counter() - t0

    def block(self, r, c):
        if not hasattr(self, "_c") or len(self._c) != len(c) or not np.array_equal(self._c, c):
            self._c, self._T = c, self.B[c].T.tocsc()
        I = np.asarray((self.B[r] @ self._T).todense(), float)
        return I / self.n[r][:, None], I / self.n[c][None, :], I


class Freyja:
    def __init__(self, lake, profiles):
        sys.path.insert(0, FREYJA)
        import joblib, Levenshtein
        from app.core.profiling.metrics import MetricProperties
        self.lev = Levenshtein.distance
        t0 = time.perf_counter(); pat = MetricProperties().distance_patterns
        self.model = joblib.load(FREYJA + "/app/core/model/gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl")
        self.feats = list(self.model.feature_names_in_)
        p = pd.read_pickle(pathlib.Path(profiles) / "p_normalized.pkl").reset_index(drop=True)
        n_ = lambda s: "".join(x for x in str(s).lower() if x.isalnum())
        ix = {}
        for i, (a, b) in enumerate(zip(p.dataset_name, p.attribute_name)):
            ix.setdefault((str(a).removesuffix(".csv"), n_(b)), []).append(i)
        take = []
        for t, c in zip(lake.c.t, lake.c.col):
            v = ix.get((lake.tab[t], n_(c)), []); take.append(v.pop(0) if len(v) > 1 else v[0] if v else -1)
        take = np.array(take); self.have = take >= 0; p = p.iloc[np.maximum(take, 0)].reset_index(drop=True)
        self.num = [f for f in self.feats if pat.get(f) == "substraction"]
        self.X = np.nan_to_num(p[self.num].astype(float).values)
        sets = p.freq_word_containment.tolist(); voc = {}
        r = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
        q = np.array([voc.setdefault(w, len(voc)) for s in sets for w in s])
        self.W = sparse.csr_matrix((np.ones(len(r), np.float32), (r, q)), shape=(len(sets), max(len(voc), 1)))
        self.nw = np.maximum([len(s) for s in sets], 1).astype(float)
        self.txt = {"name_dist": p.attribute_name.fillna("").astype(str).values, "first_word": p.first_word.fillna("").astype(str).values}
        self.code = {}; self.cache = {}
        for k, v in self.txt.items():
            u, inv = np.unique(v, return_inverse=True); self.code[k] = (u, inv); self.cache[k] = np.full((len(u), len(u)), -1, np.int16)
        self.setup_s = time.perf_counter() - t0

    def names(self, k, r, c):
        u, inv = self.code[k]; M = self.cache[k]; a, b = np.unique(inv[r]), np.unique(inv[c])
        for x in a:
            for y in b[M[x, b] < 0]:
                M[x, y] = M[y, x] = self.lev(u[x], u[y])
        return M[inv[r]][:, inv[c]]

    def block(self, r, c):
        m = len(r) * len(c); Z = np.empty((m, len(self.feats)), np.float32); I = np.asarray((self.W[r] @ self.W[c].T).todense(), float)
        sub = [k for k, f in enumerate(self.feats) if f in self.num]
        for k in sub:
            x = self.X[:, self.num.index(self.feats[k])]; Z[:, k] = (x[r][:, None] - x[c][None, :]).ravel()
        for k, f in enumerate(self.feats):
            if f in self.txt: Z[:, k] = self.names(f, r, c).ravel()
        w = self.feats.index("freq_word_containment")
        Z[:, w] = (I / self.nw[r][:, None]).ravel(); ab = self.predict(Z)
        Z[:, sub] *= -1; Z[:, w] = (I / self.nw[c][None, :]).ravel(); ba = self.predict(Z)
        s = (len(r), len(c)); ab, ba = ab.reshape(s), ba.reshape(s); bad = ~(self.have[r][:, None] & self.have[c][None, :])
        ab[bad] = ba[bad] = -1
        return ab, ba, None

    def predict(self, Z):
        return self.model.predict(pd.DataFrame(Z, columns=self.feats))


class WarpGate:
    """cosine of the columns' embeddings (warpgate.py), the same in both directions"""
    def __init__(self, lake, path):
        t0 = time.perf_counter(); self.E = np.load(pathlib.Path(path) / "E.npy").astype(float); assert len(self.E) == len(lake.c); self.setup_s = time.perf_counter() - t0

    def block(self, r, c):
        s = self.E[r] @ self.E[c].T; return s, s, None


def search(lake, scorer, minimum, traversal):
    n = len(lake.tab); best = np.full((n, n), -np.inf); arg = np.full((n, n, 2), -1); count = 0; info = {}
    allc = np.arange(len(lake.c)); t = lake.t

    def visit(r, c):
        nonlocal count
        if len(r) == 0 or len(c) == 0: return
        ab, ba, shared = scorer.block(r, c); count += len(r) * len(c); a = t[r[0]]
        tie = 0 if shared is None else 1e-12 * shared
        ab, ba = ab + tie, ba + tie; tc = t[c]; cut = np.flatnonzero(np.r_[True, tc[1:] != tc[:-1], True])
        for s, e in zip(cut[:-1], cut[1:]):
            b = tc[s]
            for M, (x, y) in ((ab[:, s:e], (a, b)), (ba[:, s:e], (b, a))):
                k = int(M.argmax()); i, j = divmod(k, e - s)
                if M[i, j] > best[x, y]:
                    best[x, y] = M[i, j]; arg[x, y] = (r[i], c[s + j]) if x == a else (c[s + j], r[i])

    if traversal == "all":
        for a in range(n):
            visit(allc[lake.start[a]:lake.start[a + 1]], allc[lake.start[a + 1]:])
    else:
        ok, key = np.flatnonzero(lake.ok), np.flatnonzero(lake.key); non = np.flatnonzero(lake.ok & ~lake.key)
        for a in range(n):
            visit(key[t[key] == a], ok[t[ok] > a]); visit(non[t[non] == a], key[t[key] > a])
        info["phase1_comparisons"] = count
        left = ~((best >= minimum).any(1) | (best >= minimum).any(0)); info["tables_phase2"] = [lake.tab[i] for i in np.flatnonzero(left)]
        for a in np.flatnonzero(left):
            visit(non[t[non] == a], non[(t[non] != a) & ~(left[t[non]] & (t[non] < a))])
    info["comparisons"] = int(count)
    return best, arg, info


def select(lake, best, arg, minimum):
    rows = []
    for a in range(len(lake.tab)):
        c = [b for b in np.argsort(-best[a], kind="stable") if best[a, b] >= minimum]
        k = elbow([best[a, b] for b in c])
        for r, b in enumerate(c):
            i, j = arg[a, b]
            rows.append((lake.tab[a], lake.tab[b], lake.c.col[i], lake.c.col[j], best[a, b], r + 1, r < k))
    return pd.DataFrame(rows, columns=["base", "added", "base_column", "added_column", "score", "rank", "chosen"])


def main():
    lake = Lake(sys.argv[1]); out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); scorer = sys.argv[3]
    T = {"read_s": lake.read_s, "columns": len(lake.c), "tables": len(lake.tab)}; print(T, flush=True)
    if scorer == "freyja":
        prof = json.load(open(pathlib.Path(sys.argv[4]) / "time.json")); T["prepare_s"] = prof["profile_s"]
        lake.distinct(); lake.light_stats(); T["filter_s"] = 0.0  # the profiles already hold these statistics
        s = Freyja(lake, sys.argv[4]); print("columns without a profile", (~s.have).sum())
    elif scorer == "warpgate":
        T["prepare_s"] = json.load(open(pathlib.Path(sys.argv[4]) / "time.json"))["embeddings_s"]
        T["filter_s"] = lake.distinct() + lake.light_stats(); s = WarpGate(lake, sys.argv[4])
    else:
        T["prepare_s"] = lake.distinct(); s = Containment(lake); T["filter_s"] = lake.light_stats()
    T["setup_s"] = s.setup_s; T["candidate_columns"], T["key_columns"] = int(lake.ok.sum()), int(lake.key.sum())
    T["tables_with_key"] = int(len(np.unique(lake.t[lake.key])))
    for tr in (sys.argv[5].split(",") if len(sys.argv) > 5 else ("key", "all")):
        if scorer == "freyja":
            for M in s.cache.values(): M[:] = -1
        t0 = time.perf_counter(); best, arg, info = search(lake, s, MIN[scorer], tr); info["search_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); j = select(lake, best, arg, MIN[scorer]); info["select_s"] = time.perf_counter() - t0
        j.to_csv(out / f"joins_{scorer}_{tr}.csv", index=False); T[tr] = info; ch = j[j.chosen].groupby("base").size()
        print(tr, info, "| joins >= min", len(j), "chosen", int(j.chosen.sum()), "per table median", ch.median(), "max", ch.max(), "tables with joins", len(ch), flush=True)
        json.dump(T, open(out / f"times_discovery_{scorer}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
