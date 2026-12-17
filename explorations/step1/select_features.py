"""
Step 3 options: smaller selections of what serve.py sends for a target, each saved as a new "variant" that models.py
can train on (serve_clean/<source>+<mode>__<table>.parquet, a subset of the source's columns).

    python select_features.py <lake dir> <step1 dir> <source variant, e.g. containment_key_base> <mode> ...

  order     candidates by the strength of their link to the target (the merged graph's MI), after dropping copies of
            the target (|correlation| > 0.99 on its rows, the models' first leakage rule), so every mode sees what the
            models would
  modes     top20, top50   the strongest 20 / 50
            elbow          cut the strengths at the elbow (discover.elbow, the rule of step 1's joins)
            cov50          only columns with a value on at least half of the target's rows
            keylevel       re-test each candidate against the target on one row per key (the key the models use, DBN):
                           where a table repeats a key, its rows are not independent observations; the target and
                           the candidate are averaged per key, then G-tested as in step 2 (link if MI <= DELTA is
                           ruled out at alpha = 0.01 / candidates)
            combo_lazy     combo with the triple test compiled and similarities computed only to the kept columns
                           (nonred_lazy: same decisions as combo, less work)
            unique_noelbow cov50, then the triple test (nonred_lazy), no elbow; _d001: delta 0.001 in the triple test;
                           _b20: 20 buckets instead of 10 (target and candidates)
            nonred         greedy, strongest first: keep a candidate only if it is linked to the target on the target's
                           rows and still linked given each column already kept, one at a time (conditional G-test on
                           the triple, same rule; a missing value of the kept column is a value of its own); it misses
                           a column covered only by several kept columns together
            combo          cov50, then nonred, then elbow
            combo_key      cov50, then keylevel, then nonred on one row per key, then elbow
  codes     step 2's labels (information._bucket: whole numbers of at most 30 values as categories, else 10 buckets);
            served categories are already ordered codes, so one with more than 30 values is bucketed by code
Writes serve_clean/<source>+<mode>.csv: per target, candidates, kept, tests and seconds. Resumable: a target already
written is skipped (N_TARGETS as in serve.py).
"""
import json, os, sys, time, pathlib
import numpy as np, pandas as pd
from scipy.stats import ncx2
from numba import njit
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from information import _bucket, DELTA, ALPHA, BUCKETS, TOP
from discover import elbow
from serve import test_targets, raw, KEY, save, done

K = TOP + 1
FAST = os.environ.get("SELECT_ENGINE", "numba") == "numba"  # SELECT_ENGINE=python: the first version (numpy + scipy per test)
SUFFIX = os.environ.get("SELECT_SUFFIX", "")  # a second copy of a mode's outputs, e.g. to time the engines side by side


def codes(M, buckets=BUCKETS):
    """columns of M (rows x columns, NaN = missing) -> int8 codes (columns x rows), 0 = missing"""
    return np.stack([_bucket(np.ascontiguousarray(M[:, j], np.float32), buckets, 30) for j in range(M.shape[1])]) if M.shape[1] else np.zeros((0, len(M)), np.int8)


def linked(x, y, s, alpha):
    """G-test of x and y (given s, if any): is MI (conditional MI) <= DELTA ruled out? and the number of rows used"""
    ok = (x > 0) & (y > 0)  # a missing s is a value of its own: where s is unknown, what x says about y is new
    n = int(ok.sum())
    if n < 10: return False, n
    z = np.zeros(n, np.int64) if s is None else s[ok].astype(np.int64)
    t = np.bincount((z * K + x[ok]) * K + y[ok], minlength=K ** 3).reshape(K, K, K).astype(float)
    nz, nxz, nyz = t.sum((1, 2)), t.sum(2), t.sum(1)
    with np.errstate(all="ignore"):
        g = 2 * np.nansum(t * np.log(t * nz[:, None, None] / (nxz[:, :, None] * nyz[:, None, :])))
    df = int(sum(max((nxz[k] > 0).sum() - 1, 0) * max((nyz[k] > 0).sum() - 1, 0) for k in np.flatnonzero(nz)))
    return df > 0 and g > ncx2.ppf(1 - alpha, df, 2 * n * DELTA), n


@njit(cache=True)
def _stats(x, y, S, js):
    """G and degrees of freedom of x and y given each column S[j] (j in js; j < 0: no condition), on the rows where x
    and y are known (a missing value of S[j] is a value of its own); the same numbers as linked() computes"""
    n_all = x.shape[0]; ok = np.empty(n_all, np.bool_); n = 0
    for r in range(n_all):
        ok[r] = x[r] > 0 and y[r] > 0
        if ok[r]: n += 1
    g = np.zeros(len(js)); df = np.zeros(len(js), np.int64); t = np.zeros((K, K, K), np.int64); nx = np.zeros(K, np.int64); ny = np.zeros(K, np.int64)
    for q in range(len(js)):
        j = js[q]; t[:] = 0
        for r in range(n_all):
            if ok[r]: t[S[j, r] if j >= 0 else 0, x[r], y[r]] += 1
        G = 0.0; d = 0
        for z in range(K):
            nz = 0
            for a in range(K):
                sa = 0
                for b in range(K): sa += t[z, a, b]
                nx[a] = sa; nz += sa
            if nz == 0: continue
            rx = 0; ry = 0
            for a in range(K): rx += nx[a] > 0
            for b in range(K):
                sb = 0
                for a in range(K): sb += t[z, a, b]
                ny[b] = sb; ry += sb > 0
            for a in range(K):
                if nx[a] == 0: continue
                for b in range(K):
                    c = t[z, a, b]
                    if c > 0: G += c * np.log(c * nz / (nx[a] * ny[b]))
            d += max(rx - 1, 0) * max(ry - 1, 0)
        g[q] = 2 * G; df[q] = d
    return g, df, n


def nonred_fast(order, C, y, alpha, R, chunk=16):
    """nonred with the counting compiled (numba): same decisions, same test count; each candidate's tests against the
    kept columns are counted in chunks (most similar first) and their critical values computed in one call"""
    kept, tests = [], 0; none = np.array([-1], np.int64)
    for i in order:
        g, df, n = _stats(C[i], y, C, none); tests += 1
        new = n >= 10 and df[0] > 0 and g[0] > ncx2.ppf(1 - alpha, df[0], 2 * n * DELTA)
        if new and kept:
            js = np.array(kept, np.int64)[np.argsort(-np.abs(R[i, kept]), kind="stable")]
            for c0 in range(0, len(js), chunk):
                part = js[c0:c0 + chunk]; g, df, _ = _stats(C[i], y, C, part)
                crit = np.where(df > 0, ncx2.ppf(1 - alpha, np.maximum(df, 1), 2 * n * DELTA), np.inf)
                fail = np.flatnonzero(~(g > crit))
                if len(fail): tests += int(fail[0]) + 1; new = False; break
                tests += len(part)
        if new: kept.append(i)
    return kept, tests


@njit(cache=True)
def _similarity(C, i, js):
    """|correlation| of the codes of column i with those of each column in js (missing codes as 0): only to choose which
    kept column to test first; any order gives the same decision"""
    x = C[i].astype(np.float64); out = np.zeros(len(js)); n = x.shape[0]; mx = x.mean(); sx = np.sqrt(((x - mx) ** 2).sum())
    for q in range(len(js)):
        z = C[js[q]].astype(np.float64); mz = z.mean(); sz = np.sqrt(((z - mz) ** 2).sum())
        if sx > 0 and sz > 0: out[q] = abs(((x - mx) * (z - mz)).sum() / (sx * sz))
    return out


def nonred_lazy(order, C, y, alpha, delta=DELTA, chunk=16):
    """nonred_fast without the table of similarities between all candidates: a candidate's similarity is computed only
    to the columns already kept, when it comes up (from the codes, not ranks); same decisions"""
    kept, tests = [], 0; none = np.array([-1], np.int64)
    for i in order:
        g, df, n = _stats(C[i], y, C, none); tests += 1
        new = n >= 10 and df[0] > 0 and g[0] > ncx2.ppf(1 - alpha, df[0], 2 * n * delta)
        if new and kept:
            k = np.array(kept, np.int64); js = k[np.argsort(-_similarity(C, i, k), kind="stable")]
            for c0 in range(0, len(js), chunk):
                part = js[c0:c0 + chunk]; g, df, _ = _stats(C[i], y, C, part)
                crit = np.where(df > 0, ncx2.ppf(1 - alpha, np.maximum(df, 1), 2 * n * delta), np.inf)
                fail = np.flatnonzero(~(g > crit))
                if len(fail): tests += int(fail[0]) + 1; new = False; break
                tests += len(part)
        if new: kept.append(i)
    return kept, tests


def nonred(order, C, y, alpha, R):
    """greedy: candidates strongest first; the kept ones are tried most similar first, so a redundant one fails early"""
    kept, tests = [], 0
    for i in order:
        tests += 1; new = bool(linked(C[i], y, None, alpha)[0])  # linked to the target on its own rows
        for j in np.argsort(-np.abs(R[i, kept])) if kept else []:
            tests += 1
            if not linked(C[i], y, C[kept[j]], alpha)[0]: new = False; break
        if new: kept.append(i)
    return kept, tests


def main():
    lake, d, src = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]; targets, meta = test_targets(lake)
    for mode in sys.argv[4:]:
        rec = []
        for t in targets:
            if done(d / "serve_clean" / f"{src}+{mode}{SUFFIX}__{t}.parquet", d / "serve_clean" / f"{src}+{mode}{SUFFIX}.csv", t): continue
            t0 = time.perf_counter(); S = pd.read_parquet(d / "serve_clean" / f"{src}__{t}.parquet"); mi = pd.Series(json.load(open(d / "serve_clean" / f"{src}__{t}.json")))[S.columns]
            T = raw(lake, t); yv = pd.to_numeric(T[meta[t]["target"]], errors="coerce"); rows = (yv.notna() & T[KEY].notna() & ~T[KEY].astype(str).str.strip().str.upper().isin({"CITYWIDE"})).to_numpy()  # as models.py
            names = list(S.columns); M = S.to_numpy(float)[rows] if S.shape[1] else np.zeros((int(rows.sum()), 0)); order = list(np.argsort(-mi.to_numpy(), kind="stable")); alpha = ALPHA / max(len(names), 1); tests = 0; greedy_s = 0.0
            yr = yv.to_numpy(float)[rows]; cr = pd.DataFrame(M).corrwith(pd.Series(yr)).abs().to_numpy() if M.shape[1] else np.zeros(0)
            order = [i for i in order if not cr[i] > 0.99]  # copies of the target: the models' leakage rule drops them anyway
            steps = {"combo": ["cov50", "nonred", "elbow"], "combo_key": ["cov50", "keylevel", "nonred_key", "elbow"], "combo_lazy": ["cov50", "lazy", "elbow"],
                     "unique_noelbow": ["cov50", "lazy"], "unique_noelbow_d001": ["cov50", "lazy_d001"], "unique_noelbow_b20": ["cov50", "lazy_b20"]}.get(mode, [mode])
            for step in steps:
                if step in ("top20", "top50"): order = order[:int(step[3:])]
                elif step == "elbow": order = order[:elbow(mi.to_numpy()[order])] if order else order
                elif step == "cov50": order = [i for i in order if np.isfinite(M[:, i]).mean() >= 0.5]
                elif step.startswith("lazy"):  # the triple test, compiled, similarities only to the kept columns
                    t1 = time.perf_counter(); b = 20 if step.endswith("b20") else BUCKETS; dl = 0.001 if step.endswith("d001") else DELTA
                    C = np.zeros((M.shape[1], len(M)), np.int8); C[order] = codes(M[:, order], b); cy = codes(yr[:, None], b)[0]
                    order, n = nonred_lazy(order, C, cy, alpha, dl); tests += n; greedy_s += time.perf_counter() - t1
                elif step in ("keylevel", "nonred_key", "nonred"):
                    if step == "nonred":
                        X, y = M, yv.to_numpy(float)[rows]
                    else:  # one row per key: the mean of the target and of each candidate
                        g = pd.DataFrame(M[:, order]).groupby(T[KEY][rows].to_numpy()).mean(); y = yv[rows].groupby(T[KEY][rows].to_numpy()).mean().loc[g.index].to_numpy(float)
                        X = np.full((len(g), M.shape[1]), np.nan); X[:, order] = g.to_numpy()
                    C = np.zeros((M.shape[1], len(X)), np.int8); C[order] = codes(X[:, order]); cy = codes(y[:, None])[0]
                    if step == "keylevel":
                        order = [i for i in order if linked(C[i], cy, None, alpha)[0]]; tests += len(order)
                    else:
                        R = None
                        if not FAST:  # the first version: the table of similarities between all candidates, up front
                            R = np.zeros((M.shape[1], M.shape[1])); sub = pd.DataFrame(X[:, order]).rank().fillna(0).corr().abs().fillna(0).to_numpy(); R[np.ix_(order, order)] = sub
                        t1 = time.perf_counter(); order, n = nonred_lazy(order, C, cy, alpha) if FAST else nonred(order, C, cy, alpha, R); tests += n; greedy_s += time.perf_counter() - t1
            keep = [names[i] for i in order]
            rec.append(dict(variant=f"{src}+{mode}{SUFFIX}", table=t, rows=int(rows.sum()), keys=int(T[KEY][rows].nunique()), candidates=len(names), served=len(keep), tests=tests, greedy_s=greedy_s, seconds=time.perf_counter() - t0))
            print(rec[-1], flush=True)
            save(S[keep], {k: float(mi[k]) for k in keep}, d / "serve_clean" / f"{src}+{mode}{SUFFIX}__{t}.parquet", rec[-1], d / "serve_clean" / f"{src}+{mode}{SUFFIX}.csv")


if __name__ == "__main__":
    main()
