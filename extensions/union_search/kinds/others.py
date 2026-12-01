"""
Statistical and data-mining methods on the same candidates. Every method gets a fixed, favourable reading of its output.

An answer is what the method can legitimately say about a candidate:
  same                no difference found
  differs             a difference, nothing about its nature
  no_relation_change  says something about relations only: none changed (it is silent about values)
  values              the difference is in values, relations hold
  relation            a relation changed, not which way
  region_or_mix       values differ, frequent value combinations moved
  variation, relationship, none, region, mix, unit        a kind by name

  method        implementation                                        reading
  ks            scipy; chi2 for categorical; Bonferroni               any column rejected: differs
  mmd           RBF kernel, median heuristic, 200 permutations        rejected: differs
  c2st          HistGB predicting S, 3 folds, z-test on the AUC       above chance: differs; permutation importance names columns
                (SHAP is not installed; same purpose)
  fsd           authors' code (Kulinski et al.), Gaussian Fisher      detection: differs; columns above their threshold are named
                divergence; its kNN variant does not run as published
  cdnod         causal-learn, S as context, G-test on 5 buckets       no neighbour of S: same. A neighbour of S with a parent of its
                                                                      own: relation. Otherwise: values
  dci           causaldag 0.1a130, the last release with it           no edge: no_relation_change. An edge significant in T only:
                                                                      relationship. All edges significant in Q only: none. Else variation
  corr          per-pair Pearson and Spearman, Fisher z, Bonferroni   as dci, on pairs. This is the per-pair stand-in for exceptional
                                                                      model mining, not the subgroup search itself
  icp           Python reimplementation (no R here): linear, subsets  no invariant subset with predictors: relation (pooling is unsafe
                of up to 3 predictors, target y                       for y). Else no_relation_change. One run per target; y is given to it
  disde         authors' code (Cai et al.), HistGB, target y          Y|X term over a threshold: relation; X terms: values; neither: same.
                                                                      The threshold is the best one on the tuning tables
  datadiff      simple version: per-column affine and recoding        every shifted column has a good patch: unit; else differs
                patches
  contrast      supports of 1 and 2 bucketed values across S          a single value moved: region_or_mix; only combinations: relation
  proxy         Kitana-style: linear model for y on Q, with and       R2 on held-out Q falls by over 0.01: relation; else values.
                without T's rows; target y                            Not a kind reading; it needs a target and looks at Q's population
  nts           authors' code as in nts_baseline.py                   a score, no answer

Run with:  python extensions/union_search/kinds/others.py pilot    (flats, seed 0, to time them)
           python extensions/union_search/kinds/others.py run [processes] [seeds]
Writes extensions/union_search/kinds/results/others/<method>_<base>_<seed>.csv
"""

from __future__ import annotations

import itertools
import os
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).parent
EXT = HERE.parent / "external"
sys.path.insert(0, str(HERE))

from generate import DEV, EXTRA, HOLDOUT, KINDS, TEST, build  # noqa: E402

RES = HERE / "results" / "others"
ALPHA = 0.05


def is_num(c):
    return pd.api.types.is_numeric_dtype(c)


def numeric(df):
    """Categorical columns as integer codes, constant columns out: what these methods can take."""
    out = pd.DataFrame({c: (df[c] if is_num(df[c]) else pd.factorize(df[c])[0]) for c in df.columns})
    return out.astype(float)


def together(q, t):
    u = numeric(pd.concat([q, t], ignore_index=True))
    return u.iloc[: len(q)].reset_index(drop=True), u.iloc[len(q):].reset_index(drop=True)


def usable(q, t):
    a, b = together(q, t)
    keep = [c for c in a.columns if a[c].std() > 0 and b[c].std() > 0]
    return a[keep], b[keep]


def col_p(a, b):
    if is_num(a):
        return stats.ks_2samp(a, b).pvalue
    tab = pd.crosstab(pd.concat([a, b], keys=[0, 1]).index.get_level_values(0), pd.concat([a, b]).values)
    return stats.chi2_contingency(tab)[1] if tab.shape[1] > 1 else 1.0


# ---------- whole-table tests ----------

def m_ks(q, t, ctx):
    p = {c: col_p(q[c], t[c]) for c in q.columns}
    flagged = [c for c, v in p.items() if v < ALPHA / len(p)]
    return dict(answer="differs" if flagged else "same", columns=flagged)


def m_mmd(q, t, ctx, n=1000, perms=200):
    rng = ctx["rng"]
    a, b = usable(q, t)
    s = pd.concat([a, b]).std().replace(0, 1)
    x = np.vstack([(a / s).sample(min(n, len(a)), random_state=0).values, (b / s).sample(min(n, len(b)), random_state=0).values])
    na = min(n, len(a))
    d = ((x[:, None] - x[None]) ** 2).sum(-1)
    k = np.exp(-d / np.median(d[d > 0]))
    stat = lambda i: k[np.ix_(i[:na], i[:na])].mean() + k[np.ix_(i[na:], i[na:])].mean() - 2 * k[np.ix_(i[:na], i[na:])].mean()
    obs = stat(np.arange(len(x)))
    null = [stat(rng.permutation(len(x))) for _ in range(perms)]
    p = (1 + sum(v >= obs for v in null)) / (perms + 1)
    return dict(answer="differs" if p < ALPHA else "same", columns=[])


def m_c2st(q, t, ctx):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    a, b = together(q, t)
    x, s = pd.concat([a, b], ignore_index=True), np.r_[np.zeros(len(a)), np.ones(len(b))]
    scores, drops = np.zeros(len(x)), pd.Series(0.0, index=x.columns)
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(x, s):
        m = H(random_state=0, max_iter=100).fit(x.iloc[tr], s[tr])
        scores[te] = m.predict_proba(x.iloc[te])[:, 1]
        base = roc_auc_score(s[te], scores[te])
        for c in x.columns:
            shuffled = x.iloc[te].copy()
            shuffled[c] = ctx["rng"].permutation(shuffled[c].values)
            drops[c] += (base - roc_auc_score(s[te], m.predict_proba(shuffled)[:, 1])) / 3
    auc = roc_auc_score(s, scores)
    se = np.sqrt((len(a) + len(b) + 1) / (12 * len(a) * len(b)))
    detected = (auc - 0.5) / se > 3
    return dict(answer="differs" if detected else "same", columns=list(drops[drops > 0.005].index) if detected else [], auc=auc)


def m_fsd(q, t, ctx):
    np.float = float  # the authors' code predates its removal from numpy
    sys.path.insert(0, str(EXT / "feature-shift"))
    from fsd.divergence import FisherDivergence
    from fsd.featureshiftdetector import FeatureShiftDetector
    from fsd.models import GaussianDensity
    a, b = usable(q, t)
    s = pd.concat([a, b]).std()
    x, y = (a / s).values, (b / s).values
    det = FeatureShiftDetector(FisherDivergence(GaussianDensity()), "simple", n_bootstrap_samples=100).fit(x, y, random_state=0)
    found, _, scores = det.detect_and_localize(x, y, random_state=0, return_scores=True)
    flagged = [c for c, v, th in zip(a.columns, scores, det.localization_thresholds_) if v > th] if found else []
    return dict(answer="differs" if found else "same", columns=flagged)


# ---------- causal discovery with S ----------

def m_cdnod(q, t, ctx):
    sys.path.append(str(EXT / "pydeps"))
    sys.modules.setdefault("momentchi2", types.SimpleNamespace(hbe=None, lpb4=None, sw=None, wf=None))  # kernel tests only, not used
    from causallearn.search.ConstraintBased.CDNOD import cdnod
    a, b = together(q, t)
    u = pd.concat([a, b], ignore_index=True)
    keep = [c for c in u.columns if u[c].nunique() > 1]
    data = np.column_stack([pd.qcut(u[c], 5, labels=False, duplicates="drop") if u[c].nunique() > 5 else pd.factorize(u[c])[0] for c in keep])
    data = np.nan_to_num(data).astype(int)
    s = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int).reshape(-1, 1)
    g = cdnod(data, s, alpha=0.01, indep_test="gsq", show_progress=False).G.graph
    n = len(keep)
    near = [i for i in range(n) if g[i, n] != 0]
    parent_of = lambda j: [i for i in range(n) if g[j, i] == 1 and g[i, j] == -1]
    if not near:
        return dict(answer="same", columns=[])
    return dict(answer="relation" if any(parent_of(j) for j in near) else "values", columns=[keep[j] for j in near])


def load_dci():
    import networkx as nx
    nx.from_numpy_matrix = nx.from_numpy_array  # the 2019 code predates its renaming
    root = EXT / "dci_0.1a130"
    sys.path.append(str(EXT / "pydeps"))
    for name, path in {"causaldag": "causaldag", "causaldag.structure_learning": "causaldag/structure_learning",
                       "causaldag.structure_learning.difference": "causaldag/structure_learning/difference",
                       "causaldag.utils": "causaldag/utils", "causaldag.utils.ci_tests": "causaldag/utils/ci_tests"}.items():
        mod = types.ModuleType(name)
        mod.__path__ = [str(root / path)]
        sys.modules[name] = mod
    sys.modules["causaldag.utils.ci_tests"].MemoizedCI_Tester = object  # gauss_ci only names it; the package __init__ needs more
    from causaldag.utils.ci_tests import gauss_ci as gc
    sys.modules["causaldag.utils.ci_tests"].gauss_ci_suffstat = gc.gauss_ci_suffstat
    from causaldag.structure_learning.difference import difference_dag as dd
    return dd.dci


def pcorr_sig(x, i, j):
    """Is the partial correlation of columns i, j given the rest significant?"""
    p = np.linalg.pinv(np.corrcoef(x, rowvar=False))
    r = np.clip(-p[i, j] / np.sqrt(p[i, i] * p[j, j]), -0.999, 0.999)
    return abs(np.arctanh(r)) * np.sqrt(len(x) - x.shape[1] - 1) > 3


def m_dci(q, t, ctx):
    dci = load_dci()
    a, b = usable(q, t)
    s = pd.concat([a, b]).std()
    x, y = (a / s).values, (b / s).values
    adj = np.array(dci(x, y, max_set_size=3, verbose=0))
    pairs = [(i, j) for i in range(adj.shape[0]) for j in range(i + 1, adj.shape[0]) if adj[i, j] != 0 or adj[j, i] != 0]
    if not pairs:
        return dict(answer="no_relation_change", columns=[])
    sig = [(pcorr_sig(x, i, j), pcorr_sig(y, i, j)) for i, j in pairs]
    names = sorted({a.columns[k] for p in pairs for k in p})
    if any(st and not sq for sq, st in sig):
        return dict(answer="relationship", columns=names)
    if all(sq and not st for sq, st in sig):
        return dict(answer="none", columns=names)
    return dict(answer="variation", columns=names)


def m_corr(q, t, ctx):
    a, b = usable(q, t)
    cols = list(a.columns)
    pairs = list(itertools.combinations(cols, 2))
    bound = ALPHA / max(len(pairs), 1)
    fz = lambda r: np.arctanh(np.clip(r, -0.999, 0.999))
    diff, new, gone, both = [], 0, 0, 0
    for method in ("pearson", "spearman"):
        ca, cb = a.corr(method=method), b.corr(method=method)
        for u, v in pairs:
            ra, rb = ca.loc[u, v], cb.loc[u, v]
            if np.isnan(ra) or np.isnan(rb):
                continue
            z = (fz(ra) - fz(rb)) / np.sqrt(1 / (len(a) - 3) + 1 / (len(b) - 3))
            if 2 * stats.norm.sf(abs(z)) < bound / 2:
                sq, st = 2 * stats.norm.sf(abs(fz(ra)) * np.sqrt(len(a) - 3)) < bound, 2 * stats.norm.sf(abs(fz(rb)) * np.sqrt(len(b) - 3)) < bound
                diff += [u, v]
                new += st and not sq
                gone += sq and not st
                both += sq and st
    if not diff:
        return dict(answer="same", columns=[])
    answer = "relationship" if new else "none" if not both else "variation"
    return dict(answer=answer, columns=sorted(set(diff)))


# ---------- one run per target; the changed column y is given to them ----------

def invariant(x, y, s, subset):
    """Chow test on the coefficients, F test on the residual variance."""
    def rss(mask):
        m = np.column_stack([np.ones(mask.sum()), x[mask][:, subset]]) if subset else np.ones((mask.sum(), 1))
        r = y[mask] - m @ np.linalg.lstsq(m, y[mask], rcond=None)[0]
        return r
    k = len(subset) + 1
    all_mask = np.ones(len(y), dtype=bool)
    r0, r1, r2 = rss(all_mask), rss(s == 0), rss(s == 1)
    n0, n1 = (s == 0).sum(), (s == 1).sum()
    d = max(n0 + n1 - 2 * k, 1)
    f = ((r0 @ r0 - r1 @ r1 - r2 @ r2) / k) / max((r1 @ r1 + r2 @ r2) / d, 1e-12)
    p_chow = stats.f.sf(f, k, d)
    v1, v2 = r1 @ r1 / max(n0 - k, 1), r2 @ r2 / max(n1 - k, 1)
    fv = v1 / max(v2, 1e-12)
    p_var = 2 * min(stats.f.sf(fv, n0 - k, n1 - k), stats.f.cdf(fv, n0 - k, n1 - k))
    return p_chow, p_var


def m_icp(q, t, ctx, max_size=3):
    a, b = usable(q, t)
    y_col = ctx["y"]
    if y_col not in a.columns:
        return dict(answer="no_relation_change", columns=[], accepted=0)
    preds = [c for c in a.columns if c != y_col]
    u = pd.concat([a, b], ignore_index=True)
    s = np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)]
    x, y = ((u[preds] - u[preds].mean()) / u[preds].std()).values, u[y_col].values
    subsets = [list(c) for k in range(max_size + 1) for c in itertools.combinations(range(len(preds)), k)]
    bound = ALPHA / (2 * len(subsets))
    accepted = [z for z in subsets if min(invariant(x, y, s, z)) >= bound]
    # a shuffled y passes with the empty set: y itself did not move. That says nothing about its relations, so the favourable
    # reading asks for an invariant set with a predictor that matters in Q, unless y has none
    xq, yq = x[s == 0], y[s == 0]
    relevant = {j for j in range(xq.shape[1]) if abs(stats.spearmanr(xq[:, j], yq).statistic) > 0.1}
    safe = any(relevant & set(z) for z in accepted) or (bool(accepted) and not relevant)
    return dict(answer="no_relation_change" if safe else "relation", columns=[] if safe else [y_col], accepted=len(accepted))


def m_disde(q, t, ctx):
    """Raw terms, relative to Q's loss. analyse_others.py applies the threshold."""
    sys.path.insert(0, str(EXT / "disde"))
    from disde.dataset import Dataset
    from disde.fit_predict import CrossFitIdx, cross_fit_predict
    from disde.loss_decomp import get_overlap_decomp
    from disde.model import SKLearnPropModel
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    a, b = together(q, t)
    y_col, rng = ctx["y"], ctx["rng"]
    preds = [c for c in a.columns if c != y_col]
    train = rng.random(len(a)) < 0.8
    model = HistGradientBoostingRegressor(random_state=0, max_iter=100).fit(a.loc[train, preds], a.loc[train, y_col])
    held, tt = a[~train], b
    x = np.vstack([held[preds].values, tt[preds].values]).astype(float)
    yy = np.r_[held[y_col].values, tt[y_col].values]
    loss = (model.predict(x) - yy) ** 2
    tflag = np.r_[np.zeros(len(held)), np.ones(len(tt))].astype(int)
    data = Dataset(x=x, y=loss.astype(float), t=tflag)
    pi = cross_fit_predict(data, SKLearnPropModel(HistGradientBoostingClassifier(random_state=0, max_iter=100), clip=0.001), CrossFitIdx(len(data), 3, remap=False), False)
    d = get_overlap_decomp(data, pi)
    base = max(float(d.eprp), 1e-12)
    return dict(answer="raw", columns=[], yx=abs(float(d.esrp - d.esrq)) / base, xterm=(abs(float(d.eprp - d.esrp)) + abs(float(d.esrq - d.eqrq))) / base)


def m_proxy(q, t, ctx):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    a, b = together(q, t)
    y_col = ctx["y"]
    preds = [c for c in a.columns if c != y_col]
    s = pd.concat([a[preds], b[preds]]).std().replace(0, 1)
    xa, ya, xb, yb = (a[preds] / s).values, a[y_col].values, (b[preds] / s).values, b[y_col].values
    gains = []
    for tr, te in KFold(3, shuffle=True, random_state=0).split(xa):
        base = Ridge(alpha=1.0).fit(xa[tr], ya[tr]).score(xa[te], ya[te])
        more = Ridge(alpha=1.0).fit(np.vstack([xa[tr], xb]), np.r_[ya[tr], yb]).score(xa[te], ya[te])
        gains.append(more - base)
    gain = float(np.mean(gains))
    return dict(answer="relation" if gain < -0.01 else "values", columns=[], gain=gain)


# ---------- descriptive ----------

def m_datadiff(q, t, ctx):
    shifted, patched = [], []
    for c in q.columns:
        if col_p(q[c], t[c]) >= ALPHA / q.shape[1]:
            continue
        shifted.append(c)
        if is_num(q[c]):
            grid = np.linspace(0.02, 0.98, 49)
            qq, qt = np.quantile(q[c], grid), np.quantile(t[c], grid)
            if np.std(qt) > 0:
                slope, intercept = np.polyfit(qt, qq, 1)
                if stats.ks_2samp(q[c], t[c] * slope + intercept).statistic < 0.05:
                    patched.append(c)
        elif sorted(q[c].value_counts(normalize=True).round(2)) == sorted(t[c].value_counts(normalize=True).round(2)):
            patched.append(c)
    if not shifted:
        return dict(answer="same", columns=[])
    return dict(answer="unit" if len(patched) == len(shifted) else "differs", columns=patched or shifted)


def m_contrast(q, t, ctx):
    u = pd.concat([q, t], ignore_index=True)
    b = {c: (pd.qcut(u[c], 5, labels=False, duplicates="drop") if is_num(u[c]) and u[c].nunique() > 5 else pd.factorize(u[c])[0]) for c in u.columns}
    b = {c: np.nan_to_num(np.asarray(v, dtype=float)).astype(int) for c, v in b.items()}
    n, cols = len(q), list(q.columns)
    def moved(code):
        hits = []
        for v in np.unique(code):
            sa, sb = (code[:n] == v).mean(), (code[n:] == v).mean()
            if abs(sa - sb) >= 0.05:
                tab = [[(code[:n] == v).sum(), n - (code[:n] == v).sum()], [(code[n:] == v).sum(), len(code) - n - (code[n:] == v).sum()]]
                hits.append(stats.chi2_contingency(tab)[1])
        return hits
    singles = {c: moved(b[c]) for c in cols}
    tests = len(cols) * 5 + len(cols) * (len(cols) - 1) // 2 * 25
    one = [c for c, h in singles.items() if any(p < ALPHA / tests for p in h)]
    if one:
        return dict(answer="region_or_mix", columns=one)
    two = [(x, z) for x, z in itertools.combinations(cols, 2) if any(p < ALPHA / tests for p in moved(b[x] * 100 + b[z]))]
    return dict(answer="relation" if two else "same", columns=sorted({c for p in two for c in p}))


def m_nts(q, t, ctx):
    sys.path.insert(0, str(HERE))
    from nts_baseline import processed, scorer
    s, tp = scorer()
    s.table_raw_lol_proccessed, s.table_raw_proccessed_los = {}, {}
    s.table_raw_lol_proccessed["Q"], s.table_raw_proccessed_los["Q"] = processed(q, tp)
    s.table_raw_lol_proccessed["T"], s.table_raw_proccessed_los["T"] = processed(t, tp)
    s.alignment_data = pd.DataFrame([dict(query_table_name="Q", dl_table_name="T", dl_column=i, **{"query_column#": i}) for i in range(q.shape[1])])
    d = s.get_column_based_lexical_distance("Q", "T")["lex_distance"].astype(float)
    return dict(answer="score", columns=[], score=float((d ** 4).sum()))


def m_ours(q, t, ctx):
    from method import characterise
    p = characterise(q, t, ctx["rng"], q_edges=ctx["q_edges"](q))
    changed = {c for x in p["pairs"] if x["kind"] != "consistent" for c in x["pair"].split("|")}
    return dict(answer=p["label"], columns=sorted(set(p["roots"]) | set(p["separators"]) | changed))


METHODS = dict(ours=m_ours, ks=m_ks, mmd=m_mmd, c2st=m_c2st, fsd=m_fsd, cdnod=m_cdnod, dci=m_dci, corr=m_corr, icp=m_icp,
               disde=m_disde, datadiff=m_datadiff, contrast=m_contrast, proxy=m_proxy, nts=m_nts)


def job(args):
    method, base, seed = args
    out = RES / f"{method}_{base}_{seed}.csv"
    if out.exists():
        return
    r = build(base, seed, hard=False, strict=True, extras=True)
    if r is None:
        return
    import warnings
    warnings.filterwarnings("ignore")
    from generate import edges
    cache = {}
    def q_edges(q):
        key = id(q)
        if key not in cache:
            cache[key] = edges(q)
        return cache[key]
    rng = np.random.default_rng(9000 + seed)
    ctx = dict(rng=rng, x=r["x"], y=r["y"], w=r["w"], q_edges=q_edges)
    rows = []
    truths = {**KINDS, **EXTRA}
    for name, t in r["cands"].items():
        q = r["own_q"].get(name, r["q"])
        t0 = time.time()
        try:
            res = METHODS[method](q, t, ctx)
        except Exception as e:
            res = dict(answer="error", columns=[], error=repr(e)[:150])
        rows.append(dict(method=method, base=base, seed=seed, candidate=name, truth=truths[name], seconds=round(time.time() - t0, 2),
                         columns="+".join(map(str, res.pop("columns", []))), x=r["x"], y=r["y"], w=r["w"], **res))
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    done = pd.DataFrame(rows)
    print(f"{method} {base} {seed}: median {done.seconds.median():.1f} s, errors {(done.answer == 'error').sum()}", flush=True)


def main():
    if sys.argv[1] == "pilot":
        for m in METHODS:
            job((m, "flats", 0))
        return
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    order = ["ks", "datadiff", "corr", "contrast", "proxy", "icp", "ours", "nts", "fsd", "mmd", "disde", "c2st", "cdnod", "dci"]
    jobs = [(m, b, s) for m in order for b in ["flats"] + HOLDOUT + [x for x in DEV + TEST if x != "flats"] for s in seeds]
    with Pool(procs) as pool:
        for _ in pool.imap_unordered(job, jobs, chunksize=1):
            pass


if __name__ == "__main__":
    main()
