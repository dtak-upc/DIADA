"""
Runs the augmentation systems of the Matryoshka paper on the AutoFeat lakes, through the adapters of its
repository (baselines/augmenters, github.com/D2IP-TUB/Matryoshka), each with its default parameters
("All baselines use default hyper-parameters", paper Section 7.1). Run in the `augbench` image.

  prepare      the query tables as the paper's experiments prepare them (matryoshka.evaluation.
               prepare_query_table_paper, setup 'categorical'); raw copy kept as raw_<lake>.csv
  lsh          the LSH Ensemble index of each lake (LakeBench implementation, the paper's join discovery for
               ARDA, AutoFeat, Kitana; build_index defaults: 256 permutations, threshold 0.5, 32 partitions)
  matryoshka   index (default options) + augment with settings.json['autofeat'] (top_k 20, budget 1000 s,
               n_hops 1, ClassificationCholesky, conditional_mahalanobis, tol 0.05, no correlation pruning)
  arda autofeat kitana qcr cocoa metam

Every system gets the same prepared query table and writes the columns it adds (keyed by the query key)
and its times: offline (index), online discovery + selection, join materialization.

Run with:  python run_baselines.py <step> [<step> ...] [--lakes credit steel ...]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import AUG, LAKES, LSH, ORDER, Q, RES, Timer, features, save, specs  # noqa: E402

SPECS = specs()
JOBS = int(os.environ.get("AUG_JOBS", "12"))
BUDGET = float(os.environ.get("AUG_BUDGET", "300"))  # every system's own anytime budget, Matryoshka included (best result so far)


def qpath(lake: str) -> Path:
    return Q / lake / SPECS[lake]["query_table"]


def query(lake: str):
    import polars as pl
    return pl.read_csv(qpath(lake), infer_schema_length=None)


def added_columns(lake: str, table, key: str):
    """the columns a system added to the query table, with the (normalized) key first, one row per key"""
    import pandas as pd
    from matryoshka.utils.common import process_key
    t = table.to_pandas() if not isinstance(table, pd.DataFrame) else table.copy()
    base = set(query(lake).columns)
    new = [c for c in t.columns if c not in base]
    t = t[[key] + new].copy()
    t[key] = t[key].map(process_key)
    return t.drop_duplicates(subset=[key], keep="first").reset_index(drop=True)


# ------------------------------------------------------------------ prepare / lsh

def prepare(lake: str) -> None:
    import polars as pl
    from matryoshka.evaluation import prepare_query_table_paper
    s = SPECS[lake]
    src = Q / lake / s["query_table"]
    raw = Q / lake / f"raw_{s['query_table']}"
    if not raw.exists():
        shutil.copy2(src, raw)
    t = pl.read_csv(raw, ignore_errors=True)
    p = prepare_query_table_paper(t, s["key"], s["target"], categorical_features=s["categorical_features"],
                                  numeric_features=s["numeric_features"], task=s.get("task", "classification"),
                                  setup="categorical")
    p.write_csv(src)
    print(f"[{lake}] prepared query {p.shape}: {p.columns[:8]}", flush=True)


def lsh(lake: str) -> None:
    sys.path.insert(0, "/mk/baselines/discovery/LSH")
    from build_index import build_index
    out = LSH / lake
    if out.exists():
        shutil.rmtree(out)
    with Timer() as t:
        build_index(data_dir=str(LAKES / lake), output_dir=str(out), file_format="csv", separator=",", workers=4)
    (RES / lake).mkdir(parents=True, exist_ok=True)
    (RES / lake / "_lsh.json").write_text(json.dumps({"index_s": t.s}))
    print(f"[{lake}] LSH index {t.s:.1f} s", flush=True)


def lsh_seconds(lake: str) -> float:
    return json.loads((RES / lake / "_lsh.json").read_text())["index_s"]


# ------------------------------------------------------------------ Matryoshka

def index_seconds(lake: str, name: str) -> float:
    return json.loads((RES / lake / f"_index_{name}.json").read_text())["offline_s"]


def record_index(lake: str, name: str, seconds: float) -> None:
    (RES / lake).mkdir(parents=True, exist_ok=True)
    (RES / lake / f"_index_{name}.json").write_text(json.dumps({"offline_s": seconds}))
    print(f"[{lake}] {name} index {seconds:.1f} s", flush=True)


def _patch_matryoshka_memory_tier() -> None:
    """Matryoshka's dot_product_agg (matryoshka.utils.common) picks one of three paths from the estimated memory of the
    outer products: in memory (peak * 5 < usable), chunked (peak * 3 >= usable), and in between it returns empty
    arrays, so _inverted_index_from_feature_matrix drops the whole table without a message (house_sales: 21,613 rows
    x 84 aggregates, about 1.2 GB). The fix sends the middle case to the chunked path; the others are unchanged."""
    from matryoshka.utils import common
    if getattr(common.compute_outer_products_adaptive, "_patched", False):
        return
    original = common.compute_outer_products_adaptive

    def compute_outer_products_adaptive(*args, **kwargs):
        outer, info = original(*args, **kwargs)
        usable, peak = info["usable_memory_gb"] * 1024, info["peak_memory_mb"]
        if peak * 5 >= usable and peak * 3 < usable:
            info = dict(info, peak_memory_mb=usable)
        return outer, info

    compute_outer_products_adaptive._patched = True
    common.compute_outer_products_adaptive = compute_outer_products_adaptive


def _give_matryoshka_the_key(key: str) -> None:
    """one-table lakes (diada_*): Matryoshka's index picks its own key columns, and with max_workers=1 keeps only those
    that also pass its feature pruning, which drops columns with > 80% distinct values, so the unique row key is never
    indexed (the query then fails: KeyNotFoundError); with more workers every column becomes a key and the index runs
    out of memory. As the other systems are told the query key, Matryoshka is given it: index_table gets
    key_columns=[key] (its own path for given keys: the pruned features plus the key)."""
    from matryoshka.index import ExhaustiveIndex
    from matryoshka.utils.common import process_key
    if getattr(ExhaustiveIndex.index_table, "_patched", False):
        return
    original, name = ExhaustiveIndex.index_table, process_key(key)

    def index_table(self, table, table_index, table_name=None, key_columns=None, debug=False):
        return original(self, table, table_index, table_name, key_columns or [name], debug)

    index_table._patched = True
    ExhaustiveIndex.index_table = index_table


def index_matryoshka(lake: str, category_indicators: bool = False) -> None:
    import matryoshka as mk
    name = f"ab_{lake}" + ("_ci" if category_indicators else "")
    index = mk.LakeIndex(name)
    if index.exists():
        index.drop()
    with Timer() as t:
        if lake.startswith("diada_"):
            _give_matryoshka_the_key(SPECS[lake]["key"])
            _patch_matryoshka_memory_tier()
        index.build(str(LAKES / lake), max_workers=1, category_indicators=category_indicators)
    record_index(lake, "matryoshka" + ("_ci" if category_indicators else ""), t.s)


def matryoshka(lake: str, category_indicators: bool = False) -> None:
    import matryoshka as mk
    s = SPECS[lake]
    st = json.loads(Path("/mk/benchmarks/paper/settings.json").read_text())["autofeat"]
    index = mk.LakeIndex(f"ab_{lake}" + ("_ci" if category_indicators else ""))
    rec = {"offline_s": index_seconds(lake, "matryoshka" + ("_ci" if category_indicators else ""))}
    task = s.get("task", "classification")
    kw = {**st["common"], **(st["classification"] if task == "classification" else {}), "n_jobs": JOBS,
          "budget_seconds": BUDGET}  # paper: 1000 s; regression: Matryoshka's own defaults for the task
    aug = mk.Augmenter(index, task=task, **kw)
    q = query(lake)
    with Timer() as t:
        res = aug.augment(q, key=s["key"], target=s["target"], debug=True)
    rec.update(online_s=t.s, runtime_s=res.runtime_seconds, plan=list(res.plan), settings=kw)
    save(lake, "Matryoshka" + (" (category indicators)" if category_indicators else ""),
         added_columns(lake, res.table, s["key"]), rec)


# ------------------------------------------------------------------ the baselines

def common_kwargs(lake: str, system: str) -> dict:
    s = SPECS[lake]
    return dict(join_paths_df_path=f"/q/{lake}/jp_{system}.csv", query_table_path=str(qpath(lake)),
                base_node_id=s["query_table"], query_column_name=s["key"], target_column_name=s["target"],
                features=features(s), data_lake_path=f"/lakes/{lake}", lake_table_sep=",", budget_seconds=BUDGET)


RAW_KEY_LAKES = {"school"}  # lakes whose prepared key differs in case from the lake's (01m015 against 01M015)


def _patch_lsh_raw_keys(lake: str) -> None:
    """The paper's query preparation (process_key) lowercases the key; school's lake keeps DBN upper case, and the LSH
    discovery (AurumJoinDiscovery.find_joinable_tables: MinHash + exact containment) is case-sensitive, so it finds
    no join. The systems' joins normalize both sides with process_key already; only the discovery is affected. Fix:
    on these lakes the discovery reads the query key's values from the raw query table (original case); its output
    (column names, join paths) is unchanged."""
    import polars as pl
    from baselines.discovery import aurum_join_discovery as ajd
    original = ajd.AurumJoinDiscovery.find_joinable_tables
    if getattr(original, "_patched", False):
        return
    raw = str(Q / lake / f"raw_{SPECS[lake]['query_table']}")

    def find_joinable_tables(self, query_table_path, *a, **kw):
        read = pl.read_csv

        def read_raw(path, *ra, **rk):
            return read(raw if str(path) == str(query_table_path) else path, *ra, **rk)
        ajd.pl.read_csv = read_raw
        try:
            return original(self, query_table_path, *a, **kw)
        finally:
            ajd.pl.read_csv = read
    find_joinable_tables._patched = True
    ajd.AurumJoinDiscovery.find_joinable_tables = find_joinable_tables


def run_adapter(lake: str, system: str, cls_path: str, kwargs: dict) -> None:
    import importlib
    if lake in RAW_KEY_LAKES:
        _patch_lsh_raw_keys(lake)
    mod, cls = cls_path.split(":")
    rec = {"offline_s": lsh_seconds(lake), "params": {k: v for k, v in kwargs.items() if k != "query_table"}}
    try:
        with Timer() as t:
            out = getattr(importlib.import_module(mod), cls)().run(**kwargs)
        if isinstance(out, tuple):
            table, fetch, augment, plan = out
            rec.update(online_s=fetch, materialize_s=augment, wall_s=t.s, plan=list(plan))
        else:  # COCOA's adapter returns the enriched table only
            table = out
            rec.update(wall_s=t.s)
        added = added_columns(lake, table, SPECS[lake]["key"])
    except Exception as e:  # recorded, not hidden: the comparison reports failures
        rec.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        added = None
        print(rec["traceback"], flush=True)
    save(lake, system, added, rec)


def arda(lake):
    run_adapter(lake, "ARDA", "baselines.augmenters.arda:ArdaAugmenter",
                {**common_kwargs(lake, "arda"), "sample_size": 3000,
                 "regression": SPECS[lake].get("task") == "regression"})


def _patch_autofeat_redundancy():
    """AutoFeat's RelevanceRedundancy.measure_redundancy indexes with np.array(selected_features_int); before any
    feature is selected (a query table holding only its key) that is an empty float array and numpy raises
    IndexError, and the mRMR term divides by the number of selected features (0). With nothing selected, mRMR's
    score is the relevance alone (its first step); the rest of the function is unchanged."""
    import numpy as np
    from sklearn.preprocessing import KBinsDiscretizer
    from baselines.augmenters.autofeat_utils.autofeat_pipeline.join_path_feature_selection import RelevanceRedundancy
    original = RelevanceRedundancy.measure_redundancy
    if getattr(original, "_patched", False):
        return

    def measure_redundancy(self, dataframe, selected_features, relevant_features, target_column):
        if any(v in selected_features for v in dataframe.columns):
            return original(self, dataframe, selected_features, relevant_features, target_column)
        new_features_int = [i for i, v in enumerate(dataframe.columns) if v in relevant_features]
        if not new_features_int:
            return []
        try:
            discr = KBinsDiscretizer(strategy="uniform", encode="ordinal", random_state=42).fit_transform(dataframe)
        except ValueError:
            discr = dataframe
        scores = np.apply_along_axis(self.cached_mutual_information, 0,
                                     np.array(discr)[:, np.array(new_features_int, dtype=int)], target_column)
        if np.all(np.array(scores) == 0):
            return []
        mx, mn = np.max(scores), np.min(scores)
        norm = (scores - mn) / mn if mx == mn else (scores - mn) / (mx - mn)
        named = zip(np.array(dataframe.columns)[np.array(new_features_int, dtype=int)], norm)
        return sorted([(n, v) for n, v in named if v > 0], key=lambda x: x[1], reverse=True)

    measure_redundancy._patched = True
    RelevanceRedundancy.measure_redundancy = measure_redundancy


def drop_query_copy(lake):
    """AutoFeat's adapter writes the query table (target included) into the lake folder (autofeat.py:63, its join
    graph needs it there). Left there, every index built afterwards (Matryoshka, QCR, COCOA) holds the target as a
    lake column; the LSH-based systems exclude it by name. Removed before every step and after AutoFeat."""
    copy = LAKES / lake / SPECS[lake]["query_table"]
    if copy.exists():
        copy.unlink()
        print(f"[{lake}] removed the query-table copy {copy}", flush=True)


def _patch_autofeat_join_paths():
    """AutoFeat's evaluate_join_paths.create_join_tree returns a table one hop from the base table as the list
    [base, from_column, to_column, table], and join_from_path passes that list to get_df_with_prefix as a table id,
    which fails (the exception is swallowed): every table joined directly to the query table is left out of the
    evaluation (with one lake table, nothing is ever evaluated). The fix passes the table, the list's last element;
    the rest of join_from_path is unchanged."""
    from baselines.augmenters.autofeat_utils.autofeat_pipeline import evaluate_join_paths as ejp
    original = ejp.join_from_path
    if getattr(original, "_patched", False):
        return

    def join_from_path(path, *args, **kwargs):
        flat = list(dict.fromkeys(p[-1] if isinstance(p, list) else p for p in path))
        base = args[4] if len(args) > 4 else kwargs.get("base_node")
        if base not in flat:  # join_from_path removes the base table from the path
            flat.insert(0, base)
        return original(flat, *args, **kwargs)

    join_from_path._patched = True
    ejp.join_from_path = join_from_path


def _patch_ridge_n_iter():
    """AutoGluon's LinearModel reads model.n_iter_ after fitting; scikit-learn 1.7's Ridge does not set it for its
    direct solvers, so every regression fit fails ("'Ridge' object has no attribute 'n_iter_'"). None is what
    AutoGluon expects when there is no iteration count."""
    import importlib
    import sklearn.linear_model
    importlib.import_module("baselines.augmenters.autofeat")  # enables scikit-learn-intelex, which swaps in its Ridge
    classes = {sklearn.linear_model.Ridge, importlib.import_module("sklearn.linear_model._ridge").Ridge}
    for mod in ("sklearnex.linear_model", "daal4py.sklearn.linear_model"):
        try:
            classes.add(importlib.import_module(mod).Ridge)
        except (ImportError, AttributeError):
            pass
    for cls in classes:
        if getattr(cls.fit, "_patched", False):
            continue

        def fit(self, *args, _original=cls.fit, **kwargs):
            out = _original(self, *args, **kwargs)
            if not hasattr(self, "n_iter_"):
                self.n_iter_ = None
            return out

        fit._patched = True
        cls.fit = fit


def autofeat(lake):
    _patch_autofeat_redundancy()
    _patch_ridge_n_iter()
    _patch_autofeat_join_paths()
    kw = common_kwargs(lake, "autofeat")
    kw.pop("query_table_path")
    s = SPECS[lake]
    if s.get("task") == "regression":
        problem = "regression"
    else:  # AutoGluon's binary label cleaner rejects more than two classes (students, dry_beans, ...)
        problem = "binary" if query(lake)[s["target"]].n_unique() <= 2 else "multiclass"
    try:
        run_adapter(lake, "AutoFeat", "baselines.augmenters.autofeat:AutofeatAugmenter",
                    {**kw, "base_table_sep": ",", "problem_type": problem})
    finally:
        drop_query_copy(lake)


def kitana(lake):
    run_adapter(lake, "Kitana", "baselines.augmenters.kitana:KitanaAugmenter",
                {**common_kwargs(lake, "kitana"), "buyer_sep": ",", "splits_path": f"/q/{lake}/splits.json"})


def _drop_tables(names) -> None:
    """QCR's and COCOA's indexes append to their tables: drop them first, or a rebuilt lake keeps its old entries"""
    import os
    try:
        import psycopg
    except ImportError:
        import psycopg2 as psycopg
    with psycopg.connect(os.environ["MATRYOSHKA_DSN"]) as conn:
        with conn.cursor() as cur:
            for n in names:
                cur.execute(f'DROP TABLE IF EXISTS "{n}"')
        conn.commit()


def index_qcr(lake):
    from baselines.augmenters.qcr_index import QcrIndex
    _drop_tables([f"ab_{lake}_qcr_index"])
    with Timer() as t:
        QcrIndex(data_dir=str(LAKES / lake), qcr_table_name=f"ab_{lake}_qcr_index", max_workers=1, batch_size=1).index_lake(0)
    record_index(lake, "qcr", t.s)


def qcr(lake):
    """QCR is regression-only (paper); the binary target is given to it as 0/1 (our adaptation)"""
    import polars as pl
    s = SPECS[lake]
    q = query(lake).with_columns(pl.col(s["target"]).cast(pl.Float64))
    kw = dict(top_k=20, budget_seconds=BUDGET, query_column_name=s["key"], target_column_name=s["target"],
              qcr_table_name=f"ab_{lake}_qcr_index", data_lake_path=f"/lakes/{lake}", query_table=q, lake_table_sep=",")
    name = "QCR" if s.get("task") == "regression" else "QCR (0-1 target)"  # regression: its own setting
    run_adapter_offline(lake, name, "baselines.augmenters.qcr:QcrAugmenter", kw, index_seconds(lake, "qcr"))


COCOA_NAMES = ["main_tokenized", "ordered_index", "distinct_tokens", "max_column"]


def index_cocoa(lake):
    import zipfile
    from baselines.augmenters.cocoa_index import CocoaIndex
    names = {k: f"ab_{lake}_cocoa_{k}" for k in COCOA_NAMES}
    _drop_tables(names.values())
    archive = AUG / "zips" / f"{lake}.zip"  # COCOA's index reads only zip / tar archives (not timed)
    if True:  # rebuilt every time, so it holds the lake as it is now
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, "w") as z:
            for f in sorted((LAKES / lake).glob("*.csv")):
                z.write(f, f.name)
    with Timer() as t:
        CocoaIndex(data_dir=str(archive), main_tokenized_table_name=names["main_tokenized"],
                   ordered_index_table_name=names["ordered_index"], distinct_tokens_table_name=names["distinct_tokens"],
                   max_column_table_name=names["max_column"], max_workers=1, batch_size=1).index_lake(0)
    record_index(lake, "cocoa", t.s)


def cocoa(lake):
    s = SPECS[lake]
    names = {k: f"ab_{lake}_cocoa_{k}" for k in COCOA_NAMES}
    kw = dict(distinct_tokens_table=names["distinct_tokens"], main_tokenized_table=names["main_tokenized"],
              max_column_table=names["max_column"], order_index_table=names["ordered_index"],
              query_table_path=str(qpath(lake)), query_column=s["key"], target_column=s["target"],
              **COCOA_DEFAULTS)
    run_adapter_offline(lake, "COCOA", "baselines.augmenters.cocoa:CocoaAugmenter", kw, index_seconds(lake, "cocoa"))


COCOA_DEFAULTS = dict(top_k_joinable=20, top_k_correlated=20)  # cocoa-system has no defaults: the paper's top_k 20


def run_adapter_offline(lake, system, cls_path, kw, offline):
    run_adapter(lake, system, cls_path, kw)
    p = RES / lake / f"{system}.json"
    rec = json.loads(p.read_text())
    rec["offline_s"] = offline
    p.write_text(json.dumps(rec, indent=1, default=str))


def metam(lake):
    """METAM (its own driver's defaults: epsilon 0.05, theta 0.90, uninfo 0); see metam_all_paths.py"""
    from metam_all_paths import run_metam_lake
    rec = {"offline_s": lsh_seconds(lake)}
    try:
        table, online, plan, params = run_metam_lake(lake, SPECS[lake], BUDGET)
        rec.update(online_s=online, materialize_s=0.0, plan=plan, params=params)
        added = added_columns(lake, table, SPECS[lake]["key"])
    except Exception as e:
        rec.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        added = None
        print(rec["traceback"], flush=True)
    save(lake, "METAM", added, rec)


STEPS = dict(prepare=prepare, lsh=lsh, index_matryoshka=index_matryoshka, matryoshka=matryoshka,
             index_matryoshka_ci=lambda l: index_matryoshka(l, True), matryoshka_ci=lambda l: matryoshka(l, True),
             arda=arda, autofeat=autofeat, kitana=kitana, index_qcr=index_qcr, qcr=qcr,
             index_cocoa=index_cocoa, cocoa=cocoa, metam=metam)
OFFLINE = {"prepare", "lsh", "index_matryoshka", "index_matryoshka_ci", "index_qcr", "index_cocoa"}


def lake_size(lake: str) -> int:
    return sum(f.stat().st_size for f in (LAKES / lake).glob("*.csv"))


def timed_out_on_smaller(step: str, lake: str) -> str | None:
    """the smaller lake (by size on disk) on which `step` timed out: killed, or stopped by its 300 s budget
    (within one family: the original lakes, or the true-join lakes <lake>_tj). Not for the DIADA tables (diada_*):
    they are unrelated datasets, not growing versions of one lake, and each run is bounded by the budget anyway"""
    if lake.startswith("diada_"):
        return None
    for other in RES.iterdir():
        if other.is_dir() and other.name != lake and (LAKES / other.name).exists()                 and other.name.endswith("_tj") == lake.endswith("_tj")                 and other.name.startswith("diada_") == lake.startswith("diada_")                 and lake_size(other.name) < lake_size(lake) and (other / f"_timeout_{step}.json").exists():
            return other.name
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=list(STEPS))
    ap.add_argument("--lakes", nargs="+", default=ORDER)
    a = ap.parse_args()
    for step in a.steps:
        for lake in a.lakes:
            print(f"== {step} {lake}", flush=True)
            if step not in OFFLINE:
                smaller = timed_out_on_smaller(step, lake)
                if smaller:  # the rule: a system that timed out on a lake is not run on bigger ones
                    (RES / lake).mkdir(parents=True, exist_ok=True)
                    (RES / lake / f"_skipped_{step}.json").write_text(json.dumps({"step": step, "timed_out_on": smaller}))
                    print(f"[{lake}] {step} skipped: timed out on {smaller}", flush=True)
                    continue
            drop_query_copy(lake)
            t = time.perf_counter()
            STEPS[step](lake)
            if step not in OFFLINE and time.perf_counter() - t >= BUDGET:  # it ran to its budget
                (RES / lake / f"_timeout_{step}.json").write_text(json.dumps(
                    {"step": step, "error": f"timeout: ran to the {BUDGET:.0f} s budget", "seconds": time.perf_counter() - t}))


if __name__ == "__main__":
    main()
