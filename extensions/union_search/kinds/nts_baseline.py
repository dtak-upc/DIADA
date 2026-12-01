"""
Novel Table Search (Kassaie & Miller, ICDE 2026) on the kinds benchmark: the table score of its main system, ANTs,
with the authors' own code (external/NTS, github.com/Besatkassaie/NTS): TextProcessor for values and columns,
Penalized_Search.get_column_based_lexical_distance for each aligned column, then
    score = sum over aligned columns of lex_distance ** b * sem_sim
Settings are the paper's: domain threshold s = 10, b = 4 (b = 1 and 5 reported as well).

Not reproduced: sem_sim, the cosine of Starmie column embeddings, needs a Starmie model fine-tuned on the lake and the
repository has no checkpoint. Here sem_sim = 1. Columns are aligned identically by construction, so sem_sim should be
close to 1 for all candidates, but a real Starmie could differ somewhat, for instance on the shuffled table.

Modules the scoring path never calls (mlflow, munkres, the searchers) are replaced by stubs; Penalized_Search is built
without its __init__, which only reads a corpus from disk.

Run with:  python extensions/union_search/kinds/nts_baseline.py
Writes extensions/union_search/kinds/results/nts_strict.csv  (the benchmark of the second version: seen and hold-out tables)
"""

from __future__ import annotations

import os
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
NTS = HERE.parent / "external" / "NTS"
sys.path[:0] = [str(HERE)]
SEEDS = range(5)
BS = (1, 4, 5)
DSIZE = 10


def scorer():
    for name, attrs in {"naive_search_Novelty": {"NaiveSearcherNovelty": object}, "test_naive_search_Novelty": {},
                        "GMC_search": {"GMC_Search": object}}.items():
        stub = types.ModuleType(name)
        stub.__dict__.update(attrs)
        sys.modules.setdefault(name, stub)
    sys.path[:0] = [str(NTS)]
    sys.path.append(str(HERE.parent / "external" / "pydeps"))
    from Penalized_search import Penalized_Search
    from process_column import TextProcessor
    s = object.__new__(Penalized_Search)
    s.dsize = DSIZE
    return s, TextProcessor()


def processed(t, tp):
    """As test_naive_search_Novelty.getProcessedTables does with tokenize = bot = 1: lists of processed values, and bags of tokens."""
    raw = [[str(c)] + t[c].astype(str).tolist() for c in t.columns]  # the reader keeps the header among the values
    lol = [tp.process(col) for col in raw]
    return lol, tp.columnsToBagOfTokens([set(col) for col in lol])


def job(args):
    from generate import HARD, KINDS, build
    base, seed = args
    r = build(base, seed, strict=True)
    if r is None:
        return []
    s, tp = scorer()
    lol, los = {}, {}
    lol["Q"], los["Q"] = processed(r["q"], tp)
    for c, t in r["cands"].items():
        lol[c], los[c] = processed(t, tp)
    s.table_raw_lol_proccessed, s.table_raw_proccessed_los = lol, los
    n = len(r["schema"])
    s.alignment_data = pd.DataFrame([dict(query_table_name="Q", dl_table_name=c, dl_column=i, **{"query_column#": i})
                                     for c in r["cands"] for i in range(n)])
    rows = []
    for c in r["cands"]:
        d = s.get_column_based_lexical_distance("Q", c)["lex_distance"].astype(float)
        row = dict(base=base, seed=seed, candidate=c, truth={**KINDS, **HARD}[c], hard=c in HARD)
        row.update({f"score_b{b}": float((d ** b).sum()) for b in BS})
        rows.append(row)
    print(f"{base} seed {seed}", flush=True)
    return rows


def main():
    from generate import DEV, HOLDOUT, TEST
    BASES = DEV + TEST + HOLDOUT
    os.makedirs(HERE / "results", exist_ok=True)
    with Pool(4) as pool:
        res = pool.map(job, [(b, s) for b in BASES for s in SEEDS], chunksize=1)
    out = pd.DataFrame([x for r in res for x in r])
    out.to_csv(HERE / "results" / "nts_strict.csv", index=False)
    print(out[~out.hard].pivot_table(index="candidate", columns="base", values="score_b4").round(2).to_string())


if __name__ == "__main__":
    main()
