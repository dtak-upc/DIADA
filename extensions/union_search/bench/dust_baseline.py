"""
DUST as a baseline on the benchmark, with the setup of dust_on_toy.py (DUST's code and fine-tuned
checkpoint, CPU, main.py's settings): per base table, a lake of all candidate tables, randomly sampled to
10000 rows (seed 42), the query sampled to 100 rows; only the sampled rows are embedded, as main.py does.
DUST returns k rows; per candidate we report how many of them it picked relative to the candidate's
share of the lake (enrichment: 1 = as often as chance).

Run with:  python extensions/union_search/bench/dust_baseline.py
Writes extensions/union_search/bench/results/dust_selection.csv
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).parent
sys.path.insert(0, str(BENCH.parent))
import dust_on_toy as dt  # noqa: E402  (sets up DUST's code and the stubs)

DATA, RES = BENCH / "data", BENCH / "results"
KS = (100, 500)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    model, tokenizer = dt.load_model()
    rows = []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        meta = json.loads((d / "truth.json").read_text())
        names = list(meta["candidates"])
        lake_text, lake_src = [], []
        for c in names:
            text = dt.utl.SerializeTable(pd.read_csv(d / "cand" / f"{c}.csv"))
            lake_text += text
            lake_src += [c] * len(text)
        lake_src = np.array(lake_src)
        q_text = dt.utl.SerializeTable(pd.read_csv(d / "Q.csv"))
        random.seed(dt.SEED)
        lake_ids = random.sample(range(len(lake_text)), min(dt.S_DICT_MAX, len(lake_text)))
        random.seed(dt.SEED)
        q_ids = random.sample(range(len(q_text)), dt.Q_DICT_MAX)
        t0 = time.time()
        lake_emb = dt.utl.EmbedTuples([lake_text[i] for i in lake_ids], model, "dust", tokenizer, 1000)
        q_emb = dt.utl.EmbedTuples([q_text[j] for j in q_ids], model, "dust", tokenizer, 1000)
        embed_s = time.time() - t0
        S_dict = dict(zip(lake_ids, lake_emb))
        q_dict = {len(lake_text) + j: e for j, e in zip(q_ids, q_emb)}
        share = pd.Series(lake_src[lake_ids]).value_counts(normalize=True)
        print(f"{d.name}: embedded {len(lake_ids) + len(q_ids)} rows in {embed_s:.0f} s")
        for k in KS:
            t1 = time.time()
            chosen, _, _, _ = dt.div_utl.our_algorithm(
                embedding_dict=S_dict, query_dict=q_dict, k=k, method="hierarchical", metric="cosine",
                linkage="average", lmda=0.7, strategy="min", normalize=True, max_metric=False,
                compute_metric=False, s_dict_max=dt.PRUNE_MAX)
            sel_s = time.time() - t1
            picked = pd.Series(lake_src[list(chosen)]).value_counts()
            for c in names:
                rows.append({"base": d.name, "candidate": c, "k": k, "lake_rows": int((lake_src[lake_ids] == c).sum()),
                             "picked": int(picked.get(c, 0)), "enrichment": picked.get(c, 0) / (k * share.get(c, np.nan)),
                             "embed_s": round(embed_s), "select_s": round(sel_s)})
            print(f"  k={k}: " + ", ".join(f"{c} {picked.get(c, 0) / (k * share[c]):.2f}" for c in names))
        pd.DataFrame(rows).to_csv(RES / "dust_selection.csv", index=False)


if __name__ == "__main__":
    main()
