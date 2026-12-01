"""
DUST on the kinds benchmark, with the setup of bench/dust_baseline.py (DUST's code and fine-tuned checkpoint, CPU,
main.py's settings): a lake of the main candidates of one base table, randomly sampled to 10000 rows (seed 42), the
query sampled to 100 rows.

Two readings per candidate:
  enrichment  how often DUST's k rows come from it, relative to its share of the lake (1 = chance)
  distance    mean cosine distance of its sampled rows to the nearest query row, the signal DUST ranks by

Run with:  python extensions/union_search/kinds/dust_baseline.py [seed]             (tables of generate_bases.BASES)
           python extensions/union_search/kinds/dust_baseline.py [seed] holdout     (the v2 hold-out tables)
Writes extensions/union_search/kinds/results/dust/<base>_<seed>.csv
"""

from __future__ import annotations

import os
import random
import sys
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results" / "dust"
THREADS, PROCESSES, BATCH = 5, 2, 128  # smaller batches than main.py's 1000: same embeddings, far less memory
KS = (100, 500)


def job(args):
    base, seed, strict = args
    out = RES / f"{base}_{seed}.csv"
    if out.exists():
        return
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import pairwise_distances

    torch.set_num_threads(THREADS)
    sys.path[:0] = [str(HERE.parent), str(HERE)]
    import dust_on_toy as dt
    from generate import KINDS, build

    r = build(base, seed, hard=False, strict=strict)
    if r is None:
        return
    model, tokenizer = dt.load_model()
    names = list(r["cands"])
    lake_text, lake_src = [], []
    for c in names:
        text = dt.utl.SerializeTable(r["cands"][c])
        lake_text += text
        lake_src += [c] * len(text)
    lake_src = np.array(lake_src)
    q_text = dt.utl.SerializeTable(r["q"])
    random.seed(dt.SEED)
    lake_ids = random.sample(range(len(lake_text)), min(dt.S_DICT_MAX, len(lake_text)))
    random.seed(dt.SEED)
    q_ids = random.sample(range(len(q_text)), dt.Q_DICT_MAX)
    t0 = time.time()
    lake_emb = dt.utl.EmbedTuples([lake_text[i] for i in lake_ids], model, "dust", tokenizer, BATCH)
    q_emb = dt.utl.EmbedTuples([q_text[j] for j in q_ids], model, "dust", tokenizer, BATCH)
    embed_s = time.time() - t0
    src = lake_src[lake_ids]
    near = pairwise_distances(np.array(lake_emb), np.array(q_emb), metric="cosine").min(axis=1)
    S_dict = dict(zip(lake_ids, lake_emb))
    q_dict = {len(lake_text) + j: e for j, e in zip(q_ids, q_emb)}
    share = pd.Series(src).value_counts(normalize=True)
    rows = []
    for k in KS:
        t1 = time.time()
        chosen, _, _, _ = dt.div_utl.our_algorithm(
            embedding_dict=S_dict, query_dict=q_dict, k=k, method="hierarchical", metric="cosine", linkage="average",
            lmda=0.7, strategy="min", normalize=True, max_metric=False, compute_metric=False, s_dict_max=dt.PRUNE_MAX)
        select_s = time.time() - t1
        picked = pd.Series(lake_src[list(chosen)]).value_counts()
        for c in names:
            rows.append(dict(base=base, seed=seed, candidate=c, truth=KINDS[c], k=k, lake_rows=int((src == c).sum()),
                             picked=int(picked.get(c, 0)), enrichment=picked.get(c, 0) / (k * share.get(c, np.nan)),
                             distance=float(near[src == c].mean()), embed_s=round(embed_s), select_s=round(select_s)))
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{base} seed {seed}: embed {embed_s:.0f} s, select {select_s:.0f} s", flush=True)


def run_one(base, seed, strict):
    """Each table in its own process, so that a crash loses one table and hangs nothing."""
    code = subprocess.run([sys.executable, __file__, "one", base, str(seed), str(int(strict))]).returncode
    print(f"{base} seed {seed}: exit {code}", flush=True)
    return code


def main():
    from generate_bases import BASES
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    strict = len(sys.argv) > 2 and sys.argv[2] == "holdout"
    if strict:
        BASES = ["mice_protein", "students", "jannis", "drive_diagnosis", "miniboone"]
    RES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(PROCESSES) as pool:
        list(pool.map(lambda b: run_one(b, seed, strict), BASES))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        job((sys.argv[2], int(sys.argv[3]), bool(int(sys.argv[4]))))
    else:
        main()
