"""
DUST (Khatiwada, Shraga, Miller, EDBT 2026) on the toy union candidates of toy_union.py (seed 0).

DUST's own code from external/dust (github.com/northeastern-datalab/dust, MIT), with its fine-tuned tuple
model (out_model/tus_finetune_roberta, from the authors' Drive folder), run on CPU:
  - rows serialised with utilities.SerializeRow ("[CLS] col value [SEP] col value ... [SEP]"),
  - embedded with utilities.EmbedTuples (frozen roberta-base + DUST's two trained layers),
  - selected with div_utilities.our_algorithm, with the settings of diversity_algorithms/main.py:
    lake of all candidate rows, randomly sampled to 10000 rows and the query to 100 (seed 42), pruning
    to the 2500 rows farthest from the lake's mean, hierarchical clustering (average, cosine) into 2k
    clusters, medoids ranked by their distance to the nearest query row (farthest first), top k.
Differences from main.py: model.eval() (main.py leaves DUST's dropout layer on, so its embeddings are
random), weights loaded with torch.load(weights_only=True), no GPU / DataParallel, and three imports DUST
never uses on this path (sentence_transformers, pympler, bkmeans) replaced by stubs.

Two readings:
  1. which candidate tables DUST's k selected rows come from (k = 100 and 500), and how many of each
     survive the pruning step;
  2. per candidate, the distance of each of its rows to the nearest query row (all 3000), the signal DUST
     ranks by: mean, median, and the share of rows farther than the 90th percentile of T1's distances.

Run with:  python extensions/union_search/dust_on_toy.py
Writes extensions/union_search/out/{dust_selection.csv, dust_distances.csv}
"""

from __future__ import annotations

import random
import sys
import time
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import pairwise_distances  # noqa: E402
from transformers import RobertaModel, RobertaTokenizerFast  # noqa: E402

HERE = Path(__file__).parent
DUST = HERE / "external" / "dust"
CKPT = DUST / "out_model" / "tus_finetune_roberta" / "checkpoints" / "best-checkpoint.pt"

for name, attrs in {"sentence_transformers": {"SentenceTransformer": object},
                    "pympler": {"asizeof": types.SimpleNamespace(asizeof=lambda obj: 0)},
                    "bkmeans": {"BKMeans": object}}.items():
    stub = types.ModuleType(name)
    stub.__dict__.update(attrs)
    sys.modules.setdefault(name, stub)
sys.path[:0] = [str(HERE), str(DUST), str(DUST / "diversity_algorithms")]

import div_utilities as div_utl  # noqa: E402
import utilities as utl  # noqa: E402
from model_classes import BertClassifier  # noqa: E402
from toy_union import OUT, candidates, flats  # noqa: E402

S_DICT_MAX, Q_DICT_MAX, PRUNE_MAX, SEED = 10000, 100, 2500, 42
KS = (100, 500)


def load_model():
    tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
    model = BertClassifier(RobertaModel.from_pretrained("roberta-base"), num_labels=2, hidden_size=768, output_size=768)
    state = torch.load(CKPT, map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"checkpoint loaded: {len(state)} tensors, missing {missing}, unexpected {unexpected}")
    model.eval()
    return model, tokenizer


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    q = flats(rng)
    cands = candidates(rng)
    model, tokenizer = load_model()

    # serialise and embed every row once
    t0 = time.time()
    q_text = utl.SerializeTable(q)
    print("example row:", q_text[0])
    q_emb = np.array(utl.EmbedTuples(q_text, model, "dust", tokenizer, 1000))
    lake_text, lake_src, lake_emb = [], [], []
    for name, t in cands.items():
        text = utl.SerializeTable(t)
        lake_text += text
        lake_src += [name] * len(text)
        lake_emb.append(np.array(utl.EmbedTuples(text, model, "dust", tokenizer, 1000)))
        print(f"embedded {name}: {len(text)} rows, {time.time() - t0:.0f} s")
    lake_emb = np.vstack(lake_emb)
    lake_src = np.array(lake_src)
    embed_time = time.time() - t0

    # reading 2: distance of each candidate row to its nearest query row
    nearest = pairwise_distances(lake_emb, q_emb, metric="cosine").min(axis=1)
    p90 = np.percentile(nearest[lake_src == "T1_same"], 90)
    dist_rows = [{"candidate": c, "rows": int((lake_src == c).sum()), "mean": nearest[lake_src == c].mean(),
                  "median": np.median(nearest[lake_src == c]),
                  "share_beyond_T1_p90": (nearest[lake_src == c] > p90).mean()} for c in cands]
    dist = pd.DataFrame(dist_rows)
    print("\ndistance to the nearest query row (cosine), per candidate:")
    print(dist.round(4).to_string(index=False))

    # reading 1: DUST's selection on the lake of all candidates, settings of main.py
    random.seed(SEED)
    lake_ids = list(range(len(lake_text)))
    if len(lake_ids) > S_DICT_MAX:
        lake_ids = random.sample(lake_ids, S_DICT_MAX)
    random.seed(SEED)
    q_ids = random.sample(range(len(q_text)), Q_DICT_MAX)
    S_dict = {i: lake_emb[i] for i in lake_ids}
    q_dict = {len(lake_text) + j: q_emb[j] for j in q_ids}
    pruned = div_utl.prune_candidate_tuples(S_dict, PRUNE_MAX)
    sel_rows = [{"stage": "lake sample", **pd.Series(lake_src[lake_ids]).value_counts().to_dict()},
                {"stage": "after pruning", **pd.Series(lake_src[list(pruned)]).value_counts().to_dict()}]
    for k in KS:
        t1 = time.time()
        chosen, _, _, _ = div_utl.our_algorithm(embedding_dict=S_dict, query_dict=q_dict, k=k, method="hierarchical",
                                                metric="cosine", linkage="average", lmda=0.7, strategy="min",
                                                normalize=True, max_metric=False, compute_metric=False,
                                                s_dict_max=PRUNE_MAX)
        sel_rows.append({"stage": f"selected k={k} ({time.time() - t1:.0f} s)",
                         **pd.Series(lake_src[list(chosen)]).value_counts().to_dict()})
        if k == KS[0]:
            print(f"\nfirst 10 of the k={k} selected rows:")
            for i in list(chosen)[:10]:
                print(f"  {lake_src[i]:13s} {lake_text[i]}")
    sel = pd.DataFrame(sel_rows).fillna(0).set_index("stage")[list(cands)].astype(int)
    print(f"\nrows per candidate at each stage (embedding took {embed_time:.0f} s):")
    print(sel.to_string())
    dist.to_csv(OUT / "dust_distances.csv", index=False)
    sel.to_csv(OUT / "dust_selection.csv")


if __name__ == "__main__":
    main()
