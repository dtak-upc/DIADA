"""
Sweep of the knobs that decide what a target receives (organize_eval.py's protocol, original target, 5 splits, graph on
all rows), to find settings that lower the noise models get without losing accuracy:

  margin          prune.py: a link goes if one column explains more than 1 - margin of it (0.2 = 80%, 0.35, 0.5)
  explainers      prune.py: explainers tried per link (3, 10)
  copy weight     organize.py C_COPY: the cost of a duplicated column against a noise column (0.5, 1, 2)
Served: the pruned base design's tables containing the target (0-hop). References: whole table, neighbours, base
0-hop (no pruning). Measures as organize_eval.fit: accuracy, features, unused, irrelevant / redundant (grouped
shuffles), training time; plus pruning and organizing time.
Writes /res/organize_eval/sweep_runs.csv and sweep_summary.csv.
Run in the augbench image:  python /diada/explorations/organize_sweep.py credit_tj steel_tj ...
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "augbench"))
from organize_eval import OUT, SPLITS, classification, fit, wide  # noqa: E402

MARGINS, EXPLAINERS, COPY_WEIGHTS = [0.2, 0.35, 0.5], [3, 10], [0.5, 1.0, 2.0]


def run(lake: str) -> list:
    import organize as O
    from compose_diada import SPECS, labelled
    from edge_strength import strength
    from matryoshka.evaluation import detect_target_leakage
    from prune import prune
    target = SPECS[lake]["target"]
    data, _ = wide(lake)
    data = data.drop(columns=detect_target_leakage(data, target, "classification"))
    cols = list(data.columns)
    codes = labelled(data)
    t = time.perf_counter()
    edges, _ = strength(data, codes, max_size=3)
    diada_s = time.perf_counter() - t
    g = O.Graph(cols, edges)
    sets = {("whole", "", "", ""): (sorted(set(cols) - {target}), 0.0, 0.0, len(g.z)),
            ("neighbours", "", "", ""): (sorted(g.N[target]), 0.0, 0.0, len(g.z))}
    O.C_COPY = 1.0
    tables, sec = O.organize(g, False)
    sets[("base 0-hop", "", "", "")] = (sorted(O.served(tables, target)), 0.0, sec, len(g.z))
    for m, k in itertools.product(MARGINS, EXPLAINERS):
        pedges, st = prune(edges, codes, margin=m, max_explainers=k)
        gp = O.Graph(cols, pedges)
        for c in COPY_WEIGHTS:
            O.C_COPY = c
            tables, sec = O.organize(gp, False)
            sets[("pruned 0-hop", m, k, c)] = (sorted(O.served(tables, target)), st["seconds"], sec, len(gp.z))
        print(f"[{lake}] margin {m} explainers {k}: {st['removed']} of {st['links']} links removed, {st['seconds']:.1f} s",
              flush=True)
    O.C_COPY = 1.0
    rows = []
    clf = classification(data[target])
    for split in range(SPLITS):
        rng = np.random.default_rng(split)
        idx = rng.permutation(len(data))
        cut = int(0.8 * len(data))
        train, test = data.iloc[idx[:cut]].reset_index(drop=True), data.iloc[idx[cut:]].reset_index(drop=True)
        done = {}
        for (cfg, m, k, c), (feats, prune_s, org_s, links) in sets.items():
            key = tuple(feats)
            if key not in done:
                done[key] = fit(train, test, target, feats, clf)
            score, fit_s, zero, unused, groups, irrelevant, redundant = done[key]
            rows.append(dict(lake=lake, split=split, config=cfg, margin=m, explainers=k, copy_weight=c, links=links,
                             features=len(feats), score=score, fit_s=fit_s, unused=unused, groups=groups,
                             irrelevant=irrelevant, redundant=redundant, diada_s=diada_s, prune_s=prune_s, organize_s=org_s))
        print(f"[{lake}] split {split} done ({len(done)} distinct feature sets)", flush=True)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r for lake in sys.argv[1:] for r in run(lake)])
    df.to_csv(OUT / "sweep_runs.csv", index=False)
    whole = df[df.config == "whole"].set_index(["lake", "split"]).score
    df["vs_whole"] = df.score - df.set_index(["lake", "split"]).index.map(whole).values
    s = df.groupby(["lake", "config", "margin", "explainers", "copy_weight"], sort=False, dropna=False).agg(
        links=("links", "first"), score=("score", "mean"), vs_whole=("vs_whole", "mean"), features=("features", "mean"),
        unused=("unused", "mean"), irrelevant=("irrelevant", "mean"), redundant=("redundant", "mean"),
        fit_s=("fit_s", "mean"), prune_s=("prune_s", "first"), organize_s=("organize_s", "first")).reset_index()
    s.to_csv(OUT / "sweep_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
