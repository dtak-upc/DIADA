"""
Why does the model ignore so many of the columns DIADA links to the target? For the "neighbours" configuration of
organize_eval.py (the target's directly linked columns; graph on all rows; the same wide tables, leakage check and
5 splits), every column sent is classified:

  used        permutation importance > 0.001 in the model on all neighbours (LightGBM, organize_eval.PARAMS)
  alone       accuracy of a model on that column alone, minus the majority-class accuracy (> 0.01: predictive alone)
  unused and predictive alone      redundant: the others carry its information (transitivity / triangles)
  unused and not predictive alone  weak: the dependency is real for DIADA but too weak to help (threshold)
Also: the column's DIADA score with the target, and its strongest link to a column the model uses.

Writes /res/organize_eval/useless_diagnosis.csv (one row per lake, split and column).
Run in the augbench image:  python /diada/explorations/useless_diagnosis.py credit_tj steel_tj ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "augbench"))
from organize_eval import OUT, PARAMS, PERM_REPEATS, PERM_ROWS, SPLITS, UNUSED, wide  # noqa: E402

ALONE = 0.01


def run(lake: str) -> list:
    import lightgbm as lgb
    import organize as O
    from compose_diada import SPECS, labelled
    from edge_strength import strength
    from matryoshka.evaluation import detect_target_leakage
    from sklearn.metrics import accuracy_score
    target = SPECS[lake]["target"]
    data, _ = wide(lake)
    data = data.drop(columns=detect_target_leakage(data, target, "classification"))
    edges, _ = strength(data, labelled(data), max_size=3)
    g = O.Graph(list(data.columns), edges)
    feats = sorted(g.N[target])
    y = data[target].astype(str)
    enc = {v: i for i, v in enumerate(sorted(y.unique()))}
    y = y.map(enc).values
    rows = []
    for split in range(SPLITS):
        rng = np.random.default_rng(split)
        idx = rng.permutation(len(data))
        cut = int(0.8 * len(data))
        tr, te = idx[:cut], idx[cut:]
        Xtr, Xte = data.iloc[tr][feats], data.iloc[te][feats].reset_index(drop=True)
        model = lgb.LGBMClassifier(**PARAMS).fit(Xtr, y[tr])
        prng = np.random.default_rng(0)
        sample = prng.choice(len(te), size=min(PERM_ROWS, len(te)), replace=False)
        Xs, ys = Xte.iloc[sample].reset_index(drop=True), y[te][sample]
        base = accuracy_score(ys, model.predict(Xs))
        majority = float((y[te] == np.bincount(y[tr]).argmax()).mean())
        drop = {}
        for f in feats:
            d = []
            for _ in range(PERM_REPEATS):
                Xp = Xs.copy()
                Xp[f] = pd.Series(Xs[f].iloc[prng.permutation(len(Xs))].values, index=Xs.index)
                d.append(base - accuracy_score(ys, model.predict(Xp)))
            drop[f] = float(np.mean(d))
        used = {f for f in feats if drop[f] > UNUSED}
        for f in feats:
            m1 = lgb.LGBMClassifier(**PARAMS).fit(Xtr[[f]], y[tr])
            alone = float(accuracy_score(y[te], m1.predict(Xte[[f]]))) - majority
            links_used = [g.z[frozenset((f, u))] for u in used - {f} if u in g.N[f]]
            rows.append(dict(lake=lake, split=split, column=f, z_target=g.z[frozenset((f, target))],
                             importance=drop[f], used=f in used, alone=alone, predictive_alone=alone > ALONE,
                             max_z_to_used=max(links_used) if links_used else 0.0,
                             linked_to_used=len(links_used)))
        n_un = sum(1 for f in feats if f not in used)
        print(f"[{lake} split {split}] {len(feats)} neighbours, {n_un} unused", flush=True)
    return rows


def main() -> None:
    rows = [r for lake in sys.argv[1:] for r in run(lake)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "useless_diagnosis.csv", index=False)
    df["kind"] = np.where(df.used, "used", np.where(df.predictive_alone, "unused: redundant", "unused: weak"))
    print(df.groupby(["lake", "kind"]).agg(columns=("column", "size"), median_z=("z_target", "median"),
                                          median_alone=("alone", "median"),
                                          median_max_z_to_used=("max_z_to_used", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
