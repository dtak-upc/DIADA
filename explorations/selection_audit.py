"""
Reverse engineering of the selection: what do we send that is wrong, what do we miss that is good, and why.
Selection: "pruned top-20" of organize_eval.py (DIADA's links, strength = mutual information, pruned at the recommended
setting, the target's 20 strongest remaining links). Same wide tables, leakage check, model and 5 splits.

Per split, LightGBM (organize_eval.PARAMS) retrained:
  sent column f     drop(f) = acc(S) - acc(S - f)      useful if mean drop > EFFECT and > 0 in >= 3 of 5 splits;
                                                       harmful if mean drop < -EFFECT (removing it helps)
  other column f    gain(f) = acc(S + f) - acc(S)      good miss if mean gain > EFFECT and > 0 in >= 3 of 5 splits
Why (from what the organization knows):
  linked     DIADA links f to the target (score > 4); z, MI with the target and its rank among the target's links
  pruned     the link was removed by triangle breaking, and by which column
  alone      accuracy of a model on f alone minus the majority class (mean over splits): predictive by itself?
  closest    the sent column with the highest MI with f (redundancy)
Writes /res/organize_eval/selection_audit.csv (one row per lake and column).
Run in the augbench image:  python /diada/explorations/selection_audit.py credit_tj ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "augbench"))
import organize_eval as E  # noqa: E402

EFFECT = 0.002


def acc(train, test, y_tr, y_te, feats):
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score
    if not feats:
        return float((y_te == np.bincount(y_tr).argmax()).mean())
    m = lgb.LGBMClassifier(**E.PARAMS).fit(train[feats], y_tr)
    return float(accuracy_score(y_te, m.predict(test[feats])))


def audit(lake: str) -> list:
    import prune as P
    from compose_diada import SPECS, labelled
    from matryoshka.evaluation import detect_target_leakage
    target = SPECS[lake]["target"]
    data, _ = E.wide(lake)
    data = data.drop(columns=detect_target_leakage(data, target, "classification"))
    g, gp, designs, served, _ = E.organize_lake(lake, data, target)
    removed_by = dict(P.LAST_REMOVED)
    medges = E.LINK_MI[lake]
    mi_link = {frozenset((a, b)): v for a, b, v in zip(medges.a, medges.b, medges.z)}
    S = list(served["pruned top-20"])
    codes = labelled(data)
    tester = P.Tester(codes)
    others = [c for c in data.columns if c != target]
    mi_t = {f: tester.mi(target, f) for f in others}
    linked = sorted(g.N[target], key=lambda u: -mi_link[frozenset((target, u))])
    rank = {u: i + 1 for i, u in enumerate(linked)}
    y = data[target].astype(str)
    enc = {v: i for i, v in enumerate(sorted(y.unique()))}
    y = y.map(enc).values
    eff = {f: [] for f in others}
    alone = {f: [] for f in others}
    for split in range(E.SPLITS):
        rng = np.random.default_rng(split)
        idx = rng.permutation(len(data))
        cut = int(0.8 * len(data))
        tr, te = idx[:cut], idx[cut:]
        train, test = data.iloc[tr].reset_index(drop=True), data.iloc[te].reset_index(drop=True)
        base = acc(train, test, y[tr], y[te], S)
        majority = float((y[te] == np.bincount(y[tr]).argmax()).mean())
        for f in others:
            if f in S:
                eff[f].append(base - acc(train, test, y[tr], y[te], [c for c in S if c != f]))
            else:
                eff[f].append(acc(train, test, y[tr], y[te], S + [f]) - base)
            alone[f].append(acc(train, test, y[tr], y[te], [f]) - majority)
        print(f"[{lake}] split {split}: acc(S) {base:.3f} with {len(S)} columns", flush=True)
    rows = []
    for f in others:
        e = np.array(eff[f])
        sent = f in S
        mean, pos = float(e.mean()), int((e > 0).sum())
        if sent:
            verdict = "useful" if mean > EFFECT and pos >= 3 else ("harmful" if mean < -EFFECT else "no effect")
        else:
            verdict = "good miss" if mean > EFFECT and pos >= 3 else ("would hurt" if mean < -EFFECT else "no effect")
        link = frozenset((f, target))
        is_linked = f in g.N[target]
        exp = removed_by.get(link) if is_linked and f not in gp.N[target] else None
        closest = max((c for c in S if c != f), key=lambda c: tester.mi(f, c), default=None)
        if not sent:
            why = ("not linked: useful only jointly" if not is_linked and np.mean(alone[f]) <= 0.005 else
                   "not linked: detection miss" if not is_linked else
                   f"pruned (explained by {exp})" if exp else "ranked below 20")
        else:
            why = ""
        rows.append(dict(lake=lake, column=f, sent=sent, verdict=verdict, effect=mean, positive_splits=pos,
                         linked=is_linked, z=g.z.get(link, 0.0), mi_target=mi_t[f], mi_rank=rank.get(f),
                         pruned_by=exp, alone=float(np.mean(alone[f])), closest_sent=closest,
                         mi_closest=tester.mi(f, closest) if closest else 0.0, why_missed=why,
                         cardinality=tester.k[f]))
    return rows


def main() -> None:
    df = pd.DataFrame([r for lake in sys.argv[1:] for r in audit(lake)])
    df.to_csv(E.OUT / "selection_audit.csv", index=False)
    for lake, d in df.groupby("lake", sort=False):
        print(f"\n== {lake}: sent {int(d.sent.sum())}")
        print(d[d.sent].verdict.value_counts().to_string())
        print(d[~d.sent].groupby(["verdict", "why_missed"]).size().to_string())


if __name__ == "__main__":
    main()
