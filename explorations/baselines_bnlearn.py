"""
Standard causal-discovery baselines on the same bnlearn samples as explorations/ground_truth_bnlearn.py
(20,000 rows, pgmpy forward sampling, seed 0), on the same machine, to put DIADA's accuracy and time
next to theirs.

  PC    causal-learn, chi-square tests, alpha 0.01, PC-stable          (constraint-based)
  GES   causal-learn, BDeu score                                      (score-based)
  HC    pgmpy HillClimbSearch, BIC                                     (score-based)
Each runs in its own process with a time limit (TIMEOUT seconds); slower runs are reported as such.

Scores, against the network's arcs:
  link precision / recall / F1   the skeleton (an edge counts if the two columns share an arc,
                                 whatever its direction) -- the only score DIADA can get, since it
                                 gives no directions
  paper F1                       Constantinou et al. (2021): a correctly oriented arc counts 1, a
                                 reversed or undirected one 0.5 (DIADA: every edge undirected, 0.5)

Run with:  python explorations/baselines_bnlearn.py [--networks asia ...]
Writes results/ground_truth/baselines/runs.csv
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from diada import paths

OUT = paths.RESULTS_DIR / "ground_truth" / "baselines"
CAUSAL_LEARN = Path(os.environ.get("CAUSAL_LEARN_PATH", ""))  # folder holding the causallearn package
TIMEOUT = 900
METHODS = ["PC", "GES", "HC"]


def sample(name: str, rows: int = 20000):
    sys.path.insert(0, str(Path(__file__).parent))
    from ground_truth_bnlearn import load
    from pgmpy.sampling import BayesianModelSampling
    model, _ = load(name)
    nodes = sorted(model.nodes())
    df = BayesianModelSampling(model).forward_sample(size=rows, seed=0, show_progress=False)[nodes].astype(str)
    return model, nodes, df


def worker(name: str, method: str) -> None:
    """learn the structure, print {"seconds", "edges": [[a, b, oriented]]} as JSON"""
    _, nodes, df = sample(name)
    start = time.perf_counter()
    if method in ("PC", "GES"):
        import numpy as np
        codes = np.column_stack([pd.factorize(df[c])[0] for c in nodes]).astype(int)
        if method == "PC":
            from causallearn.search.ConstraintBased.PC import pc
            g = pc(codes, alpha=0.01, indep_test="chisq", stable=True, show_progress=False).G.graph
        else:
            from causallearn.search.ScoreBased.GES import ges
            g = ges(codes, score_func="local_score_BDeu")["G"].graph
        edges = []
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if g[i, j] == 0 and g[j, i] == 0:
                    continue
                if g[j, i] == 1 and g[i, j] == -1:
                    edges.append([nodes[i], nodes[j], True])     # i -> j
                elif g[i, j] == 1 and g[j, i] == -1:
                    edges.append([nodes[j], nodes[i], True])     # j -> i
                else:
                    edges.append([nodes[i], nodes[j], False])    # undirected / uncertain
    else:
        from pgmpy.estimators import HillClimbSearch
        dag = HillClimbSearch(df).estimate(scoring_method="bic-d", show_progress=False)
        edges = [[a, b, True] for a, b in dag.edges()]
    print(json.dumps(dict(seconds=time.perf_counter() - start, edges=edges)))


def scores(model, edges) -> dict:
    arcs = set(model.edges())
    skeleton = {frozenset(a) for a in arcs}
    found = {frozenset((a, b)) for a, b, _ in edges}
    tp = len(found & skeleton)
    p, r = tp / max(1, len(found)), tp / max(1, len(skeleton))
    credit = sum(1.0 if (o and (a, b) in arcs) else 0.5 for a, b, o in edges if frozenset((a, b)) in skeleton)
    pp, rr = credit / max(1, len(found)), credit / max(1, len(skeleton))
    f1 = lambda x, y: round(2 * x * y / (x + y), 3) if x + y else 0.0
    return dict(edges=len(found), link_precision=round(p, 3), link_recall=round(r, 3), link_f1=f1(p, r), paper_f1=f1(pp, rr))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", nargs="*", default=["asia", "sachs", "child", "insurance", "alarm", "hailfinder"])
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    sys.path.insert(0, str(Path(__file__).parent))
    from ground_truth_bnlearn import load
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(CAUSAL_LEARN), os.environ.get("PYTHONPATH", "")])))
    rows = []
    for name in args.networks:
        model, _ = load(name)
        for method in METHODS:
            try:
                res = subprocess.run([sys.executable, __file__, "--worker", name, method], capture_output=True, text=True,
                                     timeout=TIMEOUT, env=env)
                out = json.loads(res.stdout.strip().splitlines()[-1])
                rows.append(dict(network=name, method=method, seconds=round(out["seconds"], 2), **scores(model, out["edges"])))
            except subprocess.TimeoutExpired:
                rows.append(dict(network=name, method=method, seconds=f">{TIMEOUT}"))
            except Exception as e:  # a crash: keep the message
                rows.append(dict(network=name, method=method, seconds="error", error=(res.stderr or str(e))[-300:]))
            pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
