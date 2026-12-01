"""
How many tables the organization produces per benchmark wide table: the base design without pruning (copy weight 1,
as before) and the recommended setting (prune.py at margin 0.2 with up to 10 explainers, then organize.py with copy
weight 0.5). Graph: DIADA E on all rows, as organize_eval.py. Writes /res/organize_eval/tables_per_lake.csv.
Run in the augbench image:  python /diada/explorations/organize_tables.py credit_tj ...
"""
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "augbench"))
from organize_eval import OUT, wide  # noqa: E402


def main() -> None:
    import organize as O
    from compose_diada import SPECS, labelled
    from edge_strength import strength
    from matryoshka.evaluation import detect_target_leakage
    from prune import prune
    rows = []
    for lake in sys.argv[1:]:
        data, _ = wide(lake)
        data = data.drop(columns=detect_target_leakage(data, SPECS[lake]["target"], "classification"))
        codes = labelled(data)
        edges, _ = strength(data, codes, max_size=3)
        cols = list(data.columns)
        for name, prune_args, copy in [("base, no pruning", None, 1.0), ("recommended", (0.2, 10), 0.5)]:
            t = time.perf_counter()
            e = prune(edges, codes, margin=prune_args[0], max_explainers=prune_args[1])[0] if prune_args else edges
            prune_s = time.perf_counter() - t
            g = O.Graph(cols, e)
            O.C_COPY = copy
            tables, org_s = O.organize(g, False)
            multi = [t for t in tables if len(t) > 1]
            sizes = sorted(len(t) for t in multi)
            sc = O.score(g, tables)
            r = dict(lake=lake, design=name, columns=len(cols), links=len(g.z), tables=len(multi),
                     single_columns=sum(len(t) == 1 for t in tables), median_size=sizes[len(sizes) // 2] if sizes else 0,
                     largest=sizes[-1] if sizes else 0, copies_per_column=sc["copies_per_column"],
                     stored_columns=sum(len(t) for t in multi), prune_s=prune_s, organize_s=org_s)
            rows.append(r)
            print(r, flush=True)
    O.C_COPY = 1.0
    pd.DataFrame(rows).to_csv(OUT / "tables_per_lake.csv", index=False)


if __name__ == "__main__":
    main()
