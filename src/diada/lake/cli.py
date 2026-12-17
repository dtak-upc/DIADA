"""
    python -m diada.lake build <lake folder> <out folder> [--scorer containment] [--traversal key] [--pairs base]
                               [--delta 0.005] [--sample N|SHARE] [--one-look] [--threshold] [--exclude t1 t2 ...]
    python -m diada.lake serve <out folder> <table> <column> [--option everything] [--csv file] [--lake folder]
    python -m diada.lake info  <out folder>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .params import Settings


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m diada.lake")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="steps 1 and 2 on a lake")
    b.add_argument("lake")
    b.add_argument("out")
    b.add_argument("--scorer", default="containment", choices=["containment", "freyja", "warpgate"])
    b.add_argument("--scorer-data", help="FREYJA's profiles / WarpGate's embeddings folder")
    b.add_argument("--traversal", default="key", choices=["key", "all"])
    b.add_argument("--pairs", default="base", choices=["base", "all"])
    b.add_argument("--delta", type=float, default=0.005)
    b.add_argument("--sample", help="rows read per wide table: a count (5000) or a share (0.1)")
    b.add_argument("--one-look", action="store_true", help="read every sampled row, then decide (no growing batches)")
    b.add_argument("--threshold", action="store_true", help="link if the estimated MI >= delta (no test)")
    b.add_argument("--exclude", nargs="*", default=[])
    s = sub.add_parser("serve", help="step 3 for one target")
    s.add_argument("out")
    s.add_argument("table")
    s.add_argument("column")
    s.add_argument("--option", default="everything")
    s.add_argument("--csv")
    s.add_argument("--lake")
    i = sub.add_parser("info", help="what a build holds")
    i.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from .build import build
        sample = None if a.sample is None else (float(a.sample) if "." in a.sample else int(a.sample))
        st = Settings(scorer=a.scorer, scorer_data=a.scorer_data, traversal=a.traversal, pairs=a.pairs, delta=a.delta,
                      sample=sample, sequential=not a.one_look, decision="threshold" if a.threshold else "test")
        build(a.lake, a.out, st, exclude=a.exclude)
    elif a.cmd == "serve":
        from .select import choose
        from .serve import Graph
        g = Graph(a.out, lake=a.lake)
        frame, mi, info = g.serve(a.table, a.column)
        T = g.tables(a.table)
        y = T.v[T.index(a.column)]
        chosen, sec, _ = choose(frame, mi, y, [a.option], classification=not T.num[T.index(a.column)])
        cols = chosen[a.option]
        print(json.dumps({**info, "option": a.option, "sent": len(cols), "select_s": sec[a.option]}, default=float))
        for c in cols:
            print(f"  {mi[c]:.4f}  {c}")
        if a.csv:
            frame[cols].to_csv(a.csv, index=False)
    else:
        meta = json.loads((Path(a.out) / "build.json").read_text())
        meta.pop("paths", None)
        json.dump(meta, sys.stdout, indent=1, default=float)
        print()


if __name__ == "__main__":
    main()
