"""
CompiledLIMA's bitset search (search_bits) against its list search (search): the same matrix, and the time of
each, on the relations DIADA composes in the benchmark (FREYJA's joins, or the true joins for <lake>_tj).
Run in the augbench image.

Run with:  python check_bitsets.py --lakes credit steel eyemove bioresponse [--settings C D E] [--new-only lake ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import RES  # noqa: E402
from compose_diada import SPECS, labelled, materialize  # noqa: E402
from profile_wide import dataset  # noqa: E402


def relation(lake):
    s = SPECS[lake]
    if lake.endswith("_tj"):
        joins = [dict(left_table=f"query_{lake}", left_column=s["key"], right_table=f.stem, right_column=s["key"])
                 for f in sorted(Path(f"/lakes/{lake}").glob("*.csv"))]
    else:
        joins = json.loads((RES / lake / "_freyja.json").read_text())["joins"]
    wide, origin, join_cols, kq = materialize(lake, joins)
    data = wide.drop(columns=[kq] + [c for c in join_cols if c in wide.columns])
    return data.loc[:, data.nunique(dropna=True) > 1]


def main() -> None:
    from diada.core.LIMA.compiled import CompiledLIMA
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+", required=True)
    ap.add_argument("--settings", nargs="+", default=["C", "D", "E"])
    ap.add_argument("--new-only", nargs="*", default=[], help="lakes where only the bitset search is run (timed)")
    a = ap.parse_args()
    toy = relation(a.lakes[0]).iloc[:60, :4]
    for b in (False, True):  # compile both
        CompiledLIMA(dataset(toy, labelled(toy), "D"), empty_after=1_000_000, bitsets=b).run()
    for lake in a.lakes:
        data = relation(lake)
        codes = labelled(data)
        for st in a.settings:
            out = {}
            for b in ((True,) if lake in a.new_only else (False, True)):
                m = CompiledLIMA(dataset(data, codes, st), seed=42, empty_after=1_000_000, bitsets=b)
                t = time.perf_counter()
                out[b] = (m.run(), time.perf_counter() - t, m.stats["patterns"])
            new = out[True]
            line = f"[{lake} {data.shape[1]} cols] {st}: bitsets {new[1]:.1f} s ({new[2]:,} patterns)"
            if False in out:
                old = out[False]
                same = np.array_equal(old[0], new[0]) and old[2] == new[2]
                line += f", lists {old[1]:.1f} s; identical: {same} (max |diff| {np.abs(old[0] - new[0]).max():.3g})"
            print(line, flush=True)


if __name__ == "__main__":
    main()
