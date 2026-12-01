"""
Where DIADA's time goes on a wide relation (bioresponse_tj: 3,434 rows, 409 lake columns), per setting:
step 2 (single predicates, LIMA.count_predicates) and step 3 (the pattern search) with the pattern size capped
at 2, 3, 4 (CompiledLIMA's max_size), patterns counted. Run in the augbench image.

Run with:  python profile_wide.py [--lake bioresponse_tj] [--settings C D] [--sizes 2 3 4]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compose_diada import SPECS, labelled, numeric, materialize  # noqa: E402


def dataset(data, codes, setting):
    from diada.core.LIMA import Dataset
    cols = list(data.columns)
    if setting == "C":
        return Dataset([f"{c}(String)" for c in cols], [codes[c].astype(np.int32) for c in cols])
    cls = Dataset
    if setting == "E":
        class PaperDataset(Dataset):
            def predicates(self):
                return [(c, p) for c, k in enumerate(self.kinds) for p in ((0, 1) if k == "STRING" else (0, 1, 2, 4))]
        cls = PaperDataset
    return cls([f"{c}(Integer)" if numeric(data, c) else f"{c}(String)" for c in cols],
               [codes[c] if numeric(data, c) else codes[c].astype(np.int32) for c in cols])


def main() -> None:
    from diada.core.LIMA.compiled import CompiledLIMA
    ap = argparse.ArgumentParser()
    ap.add_argument("--lake", default="bioresponse_tj")
    ap.add_argument("--settings", nargs="+", default=["C", "D"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--freyja", action="store_true", help="FREYJA's joins (_freyja.json) instead of every table on the key")
    a = ap.parse_args()
    s = SPECS[a.lake]
    joins = None if a.freyja else [dict(left_table=f"query_{a.lake}", left_column=s["key"], right_table=f.stem,
                                        right_column=s["key"]) for f in sorted(Path(f"/lakes/{a.lake}").glob("*.csv"))]
    wide, origin, join_cols, kq = materialize(a.lake, joins)
    data = wide.drop(columns=[kq] + [c for c in join_cols if c in wide.columns])
    data = data.loc[:, data.nunique(dropna=True) > 1]
    codes = labelled(data)
    print(f"{a.lake}: {data.shape}", flush=True)
    toy = data.iloc[:50, :3]
    CompiledLIMA(dataset(toy, labelled(toy), "D"), empty_after=1_000_000).run()  # compile
    for st in a.settings:
        lima = CompiledLIMA(dataset(data, codes, st), seed=42, empty_after=1_000_000)
        t = time.perf_counter()
        lima.count_predicates()
        t2 = time.perf_counter() - t
        order = sorted(range(len(lima.preds)), key=lambda i: -lima.node[frozenset([lima.preds[i]])].mlo)
        lima.order = [lima.preds[i] for i in order]
        usable = sum(1 for p in lima.preds if lima.node[frozenset([p])].a != 1)
        print(f"[{st}] predicates {len(lima.preds)} (with matches {usable}); step 2 {t2:.1f} s", flush=True)
        for m in a.sizes:
            lima.max_size, lima.stats["patterns"] = m, 0
            lima.matrix[:] = 0
            t = time.perf_counter()
            lima.search_all()
            print(f"[{st}] max_size {m}: step 3 {time.perf_counter() - t:.1f} s, patterns {lima.stats['patterns']:,}, "
                  f"pairs filtered {lima.stats['pairs_filtered']:,}", flush=True)


if __name__ == "__main__":
    main()
