"""
The variance of the target on each evaluation split's test rows, for the regression lakes scored by organize_eval.py,
so the mean squared error can be recovered from the saved R^2: MSE = (1 - R^2) * Var_test(y) (population variance,
as r2_score uses). The splits are organize_eval.run's: the wide table's rows permuted by default_rng(split), the last
20% are the test rows. Run in the augbench image:
    python /diada/explorations/augbench/test_target_var.py diada_avocado_sales diada_diamonds ...
Writes /res/organize_eval/test_target_var.csv (lake, split, test_rows, var).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
from organize_eval import OUT, SPLITS, wide  # noqa: E402


def main() -> None:
    from compose_diada import SPECS
    rows = []
    for lake in sys.argv[1:]:
        data, _ = wide(lake)
        y = data[SPECS[lake]["target"]].to_numpy(dtype=float)
        for split in range(SPLITS):
            idx = np.random.default_rng(split).permutation(len(data))
            test = y[idx[int(0.8 * len(data)):]]
            rows.append(dict(lake=lake, split=split, test_rows=len(test), var=float(np.var(test))))
        print(f"[{lake}] {len(data)} rows, test variance {np.mean([r['var'] for r in rows[-SPLITS:]]):.4g}", flush=True)
    out = pd.DataFrame(rows)
    path = OUT / "test_target_var.csv"
    if path.exists():
        prev = pd.read_csv(path)
        out = pd.concat([prev[~prev.lake.isin(out.lake.unique())], out], ignore_index=True)
    out.to_csv(path, index=False)


if __name__ == "__main__":
    main()
