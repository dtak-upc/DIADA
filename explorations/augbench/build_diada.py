"""
The DIADA paper's noisy tables as one-table lakes, so every augmentation system runs on them with no real discovery
(run in the augbench image).

  source   data/noise_un/<name>_un_noise.csv: the benchmark table + injected noise (experiment 3's generator,
           src/diada/experiments/experiment_3_diada_arda/noise.py): 2 numeric and 2 categorical pure-noise columns
           (noise_*), and 2 fully shuffled copies of every original feature (<feature>_shuffled_<i>, corruption 1:
           independent of everything). Every injected column is noise by construction.
  lake     /aug/lakes/diada_<name>/<name>.csv: rownum (the row number) + every column except the target
  query    /aug/q/diada_<name>/diada_<name>.csv: rownum + the target (prepared later by run_baselines.py prepare),
           splits.json (Kitana's query description)
  specs    explorations/augbench/diada_queries.json (read by common.specs)

Run with:  python build_diada.py bank:classification house_sales:regression
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

DATA = Path("/diada/data/noise_un")
BENCH = Path("/diada/benchmarks.yaml")
SPEC_FILE = Path(__file__).parent / "diada_queries.json"


def main() -> None:
    bench = yaml.safe_load(BENCH.read_text())
    specs = json.loads(SPEC_FILE.read_text())["queries"] if SPEC_FILE.exists() else []
    specs = {q["name"]: q for q in specs}
    for arg in sys.argv[1:]:
        name, task = arg.split(":")
        target = bench[name]["target_column"]
        df = pd.read_csv(DATA / f"{name}_un_noise.csv", low_memory=False)
        key = "rownum"  # Matryoshka never indexes a column whose name contains "key" as a join key
        df.insert(0, key, [f"r{i}" for i in range(len(df))])
        lake, qdir = f"diada_{name}", Path(f"/aug/q/diada_{name}")
        ldir = Path(f"/aug/lakes/{lake}")
        ldir.mkdir(parents=True, exist_ok=True)
        qdir.mkdir(parents=True, exist_ok=True)
        df.drop(columns=[target]).to_csv(ldir / f"{name}.csv", index=False)
        df[[key, target]].to_csv(qdir / f"{lake}.csv", index=False)
        (qdir / "splits.json").write_text(json.dumps([dict(
            features=[key], target=target, target_type="regression" if task == "regression" else "binary",
            categorical_features=[key], numeric_features=[], query_col=key)], indent=1))
        injected = [c for c in df.columns if "_shuffled_" in c or c.startswith("noise_")]
        specs[lake] = dict(name=lake, dataset=name, lake=lake, task=task, query_table=f"{lake}.csv", key=key,
                           target=target, categorical_features=[key], numeric_features=[], injected=injected)
        print(f"[{lake}] {len(df)} rows, {df.shape[1] - 2} columns in the lake table ({len(injected)} injected noise), "
              f"target {target} ({task})", flush=True)
    SPEC_FILE.write_text(json.dumps(dict(description="DIADA paper noisy tables as one-table lakes (build_diada.py)",
                                         queries=list(specs.values())), indent=1))


if __name__ == "__main__":
    main()
