"""
Offline: steps 1 and 2 on a whole lake, once, with no target. Writes to an output folder:

  build.json     settings, table files, seconds per stage, counts, file sizes
  nodes.parquet  every non-empty column of the lake (node id, table, column)
  joins.parquet  step 1: per base table, every table above the minimum score (chosen = kept by the elbow)
  edges.parquet  step 2: the dependency graph with provenance (a, b, mi, base, kind; see information.py)
  wide.csv       step 2, per base table: rows, columns, pairs, links, rows read, seconds

Only build.json, nodes, joins and edges are needed to serve (with the lake itself): their size is the structure size.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import params as P
from .discover import discover
from .information import build_graph, warm_up
from .io import table_paths

STRUCTURES = ("build.json", "nodes.parquet", "joins.parquet", "edges.parquet")


def build(lake, out_dir, settings: P.Settings | None = None, exclude=(), log=print) -> dict:
    """lake: a folder of tables or a {name: file} mapping; exclude: table names left out. Returns build.json's
    content."""
    s = settings or P.Settings()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = table_paths(lake, exclude)
    warm_up()  # numba's one-off compilation, not counted
    if log:
        log(f"step 1: {len(paths)} tables, scorer {s.scorer}, traversal {s.traversal}")
    t0 = time.perf_counter()
    joins, t1, lake_ = discover(paths, s)
    step1_s = time.perf_counter() - t0
    nodes = lake_.c.assign(table=[lake_.tab[i] for i in lake_.c.t]).rename(columns={"col": "column"})
    nodes.insert(0, "node", range(len(nodes)))
    nodes["column"] = nodes["column"].astype(str)
    nodes[["node", "table", "column", "t", "rows"]].to_parquet(out / "nodes.parquet", index=False)
    joins.to_parquet(out / "joins.parquet", index=False)
    if log:
        log(f"step 1 done in {step1_s:.1f} s: {int(joins.chosen.sum())} joins chosen")
        log(f"step 2: pairs {s.pairs}, delta {s.delta}, sample {s.sample}, sequential {s.sequential}, decision {s.decision}")
    t0 = time.perf_counter()
    edges, wide, t2 = build_graph(paths, joins, nodes, s, log)
    step2_s = time.perf_counter() - t0
    edges.to_parquet(out / "edges.parquet", index=False)
    wide.to_csv(out / "wide.csv", index=False)
    meta = {"settings": s.as_dict(), "paths": {k: str(Path(v).resolve()) for k, v in paths.items()},
            "step1": t1, "step2": t2, "step1_s": step1_s, "step2_s": step2_s,
            "joins_chosen": int(joins.chosen.sum()), "nodes": len(nodes), "edges": len(edges)}
    (out / "build.json").write_text(json.dumps(meta, indent=1, default=float))
    meta["structure_bytes"] = {f: (out / f).stat().st_size for f in STRUCTURES}
    (out / "build.json").write_text(json.dumps(meta, indent=1, default=float))
    if log:
        log(f"step 2 done in {step2_s:.1f} s: {len(edges):,} links; structures {sum(meta['structure_bytes'].values()) / 2**20:.1f} MiB")
    return meta
