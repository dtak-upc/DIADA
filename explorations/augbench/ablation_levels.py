"""
Lattice-level ablation: does DIADA gain from multivariate (conditional) dependencies?

DIADA's patterns are capped at max_size columns, target included (compose_diada.py --max-size):
  cap 2  level 1  pairs: a feature and the target, unconditioned (pairwise, like the G-test)
  cap 3  level 2  a feature's dependence on the target given one other column (the default run, MAX_SIZE)
  cap 4  level 3  given two other columns
The score of an edge is a maximum over the patterns that reach it, so a higher cap only adds edges: every feature
selected at a lower level is selected at the higher ones. "Only at a higher level" counts the target's neighbours
added by the higher level; "not pairwise" counts those of them that the G-test (pairwise, Bonferroni 0.01) does not
connect to the target either, i.e. dependencies found only through conditioning.

Reads /res/scores.csv and the systems' JSON records; writes /res/ablation_levels.md and .csv.
Run with:  python ablation_levels.py   (in the augbench image or on the host, from this folder)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
try:
    from common import RES  # noqa: E402
except Exception:
    RES = None
if RES is None or not Path(RES).exists():  # on the host
    RES = Path(__file__).resolve().parents[2] / "results" / "augbench"

LAKES = {"true joins": ["credit_tj", "steel_tj", "eyemove_tj", "bioresponse_tj", "jannis_tj", "miniboone_tj"],
         "FREYJA guided": ["credit", "steel", "eyemove", "bioresponse", "school", "jannis", "miniboone"]}
CAPS = [2, 3, 4]


def name(setting: str, kind: str, disc: str, cap: int) -> str:
    return f"DIADA {setting} {kind} ({disc})" if cap == 3 else f"DIADA {setting} {kind} ({disc}, cap {cap})"


def record(lake: str, system: str) -> dict | None:
    p = RES / lake / f"{system}.json"
    return json.loads(p.read_text()) if p.exists() else None


def status(lake: str, setting: str, cap: int) -> str:
    for kind in ("timeout", "oom", "skipped"):
        if (RES / lake / f"_{kind}_compose_{setting}_cap{cap}.json").exists():
            return {"timeout": "timeout", "oom": "out of memory", "skipped": "skipped"}[kind]
    return "—"


def main() -> None:
    scores = pd.read_csv(RES / "scores.csv")
    acc = {(r.lake, r.system): r.mean_accuracy for r in scores.itertuples()}
    rows = []
    for disc, lakes in LAKES.items():
        for lake in lakes:
            base = acc.get((lake, "Base (query table)"))
            g = record(lake, f"G-test neighbours ({disc})")
            pairwise = set(g["target_neighbours"]) if g else set()
            for st in ["C", "D", "E"]:
                nb = {}
                for cap in CAPS:
                    r = record(lake, name(st, "neighbours", disc, cap))
                    nb[cap] = set(r["target_neighbours"]) if r else None
                for kind in ["neighbours", "component"]:
                    row = dict(discovery=disc, lake=lake, setting=st, selection=kind, base=base)
                    for cap in CAPS:
                        sysname = name(st, kind, disc, cap)
                        r = record(lake, sysname)
                        row[f"acc_cap{cap}"] = acc.get((lake, sysname)) if r else None
                        row[f"cols_cap{cap}"] = r and len(pd.read_parquet(RES / lake / f"{sysname}.parquet").columns) - 1
                        row[f"online_cap{cap}"] = r and round(r["online_s"], 1)
                        row[f"status_cap{cap}"] = "ok" if r else status(lake, st, cap)
                    for lo, hi in [(2, 3), (3, 4)]:
                        if nb[lo] is not None and nb[hi] is not None:
                            new = nb[hi] - nb[lo]
                            row[f"new_nb_{lo}to{hi}"] = len(new)
                            row[f"new_nb_{lo}to{hi}_not_pairwise"] = len(new - pairwise) if g else None
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "ablation_levels.csv", index=False)

    def f(x, d=3):
        return "—" if x is None or pd.isna(x) else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
    out = ["# Lattice-level ablation (DIADA's pattern cap)", "",
           "Mean accuracy (AutoFeat's four models, one split) at caps 2 / 3 / 4 = levels 1 / 2 / 3 (columns per "
           "pattern, target included). New neighbours: the target's neighbours added by the higher level (in "
           "brackets: of them, not connected to the target by the pairwise G-test).", ""]
    for disc in LAKES:
        for kind in ["neighbours", "component"]:
            out += [f"## {disc}, {kind}", "",
                    "| Lake | Set | Base | Level 1 (cap 2) | Level 2 (cap 3) | Level 3 (cap 4) | Δ 1→2 | Δ 2→3 | "
                    "New nb 1→2 | New nb 2→3 | Columns 1 / 2 / 3 |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in df[(df.discovery == disc) & (df.selection == kind)].itertuples():
                a = [getattr(r, f"acc_cap{c}") if getattr(r, f"status_cap{c}") == "ok" else None for c in CAPS]
                cell = [f(a[i]) if a[i] is not None else getattr(r, f"status_cap{CAPS[i]}") for i in range(3)]
                d12 = f(a[1] - a[0], 3) if None not in (a[0], a[1]) else "—"
                d23 = f(a[2] - a[1], 3) if None not in (a[1], a[2]) else "—"
                nn = []
                for lo, hi in [(2, 3), (3, 4)]:
                    v = getattr(r, f"new_nb_{lo}to{hi}", None)
                    w = getattr(r, f"new_nb_{lo}to{hi}_not_pairwise", None)
                    nn.append("—" if v is None or pd.isna(v) else f"{int(v)} ({f(w, 0) if w is not None and not pd.isna(w) else '—'})")
                cols = " / ".join(f(getattr(r, f"cols_cap{c}"), 0) for c in CAPS)
                out.append(f"| {r.lake} | {r.setting} | {f(r.base)} | {cell[0]} | {cell[1]} | {cell[2]} | {d12} | "
                           f"{d23} | {nn[0]} | {nn[1]} | {cols} |")
            out.append("")
    (RES / "ablation_levels.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {RES / 'ablation_levels.md'}")


if __name__ == "__main__":
    main()
