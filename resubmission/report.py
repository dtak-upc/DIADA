"""
The summary tables of every experiment, from the runners' outputs (OUT = results/resub by default). Prints markdown
and writes OUT/report.md. Each section is skipped when its outputs are missing.

    python resubmission/report.py

  R1 / R2  (bench.py)     per group (DIADA tables classification / regression, AugBench) and method: mean score, columns
                          added, % injected noise among them (R1), % in irrelevant groups (R2), offline seconds (steps
                          1-2 / the systems' indexes), online seconds (serve + select / the systems' runs)
  R3       (kitana.py)    per config and option (and system): mean improvement (RF, GBM), columns sent, serve seconds
  ablations               step 1 / step 2 configs on Kitana (build seconds per stage, wide tables, links, improvement);
                          sampling (sampling.py); tests (tests_known.py tables)
  R4       (real.py)      per query and method: paper protocol improvement, split scores, columns, seconds
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from resub_common import OUT, RES  # noqa: E402

LINES = []


def show(title, df):
    if df is None or not len(df):
        return
    LINES.append(f"\n## {title}\n")
    try:
        LINES.append(df.to_markdown(floatfmt=".3f"))
    except ImportError:  # no tabulate
        LINES.append("```\n" + df.to_string() + "\n```")


def bench():
    f = OUT / "bench" / "runs.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    r["group"] = [("DIADA " + t[:5]) if l.startswith("diada_") else "AugBench" for l, t in zip(r.lake, r.task)]
    r["noise_pct"] = 100 * r.injected / r.added.where(r.added > 0)
    r["irrelevant_pct"] = 100 * r.irrelevant / r.columns.where(r.columns > 0)
    t = r.groupby(["group", "method"])[["score", "added", "noise_pct", "irrelevant_pct"]].mean().round(3)
    show("R1 / R2: score, columns added, noise and irrelevant (LightGBM, mean over lakes and splits)", t)
    s = pd.read_csv(OUT / "bench" / "serve.csv") if (OUT / "bench" / "serve.csv").exists() else None
    if s is not None:
        cols = [c for c in s.columns if c.startswith("select_") or c in ("seconds", "read_s", "whole_s")]
        show("R1 / R2: online seconds per lake (serve, select)", s[["lake"] + cols].set_index("lake").round(3))
    z = OUT / "bench" / "sizes.csv"
    if z.exists():
        show("R1 / R2: offline seconds and structure bytes", pd.read_csv(z).set_index(["lake", "method"]))
    rec = []
    for lake in r.lake.unique():
        for j in sorted((RES / lake).glob("*.json")):
            if j.stem.startswith("_"):
                continue
            d = json.loads(j.read_text())
            rec.append(dict(lake=lake, system=j.stem, offline_s=d.get("offline_s"), online_s=d.get("online_s"), wall_s=d.get("wall_s")))
    if rec:
        show("R1 / R2: systems' seconds", pd.DataFrame(rec).groupby("system")[["offline_s", "online_s", "wall_s"]].median().round(2))


def kitana():
    d = OUT / "kitana"
    if (d / "runs.csv").exists():
        r = pd.read_csv(d / "runs.csv")
        t = r.pivot_table(index=["config", "option"], columns="model", values="improvement", aggfunc="mean").round(2)
        t["sent"] = r.groupby(["config", "option"]).sent.mean().round(1)
        t["targets"] = r.groupby(["config", "option"]).table.nunique()
        show("R3 Kitana: mean improvement (%) over the query alone", t)
    rows = []
    for f in sorted(d.glob("served_*.csv")):
        s = pd.read_csv(f)
        sel = [c for c in s.columns if c.startswith("select_")]
        rows.append(dict(config=f.stem[7:], targets=len(s), linked=s.linked.mean(), served=s.served.mean(),
                         serve_median_s=s.seconds.median(), serve_total_s=s.seconds.sum(),
                         **{c[7:-2] + "_median_s": s[c].median() for c in sel}))
    show("R3 Kitana: serving per target", pd.DataFrame(rows).set_index("config").round(3) if rows else None)
    rows = []
    for b in sorted(d.glob("*/build.json")):
        m = json.loads(b.read_text())
        rows.append(dict(config=b.parent.name, step1_s=m["step1_s"], step2_s=m["step2_s"], read_s=m["step1"]["read_s"],
                         prepare_s=m["step1"]["prepare_s"], search_s=m["step1"]["search_s"], join_s=m["step2"]["join_s"],
                         code_s=m["step2"]["code_s"], critical_s=m["step2"]["critical_s"], test_s=m["step2"]["test_s"],
                         joins=m["joins_chosen"], links=m["edges"], merged=m["step2"]["merged_links"],
                         mib=sum(m["structure_bytes"].values()) / 2 ** 20))
    show("Kitana builds (steps 1-2): seconds per stage, joins, links, structure size", pd.DataFrame(rows).set_index("config").round(1) if rows else None)


def ablations():
    f = OUT / "sampling" / "kitana.csv"
    if f.exists():
        show("Step 2 sampling on Kitana (reference: every row)", pd.read_csv(f).set_index("config").round(3))
    for name in ("table_links", "table_which"):
        f = OUT / "tests" / f"{name}.csv"
        if f.exists():
            show(f"Step 2 tests: {name}", pd.read_csv(f).round(3))


def real():
    for d in sorted((OUT / "real").glob("*")):
        if (d / "runs_paper.csv").exists():
            r = pd.read_csv(d / "runs_paper.csv")
            show(f"R4 {d.name}: improvement (%), paper protocol", r.pivot_table(index="query", columns="method", values="improvement").round(1))
        if (d / "runs_splits.csv").exists():
            r = pd.read_csv(d / "runs_splits.csv")
            show(f"R4 {d.name}: score, 5 splits", r.pivot_table(index=["part", "query", "model"], columns="method", values="score").round(4))
        if (d / "check_b.csv").exists():
            c = pd.read_csv(d / "check_b.csv")
            show(f"R4 {d.name}: Part B gain over the query alone (LightGBM)", c.pivot_table(index="query", columns="method", values="gain").round(4))
        if (d / "serve.csv").exists():
            show(f"R4 {d.name}: serving", pd.read_csv(d / "serve.csv").set_index("query").round(3))
        if (d / "build" / "build.json").exists():
            m = json.loads((d / "build" / "build.json").read_text())
            show(f"R4 {d.name}: build", pd.DataFrame([dict(step1_s=m["step1_s"], step2_s=m["step2_s"], joins=m["joins_chosen"],
                                                           links=m["edges"], mib=sum(m["structure_bytes"].values()) / 2 ** 20)]))


if __name__ == "__main__":
    for f in (bench, kitana, ablations, real):
        try:
            f()
        except Exception as e:  # noqa: BLE001  one broken section should not hide the others
            LINES.append(f"\n({f.__name__}: {type(e).__name__}: {e})\n")
    text = "\n".join(LINES)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(text, encoding="utf-8")
