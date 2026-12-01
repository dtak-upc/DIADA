"""
Tables of the augmentation benchmark: effectiveness (mean accuracy of AutoFeat's four models, evaluate.py) and
efficiency (offline index / profiling time; online discovery + selection time, joins included), from
results/augbench/scores.csv, the per-system run records and the status files (_timeout_*, _skipped_*,
_outside_rule_*). Covertype is left out (its scoring was stopped). Runs anywhere (pandas only).

Run with:  python explorations/augbench/report.py  -> results/augbench/report.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[2] / "results" / "augbench"
LAKES = ["credit", "steel", "eyemove", "bioresponse", "school", "jannis", "miniboone"]  # by size; covertype left out
COMMON = ["credit", "steel", "eyemove"]  # the lakes every system has a score on
BASE = "Base (query table)"
SYSTEMS = [BASE, "ARDA", "AutoFeat", "Kitana", "METAM", "QCR (0-1 target)", "COCOA",
           "Matryoshka", "Matryoshka (category indicators)"] + \
          [f"{m} {k} ({d})" for d in ["FREYJA", "FREYJA guided", "LSH guided", "Matryoshka overlap guided"]
           for m in ["DIADA C", "DIADA D", "DIADA E", "G-test"] for k in ["neighbours", "component"]]


def step(system: str) -> str:
    tag = {"(FREYJA guided)": "_guided", "(LSH guided)": "_guided_lsh",  # run_compose.sh TAG
           "(Matryoshka overlap guided)": "_guided_mkoverlap"}.get(system[system.find("("):], "")
    if system.startswith("DIADA"):
        return f"compose_{system.split()[1]}{tag}"
    if system.startswith("G-test"):
        return f"compose_G{tag}"
    return {"Matryoshka": "matryoshka", "Matryoshka (category indicators)": "matryoshka_ci",
            "QCR (0-1 target)": "qcr"}.get(system, system.lower())


def status(lake: str, system: str) -> dict:
    """the run's state: timeout / skipped / error / outside_rule / budget (ran to its own budget, result kept)"""
    st, d = step(system), RES / lake
    rec = json.loads((d / f"{system}.json").read_text()) if (d / f"{system}.json").exists() else None
    out = dict(rec=rec, outside=(d / f"_outside_rule_{st}.json").exists())
    if (d / f"_skipped_{st}.json").exists():
        out["missing"] = "skipped"
    elif (d / f"_timeout_{st}.json").exists():
        if rec is not None and "error" not in rec:
            out["budget"] = True
        else:
            out["missing"] = "timeout"
    elif (d / f"_oom_{st}.json").exists():
        out["missing"] = "out of memory"
    elif rec is not None and rec.get("error"):
        out["missing"] = "error"
    return out


TJ = [f"{l}_tj" for l in ["credit", "steel", "eyemove", "bioresponse", "jannis", "miniboone"]]
TJ_SYSTEMS = [s.replace("(FREYJA)", "(true joins)") for s in SYSTEMS if " guided)" not in s]


def tj_section(sc: pd.DataFrame) -> list:
    """every system on the true-join lakes (build_tj.py): accuracy, columns, online time, and the summary"""
    acc = sc.pivot_table(index="system", columns="lake", values="mean_accuracy").reindex(index=TJ_SYSTEMS, columns=TJ)
    n = sc.pivot_table(index="system", columns="lake", values="n_added").reindex(index=TJ_SYSTEMS, columns=TJ)
    st = {(s, l): status(l, s) for s in TJ_SYSTEMS[1:] for l in TJ}
    for (s, l), x in st.items():
        if x.get("missing"):
            acc.loc[s, l] = n.loc[s, l] = np.nan
    gain = acc.sub(acc.loc[BASE], axis=1)

    def cell(s, l, v, f):
        x = st.get((s, l), {})
        return x.get("missing", "-") if x.get("missing") or pd.isna(v) else f(v) + ("‡" if x.get("budget") else "")
    names = {l: l[:-3] for l in TJ}
    t = pd.DataFrame({names[l]: [cell(s, l, acc.loc[s, l], lambda v: f"{v:.3f}") for s in TJ_SYSTEMS] for l in TJ},
                     index=TJ_SYSTEMS)
    on = {(s, l): online(x["rec"]) for (s, l), x in st.items() if not x.get("missing")}
    rows = []
    for s in TJ_SYSTEMS[1:]:
        g = gain.loc[s]
        to = sum(1 for l in TJ if st[(s, l)].get("missing") in ("timeout", "out of memory") or st[(s, l)].get("budget"))
        sk = sum(1 for l in TJ if st[(s, l)].get("missing") == "skipped")
        ts = [v for (ss, l), v in on.items() if ss == s and v is not None]
        rows.append({"system": s, "avg. improvement (÷ 6 lakes)": f"{g.sum() / len(TJ):+.3f}",
                     "avg. over lakes run": f"{g.mean():+.3f}" if g.notna().any() else "-",
                     "lakes run": int(g.notna().sum()), "timeouts": to, "skipped": sk,
                     "median online s": f"{np.median(ts):.1f}" if ts else "-"})
    summ = pd.DataFrame(rows).set_index("system")
    summ = summ.iloc[np.argsort([-float(x) for x in summ["avg. improvement (÷ 6 lakes)"]])]
    tn = pd.DataFrame({names[l]: [cell(s, l, n.loc[s, l], lambda v: f"{int(v)}") for s in TJ_SYSTEMS] for l in TJ},
                      index=TJ_SYSTEMS)
    return ["## Every system given the correct joins (true-join lakes)", "",
            "Each synthetic lake rebuilt so that every table is re-keyed to the query key through its correct join "
            "path and every other key column dropped (build_tj.py; the idea of Kitana's multi-hop mode): the only "
            "join left is the correct one. Every system runs unchanged, its own discovery and selection included; "
            "DIADA and the G-test join every table on the key (no discovery). The timeout rule applies within these "
            "lakes. School is real (no known joins) and covertype is left out.", "",
            "### Summary", "", summ.to_markdown(), "",
            "### Mean accuracy", "", t.to_markdown(), "",
            "### Columns added", "", tn.to_markdown(), "",
            "Eyemove: the label is constant within each (assgNo, titleNo) pair (2,310 pairs over 7,608 rows), so a "
            "random split lets a model memorise the pair. METAM's two columns are exactly these (0.896); that is "
            "the benchmark's grouping, not a transferable gain.", ""]


def online(rec: dict) -> float | None:
    return rec.get("wall_s", rec.get("online_s")) if rec else None


def main() -> None:
    sc = pd.read_csv(RES / "scores.csv")
    sc = sc[sc.lake.isin(LAKES)]
    acc = sc.pivot_table(index="system", columns="lake", values="mean_accuracy").reindex(index=SYSTEMS, columns=LAKES)
    added = sc.pivot_table(index="system", columns="lake", values="n_added").reindex(index=SYSTEMS, columns=LAKES)
    stat = {(s, l): status(l, s) for s in SYSTEMS for l in LAKES if s != BASE}

    def cell(s, l, v, fmt):
        x = stat.get((s, l), {})
        if x.get("missing") or pd.isna(v):
            return x.get("missing", "-")
        mark = ("†" if x.get("outside") else "") + ("‡" if x.get("budget") else "")
        return fmt(v) + mark

    gain = acc.sub(acc.loc[BASE], axis=1)
    for s in SYSTEMS:  # a failed run has no score, even if a stale one is in scores.csv
        for l in LAKES:
            if stat.get((s, l), {}).get("missing"):
                acc.loc[s, l] = gain.loc[s, l] = np.nan
    t_acc = pd.DataFrame({l: [cell(s, l, acc.loc[s, l], lambda v: f"{v:.3f}") for s in SYSTEMS] for l in LAKES},
                         index=SYSTEMS)
    t_acc["mean (credit, steel, eyemove)"] = acc[COMMON].mean(axis=1).map(lambda v: f"{v:.3f}" if pd.notna(v) else "-")
    t_acc["mean gain over base (lakes scored)"] = [
        f"{gain.loc[s].mean():+.3f} ({gain.loc[s].notna().sum()})" if gain.loc[s].notna().any() else "-" for s in SYSTEMS]
    best = acc.drop(index=BASE).idxmax()
    t_add = pd.DataFrame({l: [cell(s, l, added.loc[s, l], lambda v: f"{int(v)}") for s in SYSTEMS] for l in LAKES},
                         index=SYSTEMS)
    on = pd.DataFrame({l: [online(stat[(s, l)]["rec"]) if (s, l) in stat else None for s in SYSTEMS] for l in LAKES},
                      index=SYSTEMS, dtype=float)
    off = pd.DataFrame({l: [(stat[(s, l)]["rec"] or {}).get("offline_s") if (s, l) in stat else None for s in SYSTEMS]
                        for l in LAKES}, index=SYSTEMS, dtype=float)
    t_on = pd.DataFrame({l: [cell(s, l, on.loc[s, l], lambda v: f"{v:.1f}") for s in SYSTEMS] for l in LAKES},
                        index=SYSTEMS).drop(index=BASE)
    t_off = pd.DataFrame({l: [cell(s, l, off.loc[s, l], lambda v: f"{v:.1f}") for s in SYSTEMS] for l in LAKES},
                         index=SYSTEMS).drop(index=BASE)

    lines = [
        "# Augmentation benchmark on the AutoFeat lakes", "",
        "Seven of the eight AutoFeat lakes of the Matryoshka paper (covertype left out: its scoring was stopped), "
        "lakes ordered by size on disk. One system and one lake at a time, alone on the machine "
        "(Docker, 12 CPUs, 10.7 GB).", "",
        "Marks: **†** run outside the timeout rule (a system that timed out on a smaller lake, "
        "run anyway and reported apart). **‡** the system stopped at its own 300 s budget and returned its best "
        "table. **timeout** killed at 360 s. **skipped** timed out on a smaller lake (the rule). "
        "**error** the system crashed.", "",
        "## Effectiveness: mean test accuracy of AutoFeat's four models (RF, LightGBM, extra trees, XGBoost)", "",
        t_acc.to_markdown(), "",
        "Best system per lake (only if it beats the base): " + "; ".join(
            f"{l} {best[l]} ({acc.loc[best[l], l]:.3f})" if acc.loc[best[l], l] > acc.loc[BASE, l]
            else f"{l} none" for l in LAKES) + ". The mean gain column averages over each system's scored lakes "
        "(their number in brackets), so it is not comparable between systems with different counts; the "
        "credit-steel-eyemove mean is.", "",
        "## Columns added", "", t_add.to_markdown(), "",
        "## Efficiency: online time (s), discovery + selection, joins included", "",
        "DIADA and the G-test: FREYJA's queries + joins + labelling + composition (Numba's one-off compilation, "
        "about 8 s, not counted). LSH-based systems: wall time of the system's call (discovery + selection + its "
        "joins). Matryoshka: wall time of its run.", "", t_on.to_markdown(), "",
        "## Efficiency: offline time (s), index / profiling", "",
        "ARDA, AutoFeat, Kitana, METAM: the LSH Ensemble index (shared). QCR, COCOA, Matryoshka: their own index "
        "(PostgreSQL). DIADA and the G-test: FREYJA's profiling.", "", t_off.to_markdown(), "",
    ] + tj_section(pd.read_csv(RES / "scores.csv")) + [
        (RES.parent.parent / "explorations" / "augbench" / "REPORT_NOTES.md").read_text(encoding="utf-8"),
    ]
    (RES / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {RES / 'report.md'}")


if __name__ == "__main__":
    main()
