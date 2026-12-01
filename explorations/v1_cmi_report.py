"""
Report of explorations/v1_cmi_experiment.py: V1.cmi_exact and V1.cmi_sample on the bnlearn networks.

Triangles (each tested A-B-C against the network's exact s, results/v1_cmi/triangles.csv):
  spurious        the network has A and C independent (exact MI < 1e-10): the A-C edge is a false
                  dependency of the base graph; s is undefined, splitting it is welcome
  explained       exact s < 0.2: the split is right
  not explained   exact s >= 0.2: keeping is right (collider: exact s > 1)
Graph: link precision / recall / F1 against the arcs, next to the other methods of
results/ground_truth/comparison_table.csv.

Run with:  python explorations/v1_cmi_report.py      Writes results/v1_cmi/report.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from diada import paths

BASE = paths.RESULTS_DIR / "v1_cmi"
NETWORKS = ["asia", "sachs", "child", "insurance", "alarm", "hailfinder", "win95pts", "andes", "pigs"]
SPURIOUS = 1e-10
OTHERS = ["DIADA V0", "DIADA V2 exact", "G-test level 1", "PC-stable"]


def table(df: pd.DataFrame, cols: list, fmt=lambda v: v) -> list:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(fmt(v)) for v in r) + " |")
    return out + [""]


def main() -> None:
    import argparse
    global BASE
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=str(BASE))
    BASE = Path(parser.parse_args().base)
    runs = pd.read_csv(BASE / "runs.csv")
    tests = pd.read_csv(BASE / "tests.csv").merge(pd.read_csv(BASE / "triangles.csv").drop(columns="rows"), on=["network", "a", "b", "c"])
    tests["kind"] = np.where(tests.true_mi < SPURIOUS, "spurious", np.where(tests.true_s < 0.2, "explained", "not explained"))
    tests["split"] = tests.decision == "small"
    lines = ["# V1.cmi_exact and V1.cmi_sample on bnlearn (20,000 rows)", ""]

    # triangle level
    rows = []
    for m in ("exact", "sample"):
        for n in NETWORKS + ["all"]:
            x = tests[(tests.method == m) & ((tests.network == n) if n != "all" else True)]
            ex, ne, sp = x[x.kind == "explained"], x[x.kind == "not explained"], x[x.kind == "spurious"]
            col = ne[ne.true_s > 1]
            rows.append(dict(method=m, network=n, triangles=len(x), explained=len(ex), split_right=int(ex.split.sum()),
                             not_explained=len(ne), split_wrong=int(ne.split.sum()), colliders=len(col), collider_split=int(col.split.sum()),
                             spurious=len(sp), spurious_split=int(sp.split.sum()),
                             accuracy=round(((ex.split.sum() + (~ne.split).sum()) / max(1, len(ex) + len(ne))), 3)))
    tri = pd.DataFrame(rows)
    lines += ["## Triangles against the network's exact s", "",
              "explained = exact s < 0.2 (split is right); not explained = exact s >= 0.2 (keep is right); colliders = exact s > 1;",
              "spurious = A, C independent in the network (the base graph's A-C edge is false). accuracy: on explained + not explained.", ""]
    lines += table(tri, list(tri.columns))

    # near the threshold
    band = []
    bins = [-np.inf, 0.01, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1, np.inf]
    real = tests[tests.kind != "spurious"]
    for m in ("exact", "sample"):
        x = real[real.method == m]
        g = x.groupby(pd.cut(x.true_s, bins), observed=True)
        band.append(pd.DataFrame(dict(method=m, true_s=[str(i) for i in g.size().index], triangles=g.size().values,
                                      split_pct=(100 * g.split.mean()).round(1).values)))
    band = pd.concat(band)
    lines += ["## Share split, by the network's exact s (non-spurious triangles, all networks)", ""] + table(band, list(band.columns))

    # sample vs exact
    e = tests[tests.method == "exact"].set_index(["network", "a", "b", "c"])
    s = tests[tests.method == "sample"].set_index(["network", "a", "b", "c"])
    j = e[["split"]].join(s[["split", "decision", "how", "pairs"]], lsuffix="_exact", rsuffix="_sample")
    agree = pd.crosstab(j.decision, j.split_exact.map({True: "exact splits", False: "exact keeps"}))
    lines += ["## cmi_sample against cmi_exact (same table)", "", "rows: cmi_sample's outcome (small = split, large = keep, borderline = keep)", ""]
    lines += table(agree.reset_index(), ["sample outcome"] + list(agree.columns))
    how = s.groupby("network").agg(sampled=("how", lambda h: int((h == "sampled").sum())),
                                    exact_switch=("how", lambda h: int((h == "exact switch").sum())),
                                    mean_pairs=("pairs", lambda p: int(p.mean()))).reindex(NETWORKS).reset_index()
    lines += ["How cmi_sample ended (exact switch: the next batch would have passed 20,000 pairs per stream)", ""] + table(how, list(how.columns))

    # graph level, with other methods
    comp = pd.read_csv(paths.RESULTS_DIR / "ground_truth" / "comparison_table.csv")
    comp = comp[comp.method.isin(OTHERS)][["network", "method", "seconds", "link_precision", "link_recall", "link_f1"]]
    mine = runs[["network", "method", "seconds", "link_precision", "link_recall", "link_f1"]]
    allm = pd.concat([comp, mine])
    allm["seconds"] = [v if isinstance(v, str) and not v.replace(".", "", 1).isdigit() else float(v) for v in allm.seconds]
    order = OTHERS + ["DIADA V1 (two-sided)", "DIADA V1.cmi_exact", "DIADA V1.cmi_sample"]
    for metric, title in (("link_f1", "Link F1 (arcs, direction ignored)"), ("link_precision", "Link precision"),
                          ("link_recall", "Link recall"), ("seconds", "Time (seconds, whole method)")):
        p = allm.pivot(index="method", columns="network", values=metric).reindex(order)[NETWORKS]
        num = lambda v: f"{v:.2f}" if v < 10 else f"{v:.0f}"
        fmt = (lambda v: v if isinstance(v, str) else "—" if pd.isna(v) else num(v)) if metric == "seconds" else (lambda v: "—" if pd.isna(v) else f"{v:.2f}")
        lines += [f"## {title}", ""] + table(p.reset_index(), ["method"] + NETWORKS, lambda v: v if v in order else fmt(v))
    t = runs[runs.method != "DIADA V1 (two-sided)"].pivot_table(index="method", columns="network", values="test_seconds").reindex(columns=NETWORKS)
    lines += ["## Time of the split step alone (seconds)", ""] + table(t.reset_index(), ["method"] + NETWORKS, lambda v: f"{v:.2f}" if not isinstance(v, str) else v)
    (BASE / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
