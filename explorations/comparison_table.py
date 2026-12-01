"""
The comparative table of DIADA (V0, V1 two-sided, V1.cmi_exact, V1.cmi_sample) and other dependency /
causal-structure methods on the bnlearn networks, from the result files of:
  explorations/compare_bnlearn.py     asia, sachs, child, insurance, alarm   (results/ground_truth/compare)
  explorations/scaling_bnlearn.py     hailfinder, win95pts, andes, pigs      (results/ground_truth/scaling)
  explorations/v1_cmi_experiment.py   V1 two-sided, V1.cmi_exact, V1.cmi_sample, all nine (results/v1_cmi)
All at 20,000 rows (pgmpy forward sampling, seed 0), each method alone on the machine, single
threaded, time = the method's own call with data and libraries loaded.

  link F1 / precision / recall   against the network's arcs (direction ignored)
  dependence precision           found pairs that are dependent in the network
  V1.cmi_*                       time = the base (two-sided LIMA) + the split step
The old V2 / V3 variants are left out (superseded by V1.cmi).

Run with:  python explorations/comparison_table.py
Writes results/ground_truth/comparison_table.{csv,md}
"""

from __future__ import annotations

import pandas as pd

from diada import paths

BASE = paths.RESULTS_DIR / "ground_truth"
NETWORKS = ["asia", "sachs", "child", "insurance", "alarm", "hailfinder", "win95pts", "andes", "pigs"]
SIZES = {"asia": 8, "sachs": 11, "child": 20, "insurance": 27, "alarm": 37, "hailfinder": 56, "win95pts": 76, "andes": 223, "pigs": 441}
ORDER = ["DIADA V0", "DIADA V1 (two-sided)", "DIADA V1.cmi_exact", "DIADA V1.cmi_sample", "G-test pairs", "G-test level 1",
         "PC-stable", "MMPC", "Chow-Liu", "FD exact", "AFD 5%", "AFD 10%"]
LABEL = {"DIADA V0": "DIADA V0 (published)", "DIADA V1 (two-sided)": "DIADA V1 (two-sided test, no splits)",
         "DIADA V1.cmi_exact": "DIADA V1.cmi_exact (all pairs)", "DIADA V1.cmi_sample": "DIADA V1.cmi_sample (sequential)",
         "G-test pairs": "G-test, all pairs", "G-test level 1": "G-test + level 1 (PC depth 1)", "PC-stable": "PC-stable",
         "MMPC": "MMPC (pgmpy)", "Chow-Liu": "Chow-Liu tree", "FD exact": "exact FDs", "AFD 5%": "approx. FDs (g3 <= 5%)",
         "AFD 10%": "approx. FDs (g3 <= 10%)"}


def main() -> None:
    a = pd.read_csv(BASE / "compare" / "runs.csv")
    old = pd.read_csv(BASE / "compare" / "runs_timed_with_imports.csv")  # MMPC was not rerun after the timing fix
    a = pd.concat([a, old[old.method == "MMPC"]], ignore_index=True)
    b = pd.read_csv(BASE / "scaling" / "runs.csv")
    b = b[(b.rows == 20_000) & ~b.network.isin(a.network.unique())]
    v1 = pd.read_csv(paths.RESULTS_DIR / "v1_cmi" / "runs.csv")
    v1 = v1[v1.rows == 20_000].drop(columns="rows")
    r = pd.concat([a, b.drop(columns="rows"), v1[[c for c in v1.columns if c in a.columns]]], ignore_index=True)
    r = r[r.method.isin(ORDER)].drop_duplicates(["network", "method"], keep="last")
    r.to_csv(BASE / "comparison_table.csv", index=False)

    def cell(net, method, metric):
        x = r[(r.network == net) & (r.method == method)]
        if x.empty:
            return "n/r"
        x = x.iloc[0]
        if metric == "seconds":
            s = str(x.seconds)
            return s if not s.replace(".", "", 1).isdigit() else (f"{float(s):.2f}" if float(s) < 10 else f"{float(s):.0f}")
        return "—" if pd.isna(x[metric]) else f"{x[metric]:.2f}"

    lines = []
    for metric, title in (("link_f1", "Link F1 (direct links found, direction ignored)"), ("seconds", "Time (seconds)"),
                          ("link_precision", "Link precision"), ("link_recall", "Link recall"),
                          ("dep_precision", "Dependence precision (found pairs that are truly dependent)")):
        lines += [f"### {title}", "", "| method | " + " | ".join(f"{n} ({SIZES[n]})" for n in NETWORKS) + " |",
                  "|---|" + "---|" * len(NETWORKS)]
        for m in ORDER:
            lines.append(f"| {LABEL[m]} | " + " | ".join(cell(n, m, metric) for n in NETWORKS) + " |")
        lines.append("")
    # V1.cmi: the tested triangles against the network's exact s (explorations/v1_cmi_report.py)
    t = pd.read_csv(paths.RESULTS_DIR / "v1_cmi" / "tests.csv").merge(
        pd.read_csv(paths.RESULTS_DIR / "v1_cmi" / "triangles.csv").drop(columns="rows"), on=["network", "a", "b", "c"])
    t = t[t.true_mi >= 1e-10]  # leave out the base graph's false A-C edges (A, C independent in the network)
    t["right"] = (t.decision == "small") == (t.true_s < 0.2)
    lines += ["### DIADA V1.cmi: triangles A-B-C decided right (split if the network's exact s < 0.2, else keep)", "",
              "| | " + " | ".join(NETWORKS) + " |", "|---|" + "---|" * len(NETWORKS)]
    for m in ("exact", "sample"):
        x = t[t.method == m]
        lines.append(f"| V1.cmi_{m} | " + " | ".join(f"{x[x.network == n].right.mean():.3f}" for n in NETWORKS) + " |")
    lines.append("| triangles | " + " | ".join(str(int((t[t.method == 'exact'].network == n).sum())) for n in NETWORKS) + " |")
    lines += ["", "n/r = not run in this harness; — = no result (time limit); times in seconds, single-threaded, 20,000 rows."]
    (BASE / "comparison_table.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
