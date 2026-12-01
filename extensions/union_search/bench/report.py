"""
One table per base: for every candidate, its type, our verdict, the plain graph comparison, DUST's
enrichment (k = 500), and the downstream utility.

Run with:  python extensions/union_search/bench/report.py   (after ours.py, dust_baseline.py, utility.py)
Writes extensions/union_search/bench/results/report.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RES = Path(__file__).parent / "results"


def main():
    v = pd.read_csv(RES / "ours_verdicts.csv")
    u = pd.read_csv(RES / "utility.csv")
    d = pd.read_csv(RES / "dust_selection.csv")
    d = d[d.k == 500][["base", "candidate", "enrichment"]].rename(columns={"enrichment": "DUST_k500"})
    r = v.merge(u, on=["base", "candidate"]).merge(d, on=["base", "candidate"], how="left")
    r["graph_diff"] = r.graph_added + r.graph_lost
    cols = ["base", "candidate", "expected", "verdict", "verdict_columns", "category_ok", "graph_added", "graph_lost",
            "DUST_k500", "gain_Qtest", "gain_fulltest", "gain_Qtest_withS"]
    r[cols].to_csv(RES / "report.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        for b, g in r.groupby("base"):
            print(f"\n=== {b}")
            out = g[cols[1:]].copy()
            for c in ("gain_Qtest", "gain_fulltest", "gain_Qtest_withS"):
                out[c] = out[c].map(lambda x: f"{x:+.1%}")
            out["DUST_k500"] = out["DUST_k500"].map(lambda x: f"{x:.2f}")
            print(out.to_string(index=False))
    known = r[r.expected.notna()]
    print(f"\nour verdict correct: {int(known.category_ok.sum())}/{len(known)}")


if __name__ == "__main__":
    main()
