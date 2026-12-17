"""
Step 3, serve: when a target arrives (a column of a lake table), find its links in the graph and rebuild, on the
target table's rows, every linked column of another table. Nothing but the graph, step 1's joins and the lake itself
is needed: no wide table is stored.

  route     a link found in the target table's own wide table (base = the target's table): the column as joined there,
            through step 1's join. A link found in the wide table of another base U (the target's table was joined to
            U): U's column, reduced to one row per value of U's join column, joined back to the target's rows (with
            pairs = all, a column of a third table o joined into U goes the same way, through U). Several bases found
            the link: the target's own wide table first, then the strongest link
  left out  the target table's own columns (the model gets the query's own features separately); a route whose join on
            the target's side uses a column the query may not use (join_columns; default: every column but the
            target); a route through U whose join column for the third table is a copy of the target (|correlation|
            > 0.99 on the target's rows, numeric targets)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .information import Tables, reduce
from .io import table_paths


class Graph:
    """what step 2 stored for a lake (build.build's output folder), ready to serve targets"""

    def __init__(self, out_dir, lake=None, cache_tables: int = 400):
        """lake: where the tables are now (a folder or a {name: file} mapping), if not where they were built"""
        self.dir = Path(out_dir)
        self.meta = json.loads((self.dir / "build.json").read_text())
        if lake is None:
            self.paths = {k: Path(v) for k, v in self.meta["paths"].items()}
        else:
            got = table_paths(lake)
            self.paths = {k: got[k] for k in self.meta["paths"]}
        self.tab = list(self.paths)
        self.nodes = pd.read_parquet(self.dir / "nodes.parquet")
        self.joins = pd.read_parquet(self.dir / "joins.parquet")
        j = self.joins[self.joins.chosen]
        self.J = {(a, b): (x, y) for a, b, x, y in zip(j.base, j.added, j.base_column, j.added_column)}
        need = {}
        for (a, b), (x, y) in self.J.items():
            need.setdefault(a, set()).add(x)
            need.setdefault(b, set()).add(y)
        self.edges = pd.read_parquet(self.dir / "edges.parquet")
        self._ea = np.argsort(self.edges.a.to_numpy(), kind="stable")
        self._eb = np.argsort(self.edges.b.to_numpy(), kind="stable")
        self._a = self.edges.a.to_numpy()[self._ea]
        self._b = self.edges.b.to_numpy()[self._eb]
        self.node_of = {(t, c): i for i, t, c in zip(self.nodes.node, self.nodes.table, self.nodes.column)}
        self.first = self.nodes.groupby("table").node.min().to_dict()  # node id of each table's first column
        self.tables = Tables(self.paths, need, cache_tables)

    def preload(self, tables=None) -> float:
        """read the lake's tables into memory (all, or the given ones; at most cache_tables are kept): seconds"""
        t0 = time.perf_counter()
        for t in (tables or self.tab)[: self.tables.size]:
            self.tables(t)
        return time.perf_counter() - t0

    def node(self, table: str, column: str) -> int:
        return self.node_of[(table, column)]

    def links(self, node: int) -> pd.DataFrame:
        """every link of a node: other node, MI, base table, kind (one row per base that found it)"""
        e = self.edges
        ia = self._ea[np.searchsorted(self._a, node, "left"):np.searchsorted(self._a, node, "right")]
        ib = self._eb[np.searchsorted(self._b, node, "left"):np.searchsorted(self._b, node, "right")]
        out = pd.DataFrame({"node": np.r_[e.b.to_numpy()[ia], e.a.to_numpy()[ib]],
                            "mi": np.r_[e.mi.to_numpy()[ia], e.mi.to_numpy()[ib]],
                            "base": np.r_[e.base.to_numpy()[ia], e.base.to_numpy()[ib]],
                            "kind": np.r_[e.kind.to_numpy()[ia], e.kind.to_numpy()[ib]]})
        out["base"] = [self.tab[b] for b in out.base]
        out["table"] = self.nodes.table.to_numpy()[out.node.to_numpy()] if len(out) else []
        out["column"] = self.nodes.column.to_numpy()[out.node.to_numpy()] if len(out) else []
        return out

    def neighbours(self, node: int) -> pd.Series:
        """the merged graph around a node: other node -> strongest MI"""
        l = self.links(node)
        return l.groupby("node").mi.max().sort_values(ascending=False, kind="stable")

    # ------------------------------------------------------------------ rebuilding columns on the target's rows

    def _at_base(self, b: str, o: str, i: int):
        """column i of table o on the rows of base b (o == b, or o joined into b by step 1)"""
        B = self.tables(b)
        if o == b:
            return B.v[i], bool(B.num[i])
        A = self.tables(o)
        bc, ac = self.J[(b, o)]
        gk, u = B.key[bc]
        keep, vals = A.per_key(ac)
        v = vals[keep.index(i)]
        pos = np.append(A.key[ac][1].get_indexer(u), -1)[gk]
        return np.where(pos >= 0, v[pos], np.float32(np.nan) if A.num[i] else -1), bool(A.num[i])

    def _to_target(self, x, num: bool, b: str, t: str):
        """values on base b's rows -> the target table t's rows, through step 1's join of t into b"""
        B, Q = self.tables(b), self.tables(t)
        bc, tc = self.J[(b, t)]
        gk, u = B.key[bc]
        r = reduce(x if num else np.asarray(x, np.int64), num, gk, len(u))
        gt, ut = Q.key[tc]
        pos = np.append(u.get_indexer(ut), -1)[gt]
        return np.where(pos >= 0, r[pos], np.nan if num else -1)

    def column(self, b: str, o: str, i: int, t: str):
        """column i of table o, as seen from base b, on the target table t's rows: (values, numeric?)"""
        x, num = self._at_base(b, o, i)
        if b != t:
            x = self._to_target(x, num, b, t)
        return x, num

    def _frame(self, items, t):
        """items: (name, table o, position i, base b, mi) -> DataFrame row-aligned with t's rows, MI per column"""
        out, mi = {}, {}
        for name, o, i, b, m in items:
            x, num = self.column(b, o, i, t)
            if num:
                x = np.asarray(x, np.float64)
                if np.isfinite(x).sum() and np.nanstd(x) > 0:
                    out[name] = x.astype(np.float32)
                    mi[name] = float(m)
            else:
                x = np.asarray(x, np.int64)
                if len(np.unique(x[x >= 0])) > 1:
                    out[name] = pd.Categorical.from_codes(np.where(x >= 0, x, -1), categories=self.tables(o).labels[i])
                    mi[name] = float(m)
        return pd.DataFrame(out), pd.Series(mi, dtype=float)

    def serve(self, table: str, column: str, join_columns=None, copy_check: bool = True, include_own: bool = False):
        """the target's linked columns on its table's rows. Returns (frame, mi, info): frame row-aligned with the
        table's rows (numbers as float32, categories as pandas categoricals), mi = link strength per column,
        info = counts and seconds (read_s: reading lake tables not yet in memory, part of rebuild_s; preload() first
        to time a warm service)"""
        t0 = time.perf_counter()
        r0 = self.tables.read_s
        t = table
        y = self.node(t, column)
        l = self.links(y)
        linked = int(l[l.table != t].node.nunique())
        if not include_own:
            l = l[l.table != t]
        l = l.copy()
        l["own"] = l.base == t
        l["on"] = [self.J[(t, o)][0] if b == t else self.J[(b, t)][1] for b, o in zip(l.base, l.table)]
        allowed = set(self.tables(t).cols) - {column} if join_columns is None else set(join_columns) - {column}
        via_hidden = ~l.on.isin(allowed).to_numpy()
        via_copy = np.zeros(len(l), bool)
        if copy_check and len(l):
            Q = self.tables(t)
            yv = np.asarray(Q.v[Q.index(column)], float) if Q.num[Q.index(column)] else None
            seen = {}
            for r, (b, o, kind) in enumerate(zip(l.base, l.table, l.kind)):
                if yv is None or kind == 0 or b in (t, o):
                    continue
                k = (b, self.J[(b, o)][0])
                if k not in seen:
                    B = self.tables(b)
                    i = B.index(k[1])
                    seen[k] = bool(B.num[i]) and _is_copy(self._to_target(B.v[i], True, b, t), yv)
                via_copy[r] = seen[k]
        good = l[~via_hidden & ~via_copy].sort_values(["own", "mi"], ascending=False, kind="stable").drop_duplicates("node")
        t1 = time.perf_counter()
        items = [(f"{o}__{c}", o, int(n) - self.first[o], b, m) for n, o, c, b, m in zip(good.node, good.table, good.column, good.base, good.mi)]
        frame, mi = self._frame(items, t)
        info = dict(table=t, target=column, rows=self.tables(t).n, linked=linked, routes=len(good), served=frame.shape[1],
                    own_wide=int(good.own.sum()), other_wide=int((~good.own).sum()), left_out=linked - len(good),
                    via_hidden=int(l[via_hidden].node.nunique()), via_copy=int(l[via_copy].node.nunique()),
                    tables=int(good.table.nunique()), lookup_s=t1 - t0, rebuild_s=time.perf_counter() - t1,
                    read_s=self.tables.read_s - r0, seconds=time.perf_counter() - t0)
        return frame, mi, info

    def whole(self, table: str, exclude_columns=()):
        """the table's wide table of step 1 (every column of every chosen join), on its rows: the 'whole table'
        baseline, without the table's own columns"""
        t0 = time.perf_counter()
        items = []
        for (a, o), (bc, ac) in self.J.items():
            if a != table:
                continue
            A = self.tables(o)
            for i, c in enumerate(A.cols):
                if c != ac and f"{o}__{c}" not in exclude_columns:
                    items.append((f"{o}__{c}", o, i, table, np.nan))
        frame, _ = self._frame(items, table)
        return frame, time.perf_counter() - t0


def _is_copy(x, y) -> bool:
    k = np.isfinite(x) & np.isfinite(y)
    return bool(k.sum() > 10 and x[k].std() > 0 and y[k].std() > 0 and abs(np.corrcoef(x[k], y[k])[0, 1]) > 0.99)
