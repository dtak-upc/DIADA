"""
Organize: split a wide table into tables from its dependence graph (DIADA's edges), target-agnostically.

Serving rule: to predict column v, send every table that contains v; v receives S(v), the union of those tables
minus v. Per target v, with N(v) the columns linked to v:
  relevant  |S(v) & N(v)|   linked columns sent (higher is better)
  missed    |N(v) - S(v)|   linked columns not sent
  noise     |S(v) - N(v)|   columns sent that are not linked to v (lower is better)
Redundancy: copies = (columns stored over all tables) - (distinct columns): every extra copy of a column.

Objective (higher is better), summed over all targets:
  value of the linked columns served - C_NOISE * noise columns served - C_COPY * copies
  C_NOISE = C_COPY = 1: every wasted column costs 1, a noise column sent or a duplicated column stored.

Both algorithms:
  1. cover    every link sits inside some table, and every table is a clique (all its columns linked to each other):
              no target misses a linked column and no table brings noise. Greedy: take the uncovered link between
              the columns with the most links to cover, grow it into a clique by repeatedly adding the column linked
              to every member that covers the most uncovered links, stop when no column covers a new one.
  2. improve  repeatedly apply the change that raises the objective most, until none does.
  3. whole    for each connected group of columns, keep it as one table instead if that scores higher (a group so
              interconnected that a single table is cheaper than its overlapping cliques).
Base (link strength ignored): every link is worth 1 and must be kept; the only change is merging two overlapping
  tables (it removes the duplicated columns they share and adds noise where their columns are not linked).
Strength-aware (DIADA's score z; links are z > 4): a link is worth 1 if strong (z > 10), 0.5 if medium (6-10),
  0.25 if weak (4-6), and links may be given up: the changes are merging two tables, dropping a table, and removing
  a column from a table. A weak link that needs its own copies is dropped; strong links stay.
Columns with no link are kept alone (a one-column table: no copies, nothing to send).

Also scored: whole (one table), components (one table per connected component: DIADA's current output),
per column (one table per column: it and its linked columns; served alone, not by the union rule).

Edges: results/augbench/edge_strength/augbench_edges.csv (edge_strength.py augbench ...; DIADA E, cap 3) and
results/edge_strength/rows_edges.csv (covertype, all rows); columns: results/augbench/edge_strength/columns.json.
Writes results/organize/summary.csv and results/organize/<lake>_designs.json.
Run with:  python explorations/organize.py [lakes ...]
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EDGES = ROOT / "results/augbench/edge_strength/augbench_edges.csv"
COVER_EDGES = ROOT / "results/edge_strength/rows_edges.csv"
COLUMNS = ROOT / "results/augbench/edge_strength/columns.json"
OUT = ROOT / "results/organize"
STRONG, MEDIUM = 10.0, 6.0   # DIADA score tiers: strong > 10, medium 6-10, weak 4-6
C_NOISE, C_COPY = 1.0, 1.0   # every wasted column costs 1: a noise column sent, or a duplicated column stored


class Graph:
    def __init__(self, cols: list, edges: pd.DataFrame):
        self.cols = list(cols)
        self.N = {c: set() for c in self.cols}
        self.z = {}
        for a, b, z in zip(edges.a, edges.b, edges.z):
            self.N.setdefault(a, set()).add(b)
            self.N.setdefault(b, set()).add(a)
            self.z[frozenset((a, b))] = float(z)
        self.cols = sorted(self.N)

    def links(self, strong_only: bool = False) -> set:
        return {e for e, z in self.z.items() if not strong_only or z > STRONG}


# ------------------------------------------------------------------ scoring

def served(tables: list, v: str) -> set:
    s = set()
    for t in tables:
        if v in t:
            s |= t
    s.discard(v)
    return s


def score(g: Graph, tables: list, per_column: bool = False) -> dict:
    rel = missed = noise = 0
    srel = smissed = 0
    for v in g.cols:
        s = set(g.N[v]) if per_column else served(tables, v)
        nv = g.N[v]
        rel += len(s & nv)
        missed += len(nv - s)
        noise += len(s - nv)
        strong = {u for u in nv if g.z[frozenset((u, v))] > STRONG}
        srel += len(s & strong)
        smissed += len(strong - s)
    stored = sum(len(t) for t in tables)
    n = len(g.cols)
    return dict(tables=sum(len(t) > 1 for t in tables), copies=stored - n, copies_per_column=(stored - n) / n,
                sent_per_target=(rel + noise) / n, noise_per_target=noise / n,
                relevant_share=rel / max(rel + missed, 1), strong_relevant_share=srel / max(srel + smissed, 1))


# ------------------------------------------------------------------ the algorithms

def cover(g: Graph, must: set) -> list:
    """cliques of the full graph until every link in `must` sits inside one"""
    uncovered = set(must)
    deg = defaultdict(int)
    for e in uncovered:
        for c in e:
            deg[c] += 1
    # seeds: the links between the columns with the most links to cover first (fixed order, ties by name)
    order = sorted(uncovered, key=lambda e: (-sum(deg[c] for c in e), sorted(e)))
    tables = []
    for e in order:
        if e not in uncovered:
            continue
        t = set(e)
        cand = set.intersection(*(g.N[c] for c in t)) - t
        gain = {x: sum(frozenset((x, m)) in uncovered for m in t) for x in cand}  # uncovered links x would cover
        wt = {x: sum(g.z[frozenset((x, m))] for m in t) for x in cand}
        while cand:
            x = max(cand, key=lambda x: (gain[x], wt[x], x))
            if gain[x] == 0:
                break
            t.add(x)
            cand &= g.N[x]
            cand.discard(x)
            for y in cand:
                f = frozenset((x, y))
                gain[y] += f in uncovered
                wt[y] += g.z[f]
        for a, b in itertools.combinations(t, 2):
            uncovered.discard(frozenset((a, b)))
        tables.append(frozenset(t))
    return tables


class State:
    """a design: tables (2+ columns; a column in none is stored alone), and the objective's local changes.
    Objective (higher is better) = value of the linked columns served - C_NOISE * noise served - C_COPY * copies,
    summed over all targets; a linked column u served to v is worth val(v, u).
    cnt[v][u] = how many tables hold both v and u, so u is served to v iff cnt[v][u] > 0: a change's effect is read
    from the pairs whose count crosses zero (no unions to rebuild)."""

    def __init__(self, g: Graph, tables: list, val):
        self.g, self.val = g, val
        self.T, self.next = {}, 0
        self.owner = defaultdict(set)
        self.cnt = defaultdict(lambda: defaultdict(int))
        self.apply((), [t for t in tables if len(t) > 1])

    def pair_delta(self, drop, add) -> dict:
        d = defaultdict(int)
        for ts, sign in (([self.T[i] for i in drop], -1), (add, 1)):
            for t in ts:
                for v in t:
                    for w in t:
                        if v != w:
                            d[(v, w)] += sign
        return d

    def gain(self, drop, add) -> float:
        """objective change of replacing tables `drop` by tables `add`"""
        out = 0.0
        for (v, w), dv in self.pair_delta(drop, add).items():
            if dv:
                c = self.cnt[v].get(w, 0)
                before, after = c > 0, c + dv > 0
                if before != after:
                    x = self.val(v, w) if w in self.g.N[v] else -C_NOISE
                    out += x if after else -x
        A = set().union(*(self.T[i] for i in drop), *add)
        stored_before = sum(1 for v in A if self.owner[v])
        stored_after = sum(1 for v in A if (self.owner[v] - set(drop)) or any(v in t for t in add))
        dcopies = (sum(len(t) for t in add) - sum(len(self.T[i]) for i in drop)) - (stored_after - stored_before)
        return out - C_COPY * dcopies

    def apply(self, drop, add) -> list:
        for (v, w), dv in self.pair_delta(drop, add).items():
            if dv:
                self.cnt[v][w] += dv
                if self.cnt[v][w] == 0:
                    del self.cnt[v][w]
        for i in drop:
            for c in self.T.pop(i):
                self.owner[c].discard(i)
        new = []
        for t in add:
            if len(t) > 1:
                self.T[self.next] = frozenset(t)
                for c in t:
                    self.owner[c].add(self.next)
                new.append(self.next)
                self.next += 1
        return new

    def moves(self, i, pruning: bool):
        """the changes involving table i: merge with a table it overlaps substantially (at least 2 shared columns
        and half of the smaller table: merging tables that barely overlap adds much noise for few copies); with
        pruning, also drop it or remove one of its columns"""
        t = self.T[i]
        shared = defaultdict(int)
        for c in t:
            for j in self.owner[c]:
                if j != i:
                    shared[j] += 1
        for j, k in shared.items():
            if k >= 2 and 2 * k >= min(len(t), len(self.T[j])):
                yield ("merge", min(i, j), max(i, j)), (min(i, j), max(i, j)), (t | self.T[j],)
        if pruning:
            yield ("drop", i), (i,), ()
            if len(t) > 2:
                for c in sorted(t):
                    yield ("remove", i, c), (i,), (t - {c},)


def improve(g: Graph, tables: list, val, pruning: bool) -> list:
    """apply the best improving change until none improves the objective. Lazy greedy: candidates sit in a heap with
    the gain they had when scored; the top one is re-scored and applied only if it still beats the next one,
    otherwise it goes back with its new gain (changes to tables that no longer exist are discarded)"""
    import heapq
    st = State(g, tables, val)
    heap, seen = [], set()

    def push(i):
        for key, drop, add in st.moves(i, pruning):
            if key not in seen:
                seen.add(key)
                gn = st.gain(drop, add)
                if gn > 1e-9:
                    heapq.heappush(heap, (-gn, str(key), key, drop, add))

    for i in list(st.T):
        push(i)
    while heap:
        _, sk, key, drop, add = heapq.heappop(heap)
        if any(i not in st.T for i in drop):
            continue
        gn = st.gain(drop, add)
        if gn <= 1e-9:
            seen.discard(key)
            continue
        if heap and gn < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-gn, sk, key, drop, add))
            continue
        new = st.apply(drop, add)
        for i in new:
            push(i)
    return list(st.T.values())


def objective(g: Graph, tables: list, val, cols) -> float:
    """value of the linked columns served - C_NOISE * noise - C_COPY * copies, over the columns `cols`"""
    tot = 0.0
    for v in cols:
        s = served(tables, v)
        nv = g.N[v]
        tot += sum(val(v, u) for u in s & nv) - C_NOISE * len(s - nv)
    stored = sum(len(t) for t in tables)
    distinct = len(set().union(*tables)) if tables else 0
    return tot - C_COPY * (stored - distinct)


def value_of(g: Graph, strength: bool):
    if not strength:
        return lambda v, u: 1.0
    def val(v, u):
        z = g.z[frozenset((v, u))]
        return 1.0 if z > STRONG else (0.5 if z > MEDIUM else 0.25)
    return val


def organize(g: Graph, strength: bool) -> tuple[list, float]:
    """1. cover every link with cliques (no noise, nothing missed); 2. improve: base = merges only (every link is
    kept); strength-aware = merges, drops and column removals, links valued by their strength tier"""
    t0 = time.perf_counter()
    tables = cover(g, g.links())
    val = value_of(g, strength)
    tables = improve(g, tables, val, pruning=strength)
    # a group of columns so interconnected that one table is cheaper: keep it whole (the greedy changes cannot get
    # there, as the first merges add noise before any copies disappear)
    out = []
    for comp in components(g):
        if len(comp) < 2:
            continue
        mine = [t for t in tables if t <= comp]
        out += [comp] if objective(g, [comp], val, comp) > objective(g, mine, val, comp) else mine
    tables = out
    covered = set().union(*tables) if tables else set()
    tables += [frozenset([c]) for c in g.cols if c not in covered]
    return tables, time.perf_counter() - t0


def components(g: Graph) -> list:
    seen, out = set(), []
    for c in g.cols:
        if c in seen:
            continue
        comp, stack = set(), [c]
        seen.add(c)
        while stack:
            x = stack.pop()
            comp.add(x)
            for y in g.N[x] - seen:
                seen.add(y)
                stack.append(y)
        out.append(frozenset(comp))
    return out


# ------------------------------------------------------------------ run

def load(lake: str) -> Graph:
    cols = json.loads(COLUMNS.read_text()).get(lake) if COLUMNS.exists() else None
    if lake == "covertype":
        e = pd.read_csv(COVER_EDGES)
        e = e[e.rows == e.rows.max()]
    else:
        e = pd.read_csv(EDGES)
        e = e[e.lake == lake]
    return Graph(cols or sorted(set(e.a) | set(e.b)), e)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lakes = sys.argv[1:] or ["credit_tj", "steel_tj", "eyemove_tj", "jannis_tj", "miniboone_tj", "bioresponse_tj",
                             "covertype", "school"]
    rows = []
    for lake in lakes:
        g = load(lake)
        pairs = len(g.cols) * (len(g.cols) - 1) // 2
        designs = {"whole table": ([frozenset(g.cols)], 0.0), "components": (components(g), 0.0),
                   "per column": ([frozenset({c} | g.N[c]) for c in g.cols], 0.0),
                   "base": organize(g, strength=False), "strength-aware": organize(g, strength=True)}
        for name, (tables, sec) in designs.items():
            r = dict(lake=lake, columns=len(g.cols), links=len(g.z), linked_share=len(g.z) / pairs,
                     strong_links=len(g.links(True)), design=name, **score(g, tables, per_column=name == "per column"),
                     seconds=sec)
            rows.append(r)
            print(f"[{lake}] {name:15s} tables {r['tables']:>5}  copies/column {r['copies_per_column']:5.2f}  "
                  f"sent {r['sent_per_target']:6.1f}  noise {r['noise_per_target']:6.1f}  relevant {r['relevant_share']:6.1%}  "
                  f"strong relevant {r['strong_relevant_share']:6.1%}  {sec:.1f} s", flush=True)
        (OUT / f"{lake}_designs.json").write_text(json.dumps(
            {name: [sorted(t) for t in tables if len(t) > 1] for name, (tables, _) in designs.items()
             if name in ("base", "strength-aware", "components")}, indent=1))
        out = pd.DataFrame(rows)
        if (OUT / "summary.csv").exists():  # keep the other lakes' rows
            prev = pd.read_csv(OUT / "summary.csv")
            out = pd.concat([prev[~prev.lake.isin(out.lake.unique())], out], ignore_index=True)
        out.to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
