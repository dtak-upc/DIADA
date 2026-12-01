"""
Serving rules: which of the target's columns to send, from what the organization stores (DIADA's graph with its link
scores, the wide table's 10-bucket codes). Neither changes the tables.

  top_k           the target's linked columns with the k highest DIADA scores with the target (all if fewer)
  markov_blanket  greedy selection over the target's linked columns with conditional information (CMIM-style,
                  Fleuret 2004, conditioning on one chosen column at a time; IAMB's grow and shrink, Tsamardinos et
                  al. 2003), with prune.Tester's cascade for every estimate:
                    grow    score(X) = MI(T; X) if nothing is chosen, else min over chosen S of CMI(T; X | S);
                            X is eligible if score(X) >= MARGIN_KEEP * MI(T; X) (it keeps at least 20% of its own
                            information about T given every chosen column); add the eligible X with the highest score;
                            stop when none is eligible
                    shrink  drop a chosen S if some other chosen S' leaves it less than MARGIN_KEEP of MI(T; S)
                            (CMI(T; S | S') < MARGIN_KEEP * MI(T; S)), the weakest such first, until none
  duplicates      once, without a target: linked columns with MI(A; C) / min(H(A), H(C)) >= DUPLICATE form groups
                  (connected components of such pairs); each group's representative is its column with the highest
                  total link strength; the others are not offered for serving (stored as aliases)
  adaptive        greedy over the target's links (non-representatives excluded): score(X) = MI(T; X) * (1 - mean
                  over chosen S of NMI(X; S)), the target information not shared with what is already chosen (a
                  scale-free mRMR, Peng et al. 2005); add the best; stop when the best score < stop * the largest
                  MI(T; X) among the candidates
"""

from __future__ import annotations

MARGIN_KEEP = 0.2
DUPLICATE = 0.9  # normalized overlap at which two linked columns count as near-duplicates


def top_k(g, target: str, k: int) -> list:
    nb = sorted(g.N[target], key=lambda u: (-g.z[frozenset((target, u))], u))
    return nb[:k]


def markov_blanket(tester, target: str, candidates) -> list:
    cand = sorted(candidates)
    mi = {x: tester.mi(target, x) for x in cand}
    chosen = []
    left = [x for x in cand if mi[x] > 0]
    while left:
        best, best_score = None, -1.0
        for x in left:
            score = mi[x] if not chosen else min(tester.cmi(target, x, s) for s in chosen)
            if score >= MARGIN_KEEP * mi[x] and score > best_score:
                best, best_score = x, score
        if best is None:
            break
        chosen.append(best)
        left.remove(best)
    changed = True
    while changed and len(chosen) > 1:
        changed = False
        expl = [(min(tester.cmi(target, s, o) for o in chosen if o != s) / mi[s], s) for s in chosen]
        ratio, s = min(expl)
        if ratio < MARGIN_KEEP:
            chosen.remove(s)
            changed = True
    return sorted(chosen)


def duplicate_groups(g, tester) -> dict:
    """column -> its group's representative (only columns in a near-duplicate group of 2+)"""
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for e in g.z:
        a, c = sorted(e)
        if tester.nmi(a, c) >= DUPLICATE:
            ra, rc = find(a), find(c)
            if ra != rc:
                parent[max(ra, rc)] = min(ra, rc)
    groups = {}
    for x in list(parent):
        groups.setdefault(find(x), set()).add(x)
    for r in list(groups):
        groups[r].add(r)
    strength = lambda x: sum(g.z[frozenset((x, u))] for u in g.N[x])
    rep = {}
    for members in groups.values():
        best = max(sorted(members), key=strength)
        for m in members:
            rep[m] = best
    return rep


def adaptive(tester, target: str, candidates, stop: float, rep: dict | None = None) -> list:
    rep = rep or {}
    cand = sorted(x for x in candidates if rep.get(x, x) == x)
    rel = {x: tester.mi(target, x) for x in cand}
    if not cand or max(rel.values()) <= 0:
        return []
    top = max(rel.values())
    chosen, left = [], [x for x in cand if rel[x] > 0]
    while left:
        def score(x):
            return rel[x] * (1 - (sum(tester.nmi(x, s) for s in chosen) / len(chosen) if chosen else 0.0))
        best = max(left, key=lambda x: (score(x), x))
        if score(best) < stop * top:
            break
        chosen.append(best)
        left.remove(best)
    return sorted(chosen)
