"""
CompiledLIMA: LIMA (lima.py) with step 3, the pattern search, compiled with Numba. Same output.

Profiling (explorations/lima_profile.py) shows step 3 is practically all of LIMA's time, spent per
pattern on small NumPy calls and Python bookkeeping (Betas, dictionaries, frozensets), which threads
cannot speed up (ParallelLIMA, parallel.py). Here the whole depth-first search is one compiled loop.

What the search needs per pattern Q: its node Beta and the Beta + soundness of the edge that created
it. LIMA's test for P + p looks up, for each q in P, the edge P - q -> P - q + p and the node
P - q + p. Patterns are grown by adding a predicate earlier in the order than all of the pattern's
(search(child, k) only adds k' < k), so p is the earliest predicate of Q = P - q + p and the edge
P - q -> Q is exactly the one that created Q (for |P| = 1: the root edge of p). So one table keyed by
the pattern holds everything; the key is a 128-bit Zobrist hash of the pattern's predicates (two sums
of random 64-bit words, so P - q and P + p are O(1) updates), in an open-addressing table (arrays).
Candidates as in Eclat: P + p needs its sibling (parent + p) created, sound and non-empty, so a
pattern only tries its siblings, not every earlier predicate (the same patterns are explored).

Step 2 (single predicates) stays LIMA's (Python, a fraction of a second; see empty_after for
predicates that never match, e.g. = on a unique column, which otherwise sample up to 0.0325 * rows^2 pairs). Optional max_size caps the
pattern size (an approximation; None = LIMA exactly; patterns of the cap's size are not stored, as no lookup
reaches them: the table holds the smaller ones only). n_jobs > 1 filters the long pair lists (those of
the small patterns hold millions of pairs) in parallel pieces, keeping their order: the same output.

Bitsets (default): every pattern's pairs are a subset of its root's pair list, so they are held as a bitset
over it and a child is its parent's bits AND the predicate's mask over the root's pairs (cached per root):
64 pairs per operation instead of one, and only counts are used, so the output is the same (search_bits).

Check: explorations/lima_profile.py compares the matrix with LIMA's; explorations/augbench/check_bitsets.py
compares search_bits with search.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .lima import _Y1, _Y2, DEFAULT_APPROX, DEFAULT_SEED, LIMA, Dataset

_KERNEL = None


def _kernel():
    """compile on first use (numba is optional for DIADA)"""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    from numba import njit, prange
    from numba.typed import List

    @njit(cache=True)
    def y1(n, Y1):
        return np.log(n) if n >= 1000 else Y1[n - 1]

    @njit(cache=True)
    def y2(n, Y2):
        if n >= 500:
            return np.float64(np.float32(1.0) / np.float32(n))
        return Y2[n - 1]

    @njit(cache=True)
    def norm(la, lb, ua, ub, Y1, Y2):
        lmlo = y1(la, Y1) - y1(lb, Y1)
        umlo = y1(ua, Y1) - y1(ub, Y1)
        return (lmlo - umlo) / np.sqrt((y2(la, Y2) + y2(lb, Y2)) + (y2(ua, Y2) + y2(ub, Y2)))

    @njit(cache=True)
    def cmp(a, b, op):
        if op == 0:
            return a == b
        if op == 1:
            return a != b
        if op == 2:
            return a > b
        if op == 3:
            return a <= b
        if op == 4:
            return a < b
        return a >= b

    @njit(cache=True, parallel=True)
    def pfilter(v, op, xs, ys, chunks):
        """the pairs (xs, ys) with v[x] op v[y], in order, in `chunks` parallel pieces"""
        n = xs.shape[0]
        step = (n + chunks - 1) // chunks
        counts = np.zeros(chunks, np.int64)
        m = np.empty(n, np.bool_)
        for c in prange(chunks):
            cnt = 0
            for t in range(c * step, min(n, (c + 1) * step)):
                r = cmp(v[xs[t]], v[ys[t]], op)
                m[t] = r
                cnt += r
            counts[c] = cnt
        start = np.zeros(chunks + 1, np.int64)
        for c in range(chunks):
            start[c + 1] = start[c] + counts[c]
        cx = np.empty(start[chunks], np.int32)
        cy = np.empty(start[chunks], np.int32)
        for c in prange(chunks):
            w = start[c]
            for t in range(c * step, min(n, (c + 1) * step)):
                if m[t]:
                    cx[w], cy[w] = xs[t], ys[t]
                    w += 1
        return cx, cy

    @njit(cache=True)
    def sfilter(v, op, xs, ys):
        m = np.empty(xs.shape[0], np.bool_)
        cnt = 0
        for t in range(xs.shape[0]):
            r = cmp(v[xs[t]], v[ys[t]], op)
            m[t] = r
            cnt += r
        cx = np.empty(cnt, np.int32)
        cy = np.empty(cnt, np.int32)
        w = 0
        for t in range(xs.shape[0]):
            if m[t]:
                cx[w], cy[w] = xs[t], ys[t]
                w += 1
        return cx, cy

    @njit(cache=True)
    def slot(K1, K2, mask, a1, a2):
        """the slot of key (a1, a2), or -1 - the empty slot where it would go (linear probing)"""
        i = (a1 ^ (a2 * np.int64(-7046029254386353131))) & mask
        while True:
            if K1[i] == a1 and K2[i] == a2:
                return i
            if K1[i] == 0 and K2[i] == 0:
                return -1 - i
            i = (i + 1) & mask

    @njit(cache=True)
    def grow(K1, K2, V):
        cap = K1.shape[0] * 2
        N1, N2 = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        NV = np.empty((cap, 5), np.int64)
        for i in range(K1.shape[0]):
            if K1[i] != 0 or K2[i] != 0:
                j = -1 - slot(N1, N2, cap - 1, K1[i], K2[i])
                N1[j], N2[j] = K1[i], K2[i]
                NV[j] = V[i]
        return N1, N2, NV

    @njit(cache=True)
    def search(vals, ocol, oop, roff, rxs, rys, rn, node_ab, edge_ab, R1, R2, Y1, Y2, explore, max_size, M,
               par_min, chunks):
        P = ocol.shape[0]
        cap = 1 << 16
        while cap < 4 * P:
            cap *= 2
        K1, K2 = np.zeros(cap, np.int64), np.zeros(cap, np.int64)  # (0, 0) = empty
        V = np.empty((cap, 5), np.int64)  # node a, node b, edge a, edge b, sound
        size = 0
        for i in range(P):
            j = -1 - slot(K1, K2, cap - 1, R1[i], R2[i])
            K1[j], K2[j] = R1[i], R2[i]
            V[j, 0], V[j, 1], V[j, 2], V[j, 3], V[j, 4] = node_ab[i, 0], node_ab[i, 1], edge_ab[i, 0], edge_ab[i, 1], 1
            size += 1
        qs = np.empty(P + 1, np.int64)  # the slots of the patterns P - q + p
        # Candidates (Eclat-style): P + p needs the edge P - last -> P - last + p, i.e. that its sibling
        # (parent + p) was created, sound and non-empty. So a frame's candidates are the usable siblings
        # created before it (all earlier in the order), not every earlier predicate: the same patterns.
        mem = np.empty(P + 1, np.int64)
        h1 = np.empty(P + 1, np.int64)
        h2 = np.empty(P + 1, np.int64)
        cur = np.zeros(P + 1, np.int64)
        ncand = np.zeros(P + 1, np.int64)
        kids = np.empty((P + 1, P), np.int64)  # kids[depth]: the usable children made so far by that frame
        nk = np.zeros(P + 1, np.int64)
        rootkids = np.empty(P, np.int64)  # roots usable as candidates of a root: node a != 1 (root edges are sound)
        nr = 0
        for i in range(P):
            if node_ab[i, 0] != 1:
                rootkids[nr] = i
                nr += 1
        xsS = List()
        ysS = List()
        for _ in range(P + 1):
            xsS.append(np.empty(0, np.int32))
            ysS.append(np.empty(0, np.int32))
        patterns = 0
        scanned = 0
        r = 0  # rootkids[:r] are < i
        for i in range(P):
            while r < nr and rootkids[r] < i:
                r += 1
            if node_ab[i, 0] == 1:  # LIMA.explorable: node[pattern].a == 1, nothing to add
                continue
            depth = 0
            mem[0], h1[0], h2[0], cur[0], ncand[0], nk[0] = i, R1[i], R2[i], 0, r, 0
            xsS[0] = rxs[roff[i]:roff[i + 1]]
            ysS[0] = rys[roff[i]:roff[i + 1]]
            n = rn[i]
            while depth >= 0:
                c = cur[depth]
                if c >= ncand[depth] or (max_size > 0 and depth + 2 > max_size):
                    depth -= 1
                    continue
                cur[depth] = c + 1
                k = rootkids[c] if depth == 0 else kids[depth - 1, c]
                col = ocol[k]
                if col == ocol[mem[depth]]:  # the other columns of the pattern are excluded by construction
                    continue
                ok = True
                last = depth  # q = mem[depth]: its edge is the sibling's, usable by construction
                for j in range(depth + 1):
                    q = mem[j]
                    e = slot(K1, K2, cap - 1, h1[depth] - R1[q] + R1[k], h2[depth] - R2[q] + R2[k])
                    if e < 0:  # (the sibling, j == last, always exists)
                        ok = False
                        break
                    qs[j] = e
                    if j != last and (V[e, 4] == 0 or V[e, 0] == 1):
                        ok = False
                        break
                if not ok:
                    continue
                xs, ys = xsS[depth], ysS[depth]
                if chunks > 1 and xs.shape[0] >= par_min:
                    cx, cy = pfilter(vals[col], oop[k], xs, ys, chunks)
                else:
                    cx, cy = sfilter(vals[col], oop[k], xs, ys)
                cnt = cx.shape[0]
                scanned += xs.shape[0]
                ua, ub = 1 + cnt, 1 + xs.shape[0] - cnt
                score = np.inf
                sound = 1
                for j in range(depth + 1):
                    dist = norm(V[qs[j], 2], V[qs[j], 3], ua, ub, Y1, Y2)
                    if dist < score:
                        score = dist
                    if not dist >= explore:
                        sound = 0
                if not (max_size > 0 and depth + 2 >= max_size):  # a pattern of the cap's size is never looked up
                    if 2 * (size + 1) > cap:
                        K1, K2, V = grow(K1, K2, V)
                        cap = K1.shape[0]
                    c1, c2 = h1[depth] + R1[k], h2[depth] + R2[k]
                    j = -1 - slot(K1, K2, cap - 1, c1, c2)
                    K1[j], K2[j] = c1, c2
                    V[j, 0], V[j, 1], V[j, 2], V[j, 3], V[j, 4] = 1 + cnt, 1 + n - cnt, ua, ub, sound
                    size += 1
                for j in range(depth + 1):
                    f = ocol[mem[j]]
                    if score > M[f, col]:
                        M[f, col] = score
                patterns += 1
                snap = nk[depth]
                if sound == 1 and cnt > 0:
                    kids[depth, nk[depth]] = k
                    nk[depth] += 1
                if cnt > 0:  # a child with node a == 1 has nothing to add (LIMA searches it in vain)
                    depth += 1
                    mem[depth], h1[depth], h2[depth] = k, h1[depth - 1] + R1[k], h2[depth - 1] + R2[k]
                    cur[depth], ncand[depth], nk[depth] = 0, snap, 0
                    xsS[depth] = cx
                    ysS[depth] = cy
        return patterns, scanned

    @njit(cache=True)
    def popcount(w):
        w = w - ((w >> np.uint64(1)) & np.uint64(0x5555555555555555))
        w = (w & np.uint64(0x3333333333333333)) + ((w >> np.uint64(2)) & np.uint64(0x3333333333333333))
        w = (w + (w >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int64((w * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @njit(cache=True)
    def make_mask(v, op, xs, ys, out):
        """out: the bits of the pairs (xs, ys) with v[x] op v[y]"""
        out[:] = 0
        for t in range(xs.shape[0]):
            if cmp(v[xs[t]], v[ys[t]], op):
                out[t >> 6] |= np.uint64(1) << np.uint64(t & 63)

    @njit(cache=True, parallel=True)
    def root_masks(vals, ocol, oop, xs, ys, rootkids, r, col_i, masks, have):
        """the masks of every candidate of a root (its earlier usable predicates, all tried at depth 0), built
        in parallel; the search then reuses them"""
        for c in prange(r):
            k = rootkids[c]
            if ocol[k] != col_i:
                make_mask(vals[ocol[k]], oop[k], xs, ys, masks[k])
                have[k] = True

    @njit(cache=True)
    def search_bits(vals, ocol, oop, roff, rxs, rys, rn, node_ab, edge_ab, R1, R2, Y1, Y2, explore, max_size, M,
                    mask_budget, parallel_masks):
        """search() with every pattern's pairs held as a bitset over its root's pair list: a pattern's pairs are
        a subset of its root's (each child filters its parent's), so P + k = bits(P) & mask(k), with mask(k)
        the bits of the root's pairs on which k holds (computed once per root and predicate, cached while the
        root's masks fit in mask_budget words). Only the counts are used, so the output is search()'s."""
        P = ocol.shape[0]
        cap = 1 << 16
        while cap < 4 * P:
            cap *= 2
        K1, K2 = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        V = np.empty((cap, 5), np.int64)
        size = 0
        for i in range(P):
            j = -1 - slot(K1, K2, cap - 1, R1[i], R2[i])
            K1[j], K2[j] = R1[i], R2[i]
            V[j, 0], V[j, 1], V[j, 2], V[j, 3], V[j, 4] = node_ab[i, 0], node_ab[i, 1], edge_ab[i, 0], edge_ab[i, 1], 1
            size += 1
        qs = np.empty(P + 1, np.int64)
        mem = np.empty(P + 1, np.int64)
        h1 = np.empty(P + 1, np.int64)
        h2 = np.empty(P + 1, np.int64)
        cur = np.zeros(P + 1, np.int64)
        ncand = np.zeros(P + 1, np.int64)
        kids = np.empty((P + 1, P), np.int64)
        nk = np.zeros(P + 1, np.int64)
        pc = np.zeros(P + 1, np.int64)  # the pair count of each frame's pattern
        rootkids = np.empty(P, np.int64)
        nr = 0
        for i in range(P):
            if node_ab[i, 0] != 1:
                rootkids[nr] = i
                nr += 1
        have = np.zeros(P, np.bool_)
        patterns = 0
        scanned = 0
        r = 0
        for i in range(P):
            while r < nr and rootkids[r] < i:
                r += 1
            if node_ab[i, 0] == 1:
                continue
            xs, ys = rxs[roff[i]:roff[i + 1]], rys[roff[i]:roff[i + 1]]
            nL = xs.shape[0]
            W = (nL + 63) >> 6
            cache = P * W <= mask_budget
            masks = np.empty((P if cache else 1, W), np.uint64)
            have[:] = False
            if cache and parallel_masks:
                root_masks(vals, ocol, oop, xs, ys, rootkids, r, ocol[i], masks, have)
            tmp = np.empty(W, np.uint64)
            D = 64 if P + 1 > 64 else P + 1
            bits = np.empty((D, W), np.uint64)
            bits[0, :] = ~np.uint64(0)
            if nL & 63:
                bits[0, W - 1] = (np.uint64(1) << np.uint64(nL & 63)) - np.uint64(1)
            depth = 0
            mem[0], h1[0], h2[0], cur[0], ncand[0], nk[0], pc[0] = i, R1[i], R2[i], 0, r, 0, nL
            n = rn[i]
            while depth >= 0:
                c = cur[depth]
                if c >= ncand[depth] or (max_size > 0 and depth + 2 > max_size):
                    depth -= 1
                    continue
                cur[depth] = c + 1
                k = rootkids[c] if depth == 0 else kids[depth - 1, c]
                col = ocol[k]
                if col == ocol[mem[depth]]:
                    continue
                ok = True
                last = depth
                for j in range(depth + 1):
                    q = mem[j]
                    e = slot(K1, K2, cap - 1, h1[depth] - R1[q] + R1[k], h2[depth] - R2[q] + R2[k])
                    if e < 0:
                        ok = False
                        break
                    qs[j] = e
                    if j != last and (V[e, 4] == 0 or V[e, 0] == 1):
                        ok = False
                        break
                if not ok:
                    continue
                if cache:
                    if not have[k]:
                        make_mask(vals[col], oop[k], xs, ys, masks[k])
                        have[k] = True
                    mk = masks[k]
                else:
                    make_mask(vals[col], oop[k], xs, ys, tmp)
                    mk = tmp
                if depth + 1 >= bits.shape[0]:
                    nb = np.empty((bits.shape[0] * 2, W), np.uint64)
                    nb[:bits.shape[0]] = bits
                    bits = nb
                cnt = 0
                parent, child = bits[depth], bits[depth + 1]
                for w in range(W):
                    x = parent[w] & mk[w]
                    child[w] = x
                    cnt += popcount(x)
                scanned += pc[depth]
                ua, ub = 1 + cnt, 1 + pc[depth] - cnt
                score = np.inf
                sound = 1
                for j in range(depth + 1):
                    dist = norm(V[qs[j], 2], V[qs[j], 3], ua, ub, Y1, Y2)
                    if dist < score:
                        score = dist
                    if not dist >= explore:
                        sound = 0
                if not (max_size > 0 and depth + 2 >= max_size):  # a pattern of the cap's size is never looked up
                    if 2 * (size + 1) > cap:
                        K1, K2, V = grow(K1, K2, V)
                        cap = K1.shape[0]
                    c1, c2 = h1[depth] + R1[k], h2[depth] + R2[k]
                    j = -1 - slot(K1, K2, cap - 1, c1, c2)
                    K1[j], K2[j] = c1, c2
                    V[j, 0], V[j, 1], V[j, 2], V[j, 3], V[j, 4] = 1 + cnt, 1 + n - cnt, ua, ub, sound
                    size += 1
                for j in range(depth + 1):
                    f = ocol[mem[j]]
                    if score > M[f, col]:
                        M[f, col] = score
                patterns += 1
                snap = nk[depth]
                if sound == 1 and cnt > 0:
                    kids[depth, nk[depth]] = k
                    nk[depth] += 1
                if cnt > 0:
                    depth += 1
                    mem[depth], h1[depth], h2[depth] = k, h1[depth - 1] + R1[k], h2[depth - 1] + R2[k]
                    cur[depth], ncand[depth], nk[depth], pc[depth] = 0, snap, 0, cnt
        return patterns, scanned

    _KERNEL = (search, search_bits)
    return _KERNEL


class CompiledLIMA(LIMA):
    def __init__(self, dataset: Dataset, approx: float = DEFAULT_APPROX, seed: int = DEFAULT_SEED,
                 max_size: Optional[int] = None, n_jobs: int = 1, par_min: int = 1 << 16,
                 empty_after: Optional[int] = None, bitsets: bool = True, mask_budget: int = 1 << 26,
                 parallel_masks: bool = True):
        """n_jobs > 1: filter pair lists of at least par_min pairs in n_jobs parallel pieces (same output).
        empty_after: stop sampling a predicate with no match in that many pairs (None = the jar's rule).
        bitsets: hold every pattern's pairs as a bitset over its root's pairs (search_bits; same output, much
        faster on wide relations); mask_budget: the words of a root's cached predicate masks (512 MB);
        parallel_masks: build a root's masks on all cores (numba threads; same output)"""
        super().__init__(dataset, approx, seed)
        self.empty_after = empty_after
        self.max_size = max_size
        self.n_jobs = n_jobs
        self.par_min = par_min
        self.bitsets = bitsets
        self.mask_budget = mask_budget
        self.parallel_masks = parallel_masks

    def still_sampling(self, key: frozenset, counts: list) -> bool:
        """the jar's rule, and (empty_after) a predicate that never matched in that many pairs is done: a
        predicate that holds for (almost) no pair, e.g. = on a unique column, otherwise samples up to
        0.0325 * rows^2 pairs (its Beta(1, 1 + n) only converges after ~1 / minGrad pairs), and without
        matches it forms no pattern (LIMA.explorable: node a == 1)"""
        if self.empty_after and counts[0] == 0 and counts[2] >= self.empty_after:
            return False
        return super().still_sampling(key, counts)

    def run(self) -> np.ndarray:
        self.count_predicates()
        order = sorted(range(len(self.preds)), key=lambda i: -self.node[frozenset([self.preds[i]])].mlo)
        self.order = [self.preds[i] for i in order]
        self.search_all()
        return self.matrix

    def search_all(self) -> None:
        search, search_bits = _kernel()
        vals = np.ascontiguousarray(np.vstack([np.asarray(v, dtype=np.float64) for v in self.dataset.values]))
        ocol = np.array([c for c, _ in self.order], np.int64)
        oop = np.array([p for _, p in self.order], np.int64)
        xs_l, ys_l, rn, node_ab, edge_ab = [], [], [], [], []
        for p in self.order:
            key = frozenset([p])
            xs, ys, n = self.tps[key]
            xs_l.append(np.asarray(xs, np.int32))
            ys_l.append(np.asarray(ys, np.int32))
            rn.append(n)
            node_ab.append((self.node[key].a, self.node[key].b))
            e = self.edge[(frozenset(), p)][0]
            edge_ab.append((e.a, e.b))
        roff = np.zeros(len(self.order) + 1, np.int64)
        roff[1:] = np.cumsum([len(x) for x in xs_l])
        rng = np.random.default_rng(0x5EED)
        R1 = rng.integers(np.iinfo(np.int64).min, np.iinfo(np.int64).max, len(self.order), dtype=np.int64)
        R2 = rng.integers(np.iinfo(np.int64).min, np.iinfo(np.int64).max, len(self.order), dtype=np.int64)
        M = np.zeros_like(self.matrix)
        args = (vals, ocol, oop, roff,
                np.concatenate(xs_l) if xs_l else np.empty(0, np.int32),
                np.concatenate(ys_l) if ys_l else np.empty(0, np.int32),
                np.array(rn, np.int64), np.array(node_ab, np.int64).reshape(-1, 2),
                np.array(edge_ab, np.int64).reshape(-1, 2), R1, R2,
                np.array(_Y1, np.float64), np.array(_Y2, np.float64), float(self.explore),
                int(self.max_size or 0), M)
        if self.bitsets and self.n_jobs <= 1:
            patterns, scanned = search_bits(*args, int(self.mask_budget), self.parallel_masks)
        else:
            patterns, scanned = search(*args, int(self.par_min), int(self.n_jobs))
        self.matrix = M
        self.stats["patterns"] += int(patterns)
        self.stats["pairs_filtered"] = int(scanned)
