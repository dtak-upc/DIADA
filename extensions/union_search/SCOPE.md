# Union characterisation: current scope and what we are leaving for later

Last updated 24 Nov 2026.

## What we want to detect now

The labels that matter are the ones on **relationships** (links between two attributes A–B). A candidate T is described
by the list of its relationships and their labels, e.g. "A–B new region, C–D new relationship, E–F same". Deciding
whether to append T, and what to prioritise, comes later and is built on that list.

"In Q" means the link appears in Q's dependency graph, and the same for T.

### Labels for each relationship A–B

| Label | What we must see | Example (flats) | What it means |
|---|---|---|---|
| Same information | A–B in Q and in T, no change with S, and A and B take the same values in the same proportions | T1: more random flats from the same city | T only adds sample size to A–B |
| New region | A–B in both, no change with S, but T has values of A (or B) where Q has no rows | T2: bigger flats, same price per m² | T extends A–B to values Q didn't cover |
| New distribution (mix) | A–B in both, no change with S, T's values of A and B all fall where Q has rows, but in different proportions | More large flats, none bigger than Q's, same price per m² | T re-weights A–B within what Q already covers |
| New region, rule not checked | A–B in both, but Q and T share no values of A (or of B), so the rule cannot be compared; the direction of A–B is the same in both | T has only flats bigger than any in Q | T covers values Q never had; whether Q's rule holds there is unknown |
| New variation | A–B in both, and A–B changes with S (strength, form or direction) | T3: two years later, price per m² is higher | The same columns follow a different rule in T |
| New relationship | A–B in T, not in Q | T4: in T, price also depends on building year | T has a dependency Q doesn't |
| Lost relationship | A–B in Q, not in T | | T loses a dependency Q had |

"Changes with S" is what the dependency test on the triple (A, B, S) can see: S is the column saying which table a row
comes from. It tells us *that* A–B differs, not *how*; whether it is the strength (1.1x to 1.3x) or the form
(linear to quadratic) is measured afterwards.

### Labels for the table as a whole (no information checked first, same dataset last)

| Label | What we must see | Example | What it means |
|---|---|---|---|
| No information | T has no links at all | T5: shuffled columns | T is unusable |
| Same dataset | T is Q | T6 | Matters because in union search the query table itself is always the most unionable |

## The algorithm (26 Nov 2026)

DIADA's framework for every step except step 4, which is an external fit. Assumes Q and T have the same columns and
similar sizes (or both enough rows).

**Setup.**
- Buckets: 10 per numeric column, as base DIADA; empty cells are a bucket of their own. For the graphs, each table
  with its own buckets; for the tests on the stacked table, buckets cut over Q and T together.
- Stack Q and T and add a column S: 0 for Q's rows, 1 for T's.
- Draw pairs of rows as LIMA does: in growing batches until every estimate is precise enough, so the number of pairs
  depends on that precision, not on the size of the tables.
- Predicates: DIADA's own. EQ and NE on the buckets; S_NE, DIADA's NE on S (the two rows come from different
  tables); for a link's direction only, GT on the bucket numbers (buckets are ordered).
- A test is LIMA's normDist between two edges; above 4, DIADA's threshold, means a difference.
- For each link, count only the edges it needs, not DIADA's full search on the stacked table (which skips variations
  that leave the values of A unchanged).

**Step 1. Both graphs (table level).** DIADA on Q (once, reused for every candidate) and on T. Each pair of columns
gets a score in each table: the median over 5 runs of DIADA with different seeds (added 26 Nov 2026: on one house
sales table, 12 of 120 pairs went from below 2 to above 4 between seeds, which made a copy of Q look like it had a new
relationship).
- No pair above 4 in T → **no information**. Stop.

**Step 2. Every relationship A–B above 4 in Q or in T.**

- **2a. Graphs.**
  - Above 4 in T, below 2 in Q → **new relationship**.
  - Above 4 in Q, below 2 in T → **lost relationship**.
  - Otherwise (above 4 in one and at least 2 in the other, or above 4 in both) the link is in both → 2b.
- **2b. The rule.**
  - Support: the pairs from different tables that share A's bucket, and those that share B's. If there are too few
    for the test to reach 4 even with a complete change (none included), the rule cannot be compared:
    - the direction of A–B (GT on bucket numbers, inside each table) is opposite in Q and T → **new variation**;
    - otherwise → **new region, rule not checked** → step 4.
  - Otherwise test "B given A" ({A_EQ} → S_NE against {A_EQ, B_EQ} → S_NE) and "A given B" (the same with B):
    - both above 4 → **new variation**;
    - otherwise the rule is the same on the values Q and T share → 2c.
  - Both directions because we do not know which column drives the other: when only A's values change, "A given B"
    can still differ.
- **2c. The values.** (Order changed 26 Nov 2026.)
  - First, T's rows in buckets of A or B where Q has none. Enough of them → **new region**, reporting their share of
    T (for those rows the rule is assumed). Checked directly because the pair test below barely moves for a small
    new value of a column with one dominant value (a category with 5% of T's rows scored 0.1).
  - "Enough", two versions to test: DIADA's test on those rows taken together (their share of T, Beta(1 + k, 1),
    against T's share overall, above 4: about 100 rows when each table has 1,000), or a plain share (5% of T).
  - Otherwise ∅ → S_NE against {A_EQ} → S_NE, and against {B_EQ} → S_NE (the empty-cell bucket included, so more
    empty cells in T count as a change): either above 4 → **new distribution (mix)**; neither → **same information**.
  - Per bucket, not Q's lowest and highest value; for a categorical column, a value T has and Q does not.

**Step 3. Same dataset or same information (table level).** Only when every relationship is same information.
Compare row counts and a few column totals; if they match, hash and count the rows of Q and of T. The same rows the
same number of times → **same dataset**; otherwise → **same information**.

**Step 4. Links marked "new region, rule not checked" (outside DIADA).** Fit Q's rule with two shapes, linear
(B = a + b·A) and exponential (B = a·e^(b·A)); T is consistent with a shape when about 95% of its rows fall within
±2 standard deviations of Q's errors (step2b_fit.py). Consistent with neither → behaves as a **new variation**; with
one or both → **new region** under that shape; the two disagree → the answer depends on the shape. Categorical
columns with only new values stay "not checked".

**Output.** The table label (no information, same dataset, or neither); every relationship with its label; for new
regions, the share of T's rows outside Q's values; for step 4, the shapes T is consistent with.

**Decisions and points to settle (24 Nov 2026).**
1. Which links are evaluated: only those in Q's or T's graph (in both → 2b and 2c; only in T → new relationship; only
   in Q → lost relationship; in neither → not considered). For each link in both, count only the edges it needs on
   the stacked table, with LIMA's sampler, Beta and normDist; DIADA's full search on the stacked table would skip
   variations that leave A's values unchanged (checked on the flats: "dearer per m²" and "noisier rule" never tested).
2. Direction (2b, no shared values): base DIADA uses only EQ and NE on the 10 buckets, so it gives no direction. For
   the flagged links only, use GT on the bucket numbers (buckets are ordered) inside each table. Settled: buckets
   only, never raw values.
3. Buckets: 10, as base DIADA. Settled.
4. The floor for "some of T's rows fall where Q has none" (2c). Proposal: DIADA's own test on the rows of T that fall
   in buckets where Q has none, pooled over those buckets: the share of T among them, Beta(1 + k, 1), against the
   share of T overall, above 4. With 1,000 rows per table that needs about 100 such rows (10 at a threshold of 2), so
   a region smaller than about a tenth of T would count as a new distribution. Alternative: a plain share of T's rows
   (e.g. 5%). Decided: test both.
5. "Not in Q" (2a): DIADA gives every pair of columns a soundness score. Proposal: new relationship if above 4 in T
   and below 2 in Q (2 = LIMA's own threshold for extending an edge); between 2 and 4 in Q the link is weak but there,
   so it goes to 2b as "in both". The same, mirrored, for lost relationships. Adopted. (Because LIMA samples pairs until a set
   precision, the size of the tables matters less than first thought; it matters for small tables, where the cap
   of 0.0325 × rows² pairs binds.)
6. Threshold: 4, DIADA's, used as is; no correction for many tests. The flats examples used 2; at 4 the results are
   the same except the noisier rule, now missed with 10 buckets at 1,000 and 20,000 rows (it scored 3.1/1.8 and
   4.4/3.7).
7. DIADA's spurious links around rare values: skipped; addressed if they appear in testing.
8. Step 4: external fit, linear and exponential, to start.
9. Lost relationships from a narrow range in T: not included (if the relationship has the same shape, it should
   show regardless).

Raised and decided 24 Nov 2026:

10. Columns Q or T lacks. Union search returns candidates that share only some of Q's columns. A link of Q whose
    column T does not have is not "lost": it cannot be checked. A column only T has is outside a union. Decided:
    assume schemas that fully match for now; address partial schemas later.
11. Too few shared pairs, not only none. With a handful of cross-table pairs sharing a bucket, even a complete change
    of rule cannot reach 4, so "same rule" would again be the default. Proposal: before testing, compute the largest
    score those counts could give; if it cannot exceed 4, the link is "rule not checked", as with zero. Adopted.
12. Which buckets for what. The graphs of step 1 with each table's own buckets (as base DIADA on each table), the tests
    of 2b and 2c with buckets over Q and T together (so both tables use the same cuts). With no overlap, pooled
    buckets would leave Q in a few buckets only, so they should not be used for Q's graph. Adopted.
13. Tables of very different sizes. If T is much smaller than Q, few drawn pairs mix the tables; LIMA keeps drawing
    until the estimates are precise, up to its cap of 0.0325 × rows² pairs. Option: draw the same number of rows from
    each table before stacking. Decided: assume tables of similar sizes, or both with enough rows.
14. Missing values: how DIADA buckets them (a bucket of their own?) and whether T having more of them should count
    as a change. Decided: empty cells are a bucket of their own, and more of them in T counts as a change of values.
15. Evaluation: the benchmarks of E1 have one label per table; the algorithm gives one per link. Testing it needs the
    true label of every link (known by construction in our generator and in bnlearn, where we choose what changes).
    CaDrift too: each case records the node that drifted and the graph that generated the data, so the expected label
    of the links into and out of that node follows from the kind of drift:
    - none: every link same information;
    - virtual (a node without parents gets new values; x2 in virtual_0): its links change values only → new region
      or new distribution (CaDrift does not say which); links further down see the values shift too;
    - real (a node's mechanism changes; x4 from x8 and x7 in real_0): the links from its parents → new variation. It
      is any node with parents, not necessarily the target;
    - severe (the target's labels are swapped): the links from y's parents → new variation (a swap of codes, which
      the encodings item of the later list would put out of scope).
    Score the links that are edges of CaDrift's graph next to the drifted node; links elsewhere count as false
    alarms if they are labelled anything but same information. DIADA also finds indirect links (a grandparent and
    its grandchild); they are reported apart.

### What DIADA alone decides when Q's and T's values do not overlap

Overlap is per column: links between columns whose values do overlap are tested as usual. For a column A with no
shared values:

- Decided: **no information** (T has no links); **new relationship** and **lost relationship** (each graph is built
  inside its own table); that T covers values Q never had, and what share of T's rows; a **flipped direction** of a
  link (ordered predicates in each graph), which is a new variation.
- Not decided: whether any link touching A keeps Q's rule (rate, level, shape, spread) → **new region, rule not
  checked**. Same dataset is excluded by construction.
- Caveat: a link's strength inside a table depends on the range of values it covers, so a link can fall below
  DIADA's threshold in a narrow range: "lost relationship" next to a non-overlapping column may be the range's doing.

### Conclusions drawn from not finding something (raised 24 Nov 2026)

DIADA's test is one-sided: a link above 4 is evidence; no link is only no evidence. Several labels rest on absence:

| Label | Rests on |
|---|---|
| New variation | presence: both directions above 4 |
| New region / new distribution | presence (values differ) and absence (rule unchanged) |
| Same information | absence: no difference in rule or values |
| New relationship | presence in T, absence in Q |
| Lost relationship | presence in Q, absence in T |
| No information | absence of every link in T |
| Same dataset | exact (hashing) |

Proposals:
1. Turn absence into a bounded statement: "the difference is smaller than δ", from the same Betas (an equivalence
   check), with three outcomes per test: changed, same within δ, undetermined. Item 11's "largest score the counts
   could give" is a first case of this; extend it to every absence-based decision.
2. Measure misses on the per-link benchmark (item 15) as a function of the size of the change and of the rows, and
   report the smallest change detected reliably.
3. State the remaining assumptions: conditioning on a bucket is not conditioning on a value (within-bucket
   differences leak, as in the 4-bucket mix); only changes visible on two columns at a time (item 3 of the later
   list); requiring both directions trades false variations for missed ones; LIMA's Betas treat drawn pairs as
   independent although they share rows; no correction for many tests (threshold 4 as is).

## Initial results (26 Nov 2026; kinds/union_kinds.py, exp1.py, exp2.py; results in kinds/results/exp1, exp2)

- **Experiment 1, labels per link** (synthetic numeric, bnlearn, CaDrift; links next to the changed column, plus
  links whose joint distribution is unchanged): right label for same information 98% (1,574 links), new distribution
  91%, new region 86% (68% with the 5% floor), new variation 93%, new relationship 95%, lost relationship 93%, rule
  not checked 100% (consistent) and 83% (no shape). A rule replaced at random (bnlearn variation, CaDrift real) is
  caught as some change of rule 63% of the time; CaDrift's swapped labels 23% (out of scope: encodings). Value
  changes further down the graph: 60%. Comparing the two graphs only: same, new and lost as well, nothing else.
- **Did the rule change?** (numeric links) ours precision 0.65, recall 0.71; DCI 0.81 and 0.53; graphs only 0.49 and
  0.28. Most of our false alarms are new or lost relationships on links that did not change (33 of 1,574).
- **Table labels:** same dataset 10 of 11; no information 13 of 16; same information 19 of 30 (the rest get a false
  new or lost relationship).
- **Cost:** 0.5 s per candidate (median), DIADA's 5 seeds included.
- **House sales case study:** the copy → same dataset; the random sample → 47 of 48 links same information; bigger
  houses → price–sqft_living "rule not checked, consistent with linear and exponential", and new regions on the size
  columns; the northern half → lat–price new region (93% of T at latitudes Q lacks) and price–sqft_living new
  variation; shuffled → 43 lost relationships, but not "no information" (2 spurious links around waterfront, 0.8% of
  houses).
- **Downstream (house sales, gradient boosting, RMSE of log price, 5 seeds):** same +7.7% better on Q's houses; copy
  +1.9%; 2015 +6% on Q's, +7% on 2015's; big −44% error on big houses, Q's not hurt; north −45% on northern houses,
  Q's unchanged; shuffled 12% worse on Q's houses (2% with provenance). Provenance changes nothing else: the columns
  that separate the tables (lat, sqft_living, date_year) already act as provenance for the model.
- **Issues found:** DIADA's scores vary with the seed (fixed with the 5-seed median, false new/lost relationships
  33 instead of 81); spurious links around rare values (waterfront, yr_renovated) still cause false new relationships
  and keep a shuffled table from being "no information" (item 7, now seen); the values test missed small new
  categories (fixed: new regions are checked first).

## Evidence so far (flats: price = rate × size + noise, 1,000 rows per table)

- **Both directions** (kinds/step2b_examples.py, kinds/step2b_diada.py): region and mix change at most "size given
  price"; dearer per m² and a noisier rule change both. With one direction, every region and mix would be a
  variation. The one-direction echo comes and goes with noise and bucket width, so 2c tests the values directly.
- **DIADA's framework** (kinds/step2b_diada.py): every example right with 10 or 30 buckets, at 1,000 and 20,000 rows
  per table, except a noisier rule at 1,000 rows and 10 buckets (3.1 one way, 1.8 the other). 51,100 or 102,300
  pairs whatever the table size; a 1% dearer price per m² is never flagged, which a test on all 40,000 rows does
  flag (p = 0.01). Seconds for all runs.
- **No shared values** (kinds/step2b_diada.py, kinds/step2b_apart.py): the cross-table test cannot run (zero shared
  pairs; the earlier bucket test instead answered p = 1.0 for both a region and a real variation). Comparing each
  table's own strength and direction does not help: the same rule already differs (a wider range of sizes makes
  price follow size more consistently), a steeper rate or a fixed premium look the same as the same rule, and a
  curved rule identical in both tables looks like a variation. Only a flipped direction is unambiguous (88% of
  "bigger" pairs also dearer in Q, 8% in T).
- **A predicate on differences** (kinds/step2b_slope.py), for no shared values: on a pair ordered so that x is the
  bigger flat, STEEP = "price_x − price_y > r × (size_x − size_y)", r = Q's median pairwise rate. Share of STEEP pairs
  (Q–Q is 0.5 by construction): same rule T–T 0.52, Q–T 0.54; dearer 0.72 / 1.00; premium 0.49 / 1.00 (only Q–T pairs
  see it); reversed 0.04 / 0.40; noisier 0.51 / 0.53 (missed: the predicate is about the rate, not the spread);
  curved same rule 0.95 / 1.00 (flagged, because the predicate assumes a straight line). With 25,500 pairs even the
  same rule gives d = 4.0 and 9.7, so it needs a floor on the size of the difference, not only normDist ≥ 2.
  DIADA's existing predicates (EQ, NE, GT, LT…) only see equality and order, so they cannot see amounts such as a
  rate; a predicate on differences can, at the price of an explicit assumption about the rule's form.
- **Fitting Q's rule outside DIADA** (kinds/step2b_fit.py), for no shared values: fit price from size on Q, predict
  T, share of T's flats within ±2 sd of Q's residuals (≈ 0.95 = consistent). Straight line: same rule 0.95, dearer
  0.01, reversed 0.18, noisier 0.47, premium 0.00, curved same rule 0.00. Proportional (price = c × size^k): the same,
  except curved same rule 0.74. Gradient boosting: 0.00 even for the same rule, because flexible models predict a
  flat price beyond the sizes they saw; they cannot be used to extend a rule.
- **Bucket width** (kinds/step2b_examples.py): with the bucket test, 4 buckets turned a mix into a false variation,
  and 10 did so once for a shared region; 30 removed it.

## Left for later

Each item: what it is, and why we are skipping it now.

1. **Where a change started.** A column whose values shift marks every link it touches, and links of columns it
   drives: if T has more flats in a dear district, price shifts too, so size–price shows "values differ" on price
   although neither its rule nor size changed. The per-link labels are still true; naming the column where the
   shift started is left for later. (Mix, formerly this item, is now a label.)
2. **How a variation differs.** Telling strength, form and direction apart. Today we only detect that A–B changes with
   S; the kind of change can be measured afterwards.
3. **Conditioning on a third column.** A variation or relationship that only shows once another column is fixed (e.g.
   among flats of the same size). It needs tests on four columns (A, B, C, S) instead of three. Skipped for cost and
   simplicity.
4. **"Very different" tables.** When T's relations differ a lot from Q's: is T wrong, or was Q's sample too narrow? It
   may need a table-level label. No position yet.
5. **The decision.** Append, append keeping provenance, or reject, and what to prioritise among candidates. It will be
   derived from the list of relationship labels.
6. **No common values (can't tell).** A–B in both, but T's values never overlap Q's, so we cannot check that the rule
   is the same there (the "new region, but we can't tell whether the rules are the same" case of the first notes).
   Now the label "new region, rule not checked" (open question 1). Left for later: checking whether Q's rule
   extends, outside the dependency framework. Proposed (24 Nov 2026, step2b_fit.py): only for the flagged links,
   fit a few simple forms on Q (straight line, proportional) and report which ones T's rows are consistent with;
   not flexible models, which cannot extend a rule; categorical columns with new values stay "not checked".
7. **Columns outside any relationship.** A column with no links in Q or T whose values change. The relationship labels
   do not cover it.
8. **Partial copies of Q.** T6 covers T = Q. T containing part of Q's rows (plus others) is a related case for union
   search, not handled.
9. **Spurious links from DIADA.** On shuffled tables DIADA still reports a few links around rare values, at near-zero
   strength. "In T" may need a minimum strength rather than an extra shuffle test. Implementation detail, to settle
   when we build the detector.
10. **Different units or encodings.** E.g. price in euros in Q and in thousands in T, or category codes that swap meaning
    (CaDrift's "severe" drift). We assume unionable tables share units and meanings.
11. **The G-test for the decisions.** Keep DIADA to propose the links and decide each check with a G-test on all
    rows, the same test in Q and in T; its statistic is 2 × rows × mutual information, so it gives the size of a
    difference with its significance. To try once the DIADA version works (decided 26 Nov 2026).
12. **"Same within a margin".** Three outcomes per check (changed, same within δ, undetermined) instead of "not
    found" meaning "same"; see "Conclusions drawn from not finding something".

## Open questions

1. Case 6 above: with no common values, do we call it new region (trusting the rule extends), or keep a separate
   "can't tell"? Proposal (24 Nov 2026, from step2b_apart.py): a separate "new region, rule not checked", except when
   the direction flips (bigger → dearer in Q, bigger → cheaper in T), which is a new variation; with partial
   overlap the rule is tested on the shared values and the share of T's rows outside them is reported.
   Agreed 24 Nov 2026: the case is flagged inside the dependency framework (no cross-table pairs share a value; the
   direction flip read from ordered predicates); deciding whether the rule extends is done outside it (later list,
   item 6), since it needs an assumption about the rule's form.
2. Settled 24 Nov 2026: same rule, values within what Q covers, different proportions → new distribution (mix).
