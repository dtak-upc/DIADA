# Union characterisation: initial experiments, competitors and results

Drafted 30 Nov 2026. Placeholders marked **[TO RUN]** are competitor runs not executed yet (scripts ready:
kinds/exp1_others.py, kinds/e1_dowhy.py). Method: ../SCOPE.md, "The algorithm". Code: kinds/union_kinds.py.

## 1. The experiments

**Experiment 1: is every relationship labelled correctly?** Data where the true label of each relationship is known
because we decide what changes between Q and T:
- *synthetic*: random numeric tables of 7 columns, each column a weighted sum of its parents plus noise; one change
  per case (more of the same, new distribution, new region, regions with no shared values, variation, new
  relationship, lost relationship, shuffled columns, a copy); 66 cases;
- *bnlearn*: categorical tables sampled from 5 standard Bayesian networks, with the same kinds of change; 75 cases;
- *CaDrift*: a third-party drift generator (no drift, virtual = new values of a root column, real = a column's rule
  redrawn, severe = two target labels swapped); 54 cases.
We score the relationships next to the changed column (whose true label follows from the change) and those whose
joint distribution is untouched (true label: same information): 1,856 relationships.

**Experiment 2: what does it say on real data, and does it predict what a union does?** House sales. Q: 2,000 sales
from 2014, southern half, at most 2,500 sqft. Six candidates of known nature: more of the same, sales from 2015, the
northern half (no latitude shared), big houses (no size shared), shuffled columns, a copy of Q. We read the report
for each, then train a price model on Q, on Q + T, and on Q + T with a provenance column, and test it on held-out
houses of Q's population and of T's.

## 2. The competitors we run

Only methods that, like us, need no target and say something about *what* changed:

- **DCI** (difference causal graph): learns which links differ between two datasets.
  - Close: target-free, and its answer is per link, like ours.
  - Differs: assumes linear relationships; compares covariances, so it cannot see value changes (it cannot tell
    same information from a new distribution or region); no notion of shared values.
- **CD-NOD** (causal discovery with the table as an extra variable): finds the columns whose distribution depends on
  the table; a changed column with parents changed its rule, one without parents changed its values.
  - Close: target-free, and it separates values from rules, as our steps 2b and 2c do.
  - Differs: answers per column, not per link (a column with three parents does not say which link changed); one
    graph learned on Q and T together, so no new or lost relationships; no shared-values check.
- **DoWhy's mechanism-change test** (Budhathoki et al., the target-free form): tests, column by column, whether its
  mechanism given its parents changed.
  - Close: the same values-or-rule question per column.
  - Differs: needs a causal graph (we give it one learned from the data); per column; slow (30–70 s per pair).
- Ablation, **graphs only**: compare the DIADA graphs of Q and T, nothing else.
- Reference, **classifier two-sample test**: detects that the tables differ, nothing more.

### Can they name our labels?

✓ natively, ~ with a modification (stated), ✗ not without becoming a different method.

| Label | Ours | DCI | CD-NOD | DoWhy | Graphs only |
|---|---|---|---|---|---|
| Same information | ✓ | ~ cannot separate from value changes | ✓ (nothing tied to the table) | ✓ (no mechanism changed) | ✓ |
| New distribution | ✓ | ✗ blind to values | ~ "values changed" for the column; needs a shared-values check to tell from region | ~ same | ✗ |
| New region | ✓ | ✗ | ~ as above | ~ as above | ✗ |
| New variation | ✓ | ✓ edge changed in both | ~ per column; mapping to a link needs its parents | ~ same | ✗ |
| New relationship | ✓ | ~ yes if each changed edge is tested in Q and in T (E1's reading) | ✗ one pooled graph; ~ with graphs learned on Q and T apart | ✗ graph given | ✓ |
| Lost relationship | ✓ | ~ as above | ✗ / ~ as above | ✗ | ✓ |
| Rule not checked (no shared values) | ✓ | ✗ | ✗ | ✗ | ✗ |
| No information (table) | ✓ | ~ every edge lost | ✗ | ✗ | ✓ |
| Same dataset (table) | ✓ | ✗ | ✗ (looks like same information) | ✗ | ✗ |

So, for a direct comparison, every method is scored on three groups all of them can express: **unchanged**,
**values changed**, **rule changed** (variation, new or lost relationship). DCI cannot separate the first two, so
"no rule change" counts as right for either: its score answers an easier question.

## 3. Results

### Experiment 1, three groups, per relationship

All sources (1,834 relationships: 1,574 unchanged, 163 values, 97 rule; CaDrift's swapped labels left out):

| Method | Overall | Unchanged | Values changed | Rule changed |
|---|---|---|---|---|
| Ours | 0.95 | 0.98 | 0.72 | 0.81 |
| CD-NOD | [TO RUN] | | | |
| Graphs only | 0.87 | 0.98 | 0.00 | 0.49 |

Numeric sources (synthetic and CaDrift; 1,080 relationships), where DCI applies:

| Method | Overall | Unchanged | Values changed | Rule changed |
|---|---|---|---|---|
| Ours | 0.96 | 0.98 | 0.78 | 0.91 |
| DCI (easier question) | 0.98 | 1.00* | 0.91* | 0.68 |
| CD-NOD | [TO RUN] | | | |
| Graphs only | 0.87 | 0.98 | 0.00 | 0.39 |

\* DCI's "no rule change" counted as right for both unchanged and values changed.

DoWhy's subset (31 cases: first case of each synthetic kind; asia and sachs, all kinds; one CaDrift case per kind),
all methods on the same relationships: **[TO RUN]**.

### Experiment 1, our finer labels (no competitor names them)

| True label | Right |
|---|---|
| Same information | 98% |
| New distribution | 91% |
| New region | 86% (68% with the 5% floor) |
| New variation | 93% |
| New / lost relationship | 95% / 93% |
| Rule not checked: consistent / no shape | 6 of 6 / 5 of 6 |
| Rule replaced at random (bnlearn variation, CaDrift real) | 63% as some change of rule |
| CaDrift's swapped labels | 23% (out of scope: an encoding change) |

Table labels: same dataset 10 of 11; no information 13 of 16; same information 19 of 30.
Cost: 0.5 s per candidate (ours), 0.6 s (DCI), CD-NOD [TO RUN], DoWhy [TO RUN].

### Experiment 2, what each method says about the house sales candidates

| Candidate | Ours | DCI | CD-NOD | DoWhy |
|---|---|---|---|---|
| Same | 47 of 48 links same information | [TO RUN] | [TO RUN] | [TO RUN] |
| 2015 | mostly same information; months do not overlap (rule not checked) | [TO RUN] | [TO RUN] | [TO RUN] |
| North | lat–price new region (93% of T outside); price–sqft_living variation; lat–long rule not checked, consistent with linear | [TO RUN] | [TO RUN] | [TO RUN] |
| Big | price–sqft_living rule not checked, consistent with linear and exponential; size columns new regions; grade–price variation | [TO RUN] | [TO RUN] | [TO RUN] |
| Shuffled | 43 lost relationships (not "no information": 2 spurious links) | [TO RUN] | [TO RUN] | [TO RUN] |
| Copy | same dataset | [TO RUN] | [TO RUN] | [TO RUN] |

### Experiment 2, downstream (change in price-model error against Q alone, 5 seeds; negative is better)

| Candidate | Our main labels | On Q's houses | On T's houses | With provenance |
|---|---|---|---|---|
| Same | same information | −7.7% | — | same |
| Copy | same dataset | −1.9% | — | same |
| 2015 | mostly same information | −6.1% | −7.0% | same |
| Big | new regions; rule not checked, consistent | −4.0% | −44.0% | same |
| North | new region, some variation | −0.5% | −45.3% | same |
| Shuffled | 43 lost relationships | +11.6% | — | +2.3% |

## 4. What the results say so far

- Our labels are mostly right where the truth is known, and they line up with what a union does to a model on real
  data (more of the same adds sample size, a new region extends the model, a table without information hurts).
- Against DCI, the only competitor that also answers per link: we find more rule changes (0.91 against 0.68 on
  numeric relationships); DCI never calls an unchanged link changed but cannot tell value changes apart.
- Only we name new regions against new distributions, flag relationships that cannot be compared, and recognise a
  copy or a table without information.
- Weak points: value changes further down the graph (0.72), rules replaced at random, spurious links around rare
  values (false new relationships, the shuffled table), swapped labels (out of scope).
- Not shown yet: that choosing candidates by label beats a blind union (no decision rule yet); more than one real
  dataset; provenance mattering.
