# Characterising what unionable tables add: project summary

State of the discussion on 1 November 2026. All results are preliminary: one benchmark seed, three base
tables, and candidate types and verdict rules designed by us.

## 1. In short

**The idea.** Union search finds tables whose schema fits a query table. It does not say what their rows
would add. We extend DIADA, which organises columns by their statistical dependencies, to rows: given a
query table Q and schema-compatible candidates T, report which statistical patterns each T adds and how
to combine it with Q.

**The key move.** Stack Q and T and add a column S that says which table each row came from. Any
difference between the tables then appears as a dependency involving S, so the union becomes a dependency
question, which is what DIADA already asks.

**The output for each candidate.** A profile of what it adds, and a decision: union, union keeping
provenance, or reject. The user chooses.

**What we have so far.** On a small benchmark the method named the right kind of contribution for 19 of 21
candidates, at 0.7–5.1 s each. DUST did not separate harmful candidates from useful ones, and the plain
graph comparison ranked noise and small samples as most novel.

**Assessment.** There is a credible paper here for a good venue, and the gap in the union search literature
looks real. It is not yet shown. The biggest open questions are the minimum size of a difference that counts
(margin), whether profiles predict usefulness, and whether the method scales to real lakes.

## 2. Background

DIADA scores how related each pair of columns is, using LIMA or DIADA-0.8.jar: over pairs of rows, do rows
that agree on A also tend to agree on C? It builds a graph (edge if the score is above 4) and groups columns
into datasets, for example for ARDA. The wider research aims at a theory for organising data lakes by
statistical dependencies, a statistical counterpart of normal forms. The main session works on transitive
dependencies: in A–B–C, is the A–C link explained by B? This union work is a separate line, but it depends on
that test and on the margin decision. See `explorations/PROJECT_CONTEXT.md`.

## 3. The problem as we now frame it

### Decided with the user

- **Point of the work:** find data that adds information, not only data that fits the schema. This means
  statistical patterns the query lacks, or more nuanced versions of its patterns, so that the data better
  characterises the domain. Data with the same information is fine, but limiting.
- **Position in the pipeline:** a second stage. A union discovery system supplies candidates and column
  matches, and we characterise them.
- **Target-agnostic.** A target is optional at most, for example as a filter.
- **Patterns, not truth.** A consistent pattern must be reported as it is. No data discovery method can tell
  from the data alone whether it is real.
- **Relationships, not shapes.** We can say that A–B exists in both tables and differs, without saying how.
  Describing the shape would need extra processing.
- **Model harm is acceptable.** New information can make a model worse on Q's own population. The answer is
  to keep provenance, not to discard the data.
- **The user decides.** We categorise; we do not impose one universal ranking.
- **"System"** is acceptable wording, though the system still has to be built.
- **Not claimed:** being the first to add rows to help a model (Kitana and Mileena do this). **Claimed:** being
  the first to judge a union by the statistical patterns it adds. That still needs a full literature review.

### What counts as new information

| Kind | Example, with Q = flats in one city | Benchmark candidate |
|---|---|---|
| New region: same rules, values Q never saw | bigger flats | coverage |
| New variation: same columns related, but differently | higher price per m², or a different form | level, natural |
| New relationship: a link Q does not have | price follows building year | rule |

Not new information:
- **Same information:** adds sample size only.
- **No information:** rows that destroy structure, such as shuffled columns.

A wrong column match is a separate case: the method may flag it as suspicious.

### Output statements

Everything is a statement about a relationship, some of them involving provenance:

| Statement | Meaning |
|---|---|
| S directly linked to column x | T's values of x differ, and no other column explains it |
| S linked to x, but explained by another column | x differs only as a consequence (bigger flats have more rooms) |
| Link only in T | New relationship |
| Link only in Q | T does not show it |
| Link in both, differs | Different in a way we do not characterise |
| Link in both, no evidence of difference | Same, as far as we can tell |

### The three decisions

- **Union:** T extends the range or adds sample size under the same rules.
- **Union keeping provenance:** T's levels or rules differ.
- **Reject:** T's relations are broken.

This middle option is, as far as we have seen, new to union search, and it may be the most distinctive idea
in the work.

## 4. The method as implemented

Code: `bench/ours.py`.

**Part A: which columns differ.** On the stacked table with common buckets, compute the mutual information
between S and each column. Compare it with a floor obtained by shuffling S (mean + 3 sd over 30 shuffles).
The column is *direct* if the link stays above the floor after conditioning on the single column that
explains it best (the same idea as V2/V3). A *hidden* flag marks a column linked to S only once another
column is known, and it counts only if that other column did not shift.

**Part B: which relations differ.** For every DIADA edge of Q or T, measure the agree/differ strength inside Q
and inside T, each bucketed on its own, and compare. The 95% interval comes from random halves of the rows,
with a margin of 20% of the larger strength. A change counts only if a *range check* fails: the change is
attributed to range if S no longer matters for one endpoint given the other, alone or together with a directly
linked column.

**Worked example.** Q is 3000 flats. T2 has bigger flats but the same price per m².
- S–size is 0.296 bits and stays at 0.057 given rooms, above its floor of 0.006, so it is direct.
- S–price is 0.221 bits and falls to 0.008 given size, below its floor of 0.013, so it is explained.
- S–rooms is 0.244 bits and falls to 0.0053 given size, against a floor of 0.0058. It is explained, but only just.

The reading: bigger flats, same rules.

### What this does not do yet

- **Agreed change, not implemented:** run the "does S still matter given A?" test on every link. This is needed
  to detect same-strength differences such as linear vs non-linear. Today the method may report "values differ,
  same relations". Expected to work; not tested.
- **Margin on Part A:** a difference only has to beat the shuffle floor, so large tables will flag almost
  everything. In the bank natural candidate, 7 of 9 columns are already direct.
- **The main session's test:** the method does not yet use whatever transitive test the main session settles on.
- **Conditioning sets:** Part A conditions on one column only. Part B's range check goes to two.

## 5. How we got here

**The original idea: compare the DIADA graph of Q with the graph of T.** Tested on a toy of seven candidates, it
fails in both directions:
- Noise looks most novel (all 4 edges lost).
- A 300-row sample of the same data looks novel (2 edges lost).
- Real changes look like nothing: bigger flats and higher prices leave the graph unchanged.

Outside data management, [DCI](https://arxiv.org/pdf/1802.05631) makes the same criticism of learning two
graphs and subtracting them.

**Counting only added edges** looked robust on the toy. **That was wrong:** on the real tables, plain random
samples gain edges (house_sales redundant +2), and so do unit changes and wrong matches. Comparing edge
presence is not a reliable signal in either direction.

**Stacking with a source column** gave the two parts above, and exposed three errors, now handled:

| Error | Cause | Fix |
|---|---|---|
| False hidden flags | Conditioning on a column T itself changed creates fake links (a collider) | Ignore the flag when the conditioning column shifted |
| Higher prices and a new price rule got the same answer | Part A looks at one column at a time | Part B, link by link |
| DIADA alone misses noise | S has no pairwise edge, and Apriori never reaches {S, A, C} | Part B, run on every edge of Q or T |

A fourth issue, DIADA overstating how many columns differ, is the transitive problem again, and is handled by
the conditioning in Part A and the range check.

A bug was found along the way: bootstrap intervals duplicate rows, which look like extra agreement and made
small tables look "stronger". Random halves without replacement removed it.

## 6. Preliminary results

### Toy example (7 candidates, 5 seeds; `union_profile.py`)

- Verdicts correct in 31 of 35 runs. All 4 errors were the bigger-flats table read as "relation changed".
- The level-2 range check later added to the benchmark version targets this error, but the toy was not rerun
  with it.
- Part A made 2 chance errors in 175 column checks.

### Benchmark (`bench/`, 1 seed)

Three real base tables, with Q = 3000 rows of one sub-population:

| Base | Coverage column | Natural split |
|---|---|---|
| house_sales | latitude | 2014 vs 2015 sales |
| bank | age | contact channel |
| diamonds | carat | colour |

Each base has 8 candidates:

| Candidate | How it is built | Known answer |
|---|---|---|
| redundant | random rows of Q's population | redundant |
| small | the same, 300 rows | redundant |
| coverage | the upper 40% of one column | that column differs |
| natural | another real group | unknown |
| level | one column in other units | that column differs |
| rule | target reassigned to follow another column | target's relations change |
| noise | all columns shuffled | broken |
| wrong | column holds another attribute | wrong match |

**Our verdicts: 19 of 21 known-type candidates correct.** Both misses are wrong matches:
- bank: "campaign" has no links in Q's graph, so there is nothing to check it against.
- house_sales: sqft_lot lost four links but gained one with latitude, which failed the rule "all its Q links got
  weaker". A relaxed rule would pass, but that was decided after seeing the result, so it was not applied.

**"Same" is almost never reached.** Across all candidates, 7 links came out "same" and 174 "unsure". At 3000 rows
the method effectively says "changed" or "no evidence of change".

### Downstream utility

Gradient boosting (RMSE; AUC for bank), relative to training on Q alone. Positive means better. Each cell is
house_sales / bank / diamonds.

| Candidate | Q's population | Full population | Q's population, keeping S |
|---|---|---|---|
| redundant | +6 / +2 / +6% | 0 / +2 / −1% | +5 / +1 / +7% |
| small | +1 / +1 / +1% | −1 / 0 / 0% | +1 / +1 / +1% |
| coverage | +1 / +2 / +10% | **+26 / +2 / +58%** | +1 / +2 / +10% |
| natural | +4 / +2 / **−21%** | −3 / 0 / −6% | +5 / +3 / **+6%** |
| level | +4 / +2 / +10% | −1 / 0 / 0% | +4 / +2 / +10% |
| rule | **−99 / −16 / −190%** | −54 / −20 / −21% | **−5 / +2 / −2%** |
| noise | −32 / −6 / −39% | −9 / −5 / −2% | −7 / +1 / −6% |
| wrong | +1 / +2 / +10% | −1 / 0 / 0% | +5 / +1 / +11% |

Reading:
- Coverage gives the largest gains, but only on a population that includes the new range.
- Rule changes and noise do the most harm, and keeping S removes most of it.
- Level changes and wrong matches barely affect trees, because the model leans on other columns. A linear
  model would probably be affected more.
- **This evaluation is biased against new relationships.** Neither test population follows T's rule. We never
  tested on T's own rows, which is what section 8 proposes.

### DUST

DUST's own code and fine-tuned model, on a CPU, with the settings of its main script.

How often it picks a candidate's rows relative to chance, k = 500:

| Candidate | house_sales | bank | diamonds |
|---|---|---|---|
| redundant | 0.90 | 0.85 | 0.21 |
| small | 0.93 | 1.06 | 0.26 |
| coverage | 0.95 | 0.78 | **3.31** |
| natural | 0.89 | 0.93 | 0.22 |
| level | **1.53** | **1.69** | **2.54** |
| rule | 0.78 | 0.84 | 0.16 |
| noise | 0.89 | 0.71 | 0.18 |
| wrong | 1.04 | 1.17 | 0.43 |

- It favours unit changes in all three tables, although they add almost nothing. Different numbers read as
  different text, so the rows look diverse.
- In diamonds it finds coverage and avoids noise and the rule change. In the other two it is close to chance
  for the rest.
- It returns rows, with no explanation, and never flags harm.
- On the flats toy, every candidate's distance to the nearest query row is about 2–3 × 10⁻⁵. My prediction that
  it would reward noise was wrong: it picks noise at about chance.

**Cost:** 7–11 minutes of CPU per base table to embed 10,100 rows, plus about 45 s per selection on the toy.
Ours: 0.7–5.1 s per candidate, plus Q's graph once.

**Limits of this comparison:**
- one seed;
- nearly numeric data, while DUST was trained on text-heavy tables;
- CPU only;
- DUST aims for diverse rows, not rows that add information;
- we disabled a dropout layer its script leaves on, so embeddings are deterministic.

### Plain graph comparison, on the benchmark

Edges added / lost against Q:

| Candidate | house_sales | bank | diamonds |
|---|---|---|---|
| redundant | +2 / −1 | +1 / 0 | 0 / −3 |
| small | 0 / −12 | 0 / −2 | 0 / −3 |
| coverage | 0 / −1 | +2 / −1 | +2 / −2 |
| noise | 0 / −17 | 0 / −3 | 0 / −7 |

Coverage, the most useful candidate, can look like less of a change than a small sample of the same data.

## 7. Related work and positioning

Read from abstracts, summaries or partial text unless noted. A full review is planned as the next phase.

| Work | What it does | Relation to us |
|---|---|---|
| Starmie, TUS, D3L | Find unionable tables by similarity | Our input (discovery stage) |
| [SANTOS](https://arxiv.org/pdf/2209.13589) | Uses semantic relationships between columns to decide correctness | Relationships, but semantic, and for correctness |
| [DUST](https://arxiv.org/abs/2509.01012) (EDBT 2026; code read and run) | Rows far from Q, by text embedding | One row at a time; cannot see relations |
| [Novel Table Search](https://arxiv.org/html/2603.07235v1) (2026) | Table novelty, scored column by column | **Closest competitor.** No relations between columns. Not run yet |
| [Kitana](https://arxiv.org/abs/2305.10419), [Mileena](https://arxiv.org/abs/2308.05637) | Add rows or columns to improve a model, with fast proxies | Need a target. They raise the reviewer's question: why not just estimate the gain? |
| [CD-NOD](https://arxiv.org/pdf/1903.01672.pdf), JCI | Add a domain index as a variable and run PC | **The S idea already exists here** |
| [Feature shift localisation](https://arxiv.org/abs/2107.06929v1) | Which features shifted between datasets | Same aim as Part A |
| [DCI](https://arxiv.org/pdf/1802.05631) | Which edges changed between two datasets | Same aim as Part B |
| [LakeMLB](https://arxiv.org/abs/2602.10441) (2026) | Three real union pairs with ML tasks; appending rows often does not help | Motivation and case study. Only a summary read |
| [Something's Fishy](https://arxiv.org/abs/2505.21329) (2025) | Union benchmarks are weak; asks for richer labels and controllable generation | Justifies building our own benchmark |

**Therefore:** the statistical tools are not new, and the paper must say so. What looks new is the problem (what a
union adds, target-agnostic), the three-way decision, one framework covering rows and columns, and making it work
at lake scale.

**Existing benchmarks.** TUS and SANTOS are built by randomly sampling rows and columns from seed tables, so
every candidate is statistically the query's own population. The correct answer from our method would be
"redundant" for all of them. They are useful only as a false-alarm control. UGEN, Pylon and LakeBench WebTable have
too few rows. LakeBench OpenData (about 72k rows) suits scalability tests.

## 8. How to evaluate it (proposal)

Unions are harder than joins because they change the population a model learns from, so "better" depends on what
you test on. Instead of one number, ask three questions.

| Question | How | Prediction |
|---|---|---|
| **A. Is the profile correct?** | Compare with known constructions; no models | Done once: 19/21 |
| **B. Is the information really there?** | On T's held-out rows, Q alone vs Q+T+S | Redundant: almost no gain. Coverage, new relation: large gain. Noise: none, nothing to learn |
| **C. Does the decision hold?** | On Q's held-out rows, Q alone vs Q+T vs Q+T+S | Same rules: union is fine. Different rules: keeping S avoids harm |

Questions B and C have not been run as designed. B needs a held-out set per candidate. Both should use:
- several target columns per table, testing whether the profile predicts *which* tasks benefit;
- at least one tree and one linear model.

A fabricated rule will pass B, which is consistent with "patterns, not truth", so real subpopulations with known
different rules are also needed.

**Baselines to add:** Novel Table Search and a Kitana-style proxy. Also add text-rich tables, where DUST should do
better, and candidate types we did not design for.

## 9. Assessment of the potential

### Strength of the evidence

| Claim | Status |
|---|---|
| Existing novelty methods do not use relations between columns | Supported by reading DUST's code and a summary of Novel Table Search. A full review is pending |
| No paper judges unions by statistical dependencies | Not found so far; targeted search only |
| Comparing graphs is not enough | Shown on the toy and the benchmark; supported by DCI |
| The method names the kind of contribution | Suggested: 19/21, one seed, candidate types we built |
| Keeping provenance removes most harm | Suggested: three tables, rule −99 → −5%, −190 → −2% |
| Profiles predict usefulness | **Not tested as a formal correlation** |
| New information is learnable (question B) | **Not tested** |
| DUST cannot separate these cases | Suggested on nearly numeric data; not on its home ground |
| It is much cheaper than embeddings | Suggested on small tables, CPU |
| It scales to wide tables and large lakes | **Not shown.** Part A grows with columns² per candidate |
| It detects same-strength differences | **Not tested** |

### What makes it attractive

- A clear gap, a current topic and an accepted venue: DUST itself is at EDBT 2026.
- A simple central idea: provenance as a column.
- An output a person can read, with a decision attached.
- Natural continuity with DIADA and the theory work: key as hub for joins, source as hub for unions.
- The missing benchmark is itself a possible contribution, and the literature is asking for one.

### What could weaken or stop it

1. **"This is CD-NOD applied to tables."** The answer has to be the problem definition, the scale and the evaluation,
   not the statistics.
2. **"Why not estimate the gain directly?"** Our answers are no target needed, explanation, and possibly non-linear
   effects. All unproven.
3. **Scope.** Standard union benchmarks are 65–90% text, where we have little to say. We would claim analytical
   tabular data, which is narrower than "data lakes" in general.
4. **The margin.** Without a defensible one, large tables flag almost everything.
5. **Self-fulfilling evaluation.** We built both the candidate types and the rules. Real tables and types we did not
   design for are essential.
6. **Competition.** The Waterloo/Northeastern group is active on this exact question, and relationship-based novelty
   is a natural step for them.
7. **Dependence on the main method**, which is still being decided.

### Realistic venue

- **EDBT or CIKM:** realistic if questions B and C hold on real tables, the baselines are included, and the system runs
  at scale.
- **VLDB or ICDE:** would additionally need formal results (for example, when a union is statistically "lossless",
  and properties of the profile) and a large-scale evaluation. Possible, not to be promised.

This is a judgement, not something measured. We are also not reviewers in this community, so outside feedback would
be valuable.

## 10. Open points

### To decide

1. **Does a new region count as "new statistical patterns"?** Assumed yes in this summary, but not explicitly confirmed.
   It is broader than "new dependencies", gave the largest gains, and a graph comparison cannot see it.
2. **How to order candidates.** Proposal: no global ranking; order within a kind, use dominance (T adds all that T′ adds,
   and more), group candidates that add the same thing, and offer filters. Reviewers will expect some ordering.
3. **Should wrong matches be a category?** They are only partly detectable, and they need anchor columns.
4. **Which evaluation populations and metrics define success?** Section 8 is a proposal.
5. **One paper or two?** Standalone union paper, or part of the wider theory paper. The theory link could be its strongest
   angle, but ties it to the main method's timing.

### To resolve technically

6. A margin for Part A and for the "differs" test, on a common scale. Possibly reported as a family of values.
7. Running the "differs" test on every link, and checking it on a linear vs non-linear case.
8. Choosing the wrong-match rule on a principled basis, and fixing it before seeing results.
9. Reducing the columns² cost: sketches, sampling, or precomputed per-table counts.
10. Shared buckets across tables, in a way that can be precomputed.
11. Handling many tests when tables are wide.
12. Candidates that match only part of Q's schema: report which relations could not be checked.
13. Comparable values: units and category labels ("Barcelona" vs "BCN") look like real differences.
14. Complements between candidates: re-profiling against Q+T1 after a choice.
15. Which main-session test to use (agree/differ, HSIC, or the pair-space measure), and whether to apply the V2 step
    to the graphs first.

### To do

- Write the one-page definition: inputs, outputs, statements, decisions.
- Extend the benchmark: held-out sets per candidate, several targets, seeds, more tables, real subpopulations,
  text-rich tables.
- Add baselines.
- Run LakeMLB as a real case study, and TUS/SANTOS as a false-alarm control.
- Scale experiments on large tables.
- The full literature review, which is planned as the next phase, after the contribution is clear.

## 11. Files

All under `extensions/union_search/`:

| File | Content |
|---|---|
| `NOTES.md` | Running notes |
| `toy_union.py`, `union_profile.py` | Toy example and first version of the method |
| `dust_on_toy.py` | DUST on the toy |
| `bench/generate.py` | Benchmark generator; data in `bench/data/` |
| `bench/ours.py` | Our method, plus the graph comparison |
| `bench/dust_baseline.py` | DUST baseline |
| `bench/utility.py` | Downstream models |
| `bench/report.py` | Combined table; results in `bench/results/` |
| `external/dust` | DUST's code and the checkpoint it uses |
| `external/dust_model_download` | The authors' full model zip (1.4 GB). Can be deleted |
