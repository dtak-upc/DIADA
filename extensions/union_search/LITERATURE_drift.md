# Drift and shift literature: what could undercut the union characterisation claim

Targeted pass on 3 November 2026, about 15 searches. Not a systematic review. "Read" says how much of each paper was seen.

**Question:** is there work that, given two tables, says which relations differ and what kind of difference it is, with no
target, model or known graph, and uses that to decide how to combine them?

**Answer so far:** no single work found doing all of it. Most of the pieces exist separately.

| Work | What it does | Needs | Reads as | Read |
|---|---|---|---|---|
| [CD-NOD](https://jmlr.org/papers/volume21/19-232/19-232.pdf), JCI | Domain index as a variable of causal discovery; finds changing modules | Nothing beyond the data; PC-style tests | Same idea as S | Earlier, partial |
| [Salesforce CausalAI detector](https://opensource.salesforce.com/causalai/latest/application.tabular_distribution_shift_detector.html) | Domain index plus PC: root-cause variables of a shift | Domain index | Same as our root step. Available as a tool | Docs |
| [StableRCA](https://arxiv.org/html/2606.05636) (2026 preprint) | Marginal shift screening, Markov boundary, conditional shift score: ranks root causes | Two datasets. No target or graph | **Closest to our root step.** Reported on up to 800 variables. No kinds, no relations, no decision | First 60% |
| [RCA-DCM](https://arxiv.org/html/2609.36771) (2026 preprint) | Root causes under hidden confounders, with deep causal models | A causal graph or its order; one model per column | Same aim as root-cause work, heavier | Method, cost and limits; not run |
| [Concept Drift from a Causal Perspective](https://arxiv.org/html/2609.25340) (2026 preprint) | Taxonomy: exogenous, endogenous, confounder, target, structural drift | A causal graph. Proposes no detector; localisation left as future work | **Closest to our kinds.** The taxonomy exists, the detection does not | First 60% |
| [Detecting and rationalizing concept drift](https://www.sciencedirect.com/science/article/abs/pii/S0957417424022322) (2024) | NOTEARS; categories such as features that stop being causes, or become causes | Not checked | **Closest in aim.** Named kinds per feature for one outcome, no value vs relation split, no decision | Whole paper |
| [Understanding Concept Drift](https://arxiv.org/abs/1704.00362) (Webb et al.) | Drift magnitudes for columns and pairs, conditioned on the class or on the covariates, shown as maps and heat maps for a person to read | A class for the conditioned measures | Close to "S linked to x given z". Conditioning each column on each other column, as run here, is our adaptation | Relevant sections |
| [Causal Explanation of Concept Drift](https://arxiv.org/abs/2507.23389) (Komnick et al., 2025) | Time as a node in PC. Returns the columns time points to, their other parents and their ancestors, as interventions that would reverse the drift | A stream with time | Same as our root step, for reversing drift in a system. No kinds, no combining | Whole paper |
| [WhyShift](https://papers.neurips.cc/paper_files/paper/2023/file/a134eaebd55b7406ff29cd75d5f1a622-Paper-Datasets_and_Benchmarks.pdf) (Liu et al., 2023) | Benchmark of tabular shifts. Finds Y given X shifts are most common and locates the regions where they are strongest, which can suggest what data to collect | A label and models | Motivates a language of shifts and data-based action, for one label | Sections 1 and 3, appendices in part |
| [Why did the distribution change?](https://arxiv.org/abs/2102.13384) | Attributes a change to mechanisms: joint with KL, or a target's distribution or mean with Shapley values | A causal graph fixed across datasets; a target for the marginal version | Quantifies per mechanism | Sections 1 to 5 |
| [Towards Explaining Distribution Shifts](https://proceedings.mlr.press/v202/kulinski23a.html) | Transport maps: how values move | Two datasets with a shift taken as given; a person chooses the map and k | Goes further than us on "how" | Sections 1 to 4 |
| [Model-based explanations](https://arxiv.org/abs/2303.09331), [survey](https://arxiv.org/pdf/2310.15826) | Train a drift model, explain it. Survey: explanation is emerging and ill-defined | A model | The field's general approach | Survey section 5, in part |
| [What is Different Between These Datasets?](https://arxiv.org/abs/2403.05652) (JMLR 2025) | Influential examples and prototypes to compare datasets; mentions curating training data | Varies | Explains through rows and examples, not relations | Abstract, contents |
| [SGShift](https://arxiv.org/html/2505.20634) (ICML 2026) | Which features explain a concept shift | A label | Target-based | Search summary |
| [Rabel et al.](https://arxiv.org/pdf/2410.20405) (2024) | Differing observational support across contexts and identifiability of causal graphs | Theory | **The theory behind our region versus variation and our "not comparable" case.** Cite as a foundation | Sections 1 and 2, section 7 in part |
| [Explain-Da-V](https://arxiv.org/abs/2301.13095) (VLDB 2023) | Transformations that explain changes between versions of a dataset | Two versions | Data management, by the group behind DUST and NTS. No relations | Abstract |
| [When can multi-site datasets be pooled?](https://arxiv.org/pdf/1709.00640) | Test for whether pooling helps a regression | A target | Pooling decision, statistical side | Search summary |
| [SANTOS](https://arxiv.org/pdf/2209.13589), AutoTUS | Relationships between columns in union search | Knowledge base or embeddings | Semantic, not statistical. None statistical or causal found | Earlier, partial |

## What survives

Not found in anything read:
1. A profile of named kinds per relation, computed with no target, model or graph, that separates values from relations. Named kinds for one outcome exist (CDDRM).
2. A decision attached to it: union, union keeping provenance, reject.
3. Its use as a stage after union discovery.

## What cannot be claimed as new

Provenance as a variable. Conditional tests across sources. Finding root columns without a graph. A causal typing of drift in the
abstract. The problem of differing support.

## Still to do

- Validate the combine decision on a downstream task. Nothing tests it yet, and the claim of a contribution depends on it.
- Read the whole of StableRCA and the causal taxonomy paper.
- DBLP pass over SIGMOD, VLDB, ICDE, KDD and EDBT for dataset comparison, which general search handled badly.

## Running the closest systems (3 November 2026)

Code: `kinds/closest.py`, `kinds/ext_env.py`, `kinds/analyse_closest.py`. Results: `kinds/results/closest/`.

**Separating value changes from relation changes**

| System | Our 5 hold-out tables | CaDrift, clean | Virtual / real / severe on CaDrift |
|---|---|---|---|
| Ours | 85% | 57% | 64 / 79 / 25 |
| DoWhy | 78% | 57% | 57 / 36 / 83 |
| Conditional drift magnitude | 65% | 57% | 14 / 86 / 75 |
| Correlation per pair | 61% | 55% | 0 / 93 / 75 |
| CD-NOD | 48% | **75%** | 50 / 100 / 75 |
| Salesforce | 37% | 64% | 15 / 100 / 75 |

The two columns are not the same measure. Hold-out counts "same" together with values, as in `analyse_others.py`, over 75 candidates. CaDrift
counts only drifted streams, and answering "same" on one is wrong. CaDrift is 54 streams: 14 none, 14 virtual, 14 real, 12 severe. Two severe
drifts had no effect (label predicted as well after as before) and are left out. 24 of the 80 requested streams failed in the generator.

**Reading.** We lead on our own benchmark and do not lead on the one we did not design. CaDrift's relation changes nearly always move the values
too, which suits CD-NOD. Its gaps are on our value-preserving candidates, where it answers "same". Both facts need reporting. Our weakest case
is a changed label with few values: 25%.

**What not to claim.** Better separation of values and relations than drift methods in general. Better localisation of the changed column.

**How far each run is the real system.** Authors' code: Salesforce, DoWhy, CD-NOD. Salesforce got a 180 s limit per candidate and did not finish
miniboone. DoWhy gets a favourable graph, and the true one on CaDrift. Conditional drift magnitude is the published formula with our reading.
StableRCA is written from the paper since its code link has expired, so it is not a verdict on the real system. Transport maps use optimal transport with our own same/differs test.

**Not run.** Explain-Da-V (different task, heavy setup). Babbar et al. (no code found). SGShift (needs a label). RCA-DCM (deep models and a graph).
CaDrift has no detector and was used only as a generator.

**CaDrift has now been seen.** The method was not changed for these numbers. Anything tuned after this needs another independent benchmark.

## Method by method

**How we differ from these methods (so far CD-NOD, StableRCA, Why did the distribution change?, Towards Explaining Distribution Shifts, Causal Explanation of Concept Drift, RCA-DCM, DCI, Understanding Concept Drift and WhyShift and CDDRM).** All of them look for what changed between two datasets. CD-NOD, StableRCA and our method do so with no target or known graph. Why did the distribution change? needs a causal graph that stays fixed between the datasets, and for its per-target attribution, the one DoWhy implements, a target. Beyond the input, the difference is in the question and the answer. CD-NOD asks what the causal structure is and which mechanisms change across sources, and returns a causal graph with the changing columns. StableRCA asks which columns most likely caused an anomaly, and returns a ranking of columns by a score. Why did the distribution change? asks how much each mechanism contributed to the change in a target's distribution, or in the joint distribution, and returns a number per mechanism. Towards Explaining Distribution Shifts takes a shift as given and asks how points move, and returns a map for a person to read. Causal Explanation of Concept Drift asks which columns to intervene on to reverse a drift, and returns those columns from a graph it discovers. RCA-DCM asks which mechanisms must have shifted, even with hidden confounders; it needs a causal graph or ordering, trains neural models and returns a ranking. DCI asks which edges differ between two linear causal models with a shared order, and returns a graph of those edges. Understanding Concept Drift asks how much each column and pair drifts, and returns numbers and maps for a person to read. CDDRM asks whether features stop or start being causes of one outcome, and returns four types of drift. WhyShift is mainly a benchmark; its method asks where a target's relation to the other columns changes most, and returns a region of rows. We ask what a candidate table adds to a query table and how to combine them, and return a named kind for each relation (same, new region, new variation, new relationship, no information, or not comparable) with a decision: union, union keeping provenance, or reject. None of them states how a change should affect combining the tables, and StableRCA does not say how a column changed: new rows in a region and a changed level for the same inputs both give a column and a score, although they call for different decisions. CD-NOD, Causal Explanation of Concept Drift and StableRCA also rely on a change showing up in a column's values: StableRCA screens for it by design, and PC, used by the other two, drops the link between source and column when they test independent with no condition. We test each relation directly given the other column, so we report relations that change while the values stay the same. DCI also flags these, since it compares regression coefficients directly. Given the right graph, the mechanism test in DoWhy also flags them, but its attribution stays small because the target's values barely move, and a relation missing from the graph cannot be represented. In return we make no causal claim, only claims about observed patterns. These methods are ahead of us elsewhere: CD-NOD did better on the independent benchmark, where relation changes also move the values (75% to 57%), StableRCA is reported on far more columns, with formal guarantees, Why did the distribution change? puts a number on each mechanism when several change at once, and Towards Explaining Distribution Shifts says how far values move and for which groups of rows, which we do not. Two parts of our side are not yet shown: that the decision improves results downstream, and that relation changes which keep the values occur in real data, since our candidates are built to have them.

### CD-NOD

Code: `kinds/cdnod_tests.py`, `kinds/cdnod_why.py`. Results: `kinds/results/closest/cdnod_*.csv`. The comparison ran it with the G-test on 5 buckets, not with KCI.

Seconds on `students`, one run per size. G-test 0.03 to 0.10 up to 2,122 rows, with up to 16 s on `miniboone` at 6,000 rows. KCI 1.9 at 250 rows, 19 at 500, 217 at 1,000, over the 300 s limit at 2,000.

Values vs relations on 24 candidates (3 tables, 8 candidates), same 500 rows: KCI 38%, G-test 38%, ours 88%. The reading of CD-NOD's graph into values and relations is ours.

**Why it misses these cases.** PC removes the edge between S and y as soon as they test independent. When a relation changes but y's values do not, S and y are independent with no condition (p above 0.01 in every table, under both tests), so the test given x never runs. That test is decisive: p is about 0 under the G-test, and under KCI at most 0.04 except jannis T4_blend at 0.14. So the cause is PC's assumption, not the choice of test.

**Limits.** These candidates are built to keep y's values, so a reviewer can call the cancellation engineered. It has not been shown on real data. CaDrift rarely has it, and CD-NOD wins there at 75% to 57%. The gap could be closed by keeping S's edges for the conditional tests, which is close to what our method does.

### StableRCA

Read: method section, main theorem, evaluation protocol, conclusion. Not the appendices in full. Run: our version from the paper, since the code link has expired.

**Output.** A score per column, the relative risk variation, used as a ranking. The paper evaluates it with top-k metrics. It does not report how a column changed, which relation changed, or whether the tables should be combined. It does separate a root cause from a column that only inherits the shift.

**Scope.** Phase 1 keeps only columns whose values shift, and the main theorem assumes a marginal shift above 0. A relation change that keeps the values is outside its scope by design. Our version answered same on all 25 such candidates (flip, weak link, blend, swap, no information on 5 tables), and that result depends on phase 1, which we follow apart from the significance cut.

**Where it is ahead of us.** Reported on up to 800 variables, with finite-sample guarantees under its assumptions. Ours has not been shown past about 20 columns.

### Why did the distribution change? (Budhathoki et al., DoWhy)

Read: sections 1 to 5. Code: `kinds/dowhy_tests.py`, with DoWhy 0.14. Results: `kinds/results/closest/dowhy_*.csv`. The graph test was stopped early: `students` complete, `jannis` 10 of 18 runs. Several runs ended in a library error.

**Input.** A causal graph, and the old and new data. Definition 2 keeps the graph fixed and lets only the mechanisms change, so a relation missing from the graph cannot be represented. The paper has a joint version with no target, split additively with KL, and marginal and mean versions for a target, with Shapley values. DoWhy's `distribution_change` needs a target and only looks upstream of it. Only that function was run.

**Output.** A number per mechanism, the Shapley contributions adding up to the total change. DoWhy's default is KL divergence of the target's values, not its mean. The `detail` column of `ext_holdout.csv` says "change in mean", which is a wrong label; the code is fixed but that file is not regenerated.

**Dependence on what it is given.** With the right graph it flagged the changed column in all 5 completed runs where only that column changed, including flip, blend and no information. Reversing the arrows missed it in 3 of 5 and flagged an unchanged column on a fresh sample. Choosing another target never flagged it, in 3 completed runs: 2 flagged nothing and 1 flagged other columns. In the main comparison it got the X-y and W-y edges and their direction from us, so its 78% on the hold-out tables and its new-relationship results use knowledge it would not have. On CaDrift, with the true graph, it got 57%.

**How much it reports.** On `students`, a level change gets 1.94, blend 0.08, no information 0.06. Small by design, since these keep the target's values.

**Cost.** Shared machine, not retimed alone, 500 samples against the library's default of 2000, 240 s limit. Chain table where every column feeds the target, one mechanism changed. 10 columns: 162 s at 500 rows per table, over the limit at 1,000. 5 columns at 2,000 rows: 133 s. 10 columns at 2,000 rows: over the limit. On our tables, median 33 s, from 0.4 to 97 s by table, depending on how many columns feed the target. The worst case for Shapley is 2^n (exact below 6 mechanisms in DoWhy, sampled above). One run per target. Ours on the same chain tables: 4.6 to 7.2 s from 500 to 8,000 rows at 10 columns; 3.7, 7.4, 16, 64 and 231 s at 5, 10, 20, 40 and 80 columns.

**Where it is ahead of us.** It quantifies each mechanism's share when several change at once, and its answer has a causal meaning when the graph is right.

### Towards Explaining Distribution Shifts (Kulinski and Inouye)

Read: sections 1 to 4. Code: `kinds/transport_maps.py`, with the authors' `BaseTransport`. Results: `kinds/results/closest/transport_maps.csv`, 6 candidates on `students` and `jannis`, 1,000 rows per table.

**Input and output.** Two datasets where a shift is taken as given; the paper presents itself as the step after detection. A person chooses the kind of map and its size k. k-sparse moves only the k columns with the largest difference of means. k-cluster shifts k groups of rows. PercentExplained helps choose k. The output is a description for a person, with no verdict and no decision. It treats the shift in the joint distribution, with no target.

**Should it be scored against us.** No. It does not answer same or differs, and the same/differs answers in `ext_holdout.csv` come from a shuffle test we added. Those numbers should not go in the comparison table as its performance. It belongs in related work, compared on what the output says. A detector can be run first, so "it assumes a shift" is not by itself the difference.

**What the output shows.** Value changes read well. `students` T3_level: the second-semester grade moves +4.3 overall, and +4.25 to +4.79 in the three clusters, while our method wrongly says region there. T2: both grades move together, and a quarter of the rows move about +12, which is more detail than we give. A fresh sample still gets an explanation: T1 reports columns moving, with no statement that nothing changed. Relation changes read badly. The sparse rule looks at means, so `students` T4_blend and T5 never select the changed column in the top 3, and T3_flip selects it third (`jannis` T3_flip and T5 select it first). Blend explains 6 to 12% at k=1, against 13 to 18% on a fresh sample.

**Limits of this run.** Two tables, one seed. Categorical columns are integer codes, so moves such as Course +733 mean nothing; one-hot coding would be fairer to it. Standardising is ours. The paper notes empirical optimal transport scales at least quadratically in the samples and is practical for thousands of them.

**Where it is ahead of us.** Magnitude and direction, and which groups of rows move. Worth adding to our output: a kind says what to do, a number says how much.

### Causal Explanation of Concept Drift (Komnick et al., TempXAI workshop at ECML PKDD 2025)

Read: whole paper. Code: `kinds/komnick.py`, Algorithm 1 on PC with the G-test, as in the paper. Their repository is a general framework and was not run. Results: `kinds/results/closest/komnick_*.csv`. Numeric columns are put in 5 buckets, which is ours; the paper's data is discrete.

**Input and output.** A stream with time, or another source of drift, as a causeless node. It discovers one graph and returns three sets: C, the children of time; P, their other parents; A, their ancestors. C with P is the smallest intervention, conditional on P. C with A is the full one. Its contribution is a formal meaning for an explanation: the manipulation that reverses the drift. Algorithm 1 itself is causal discovery plus reading these sets off the graph.

**What it does not say.** How a column changed, which relation changed, or what to do with the data. On `students`, a new region and a level change both give one column in C and a few in P. Reversing a drift also does not fit our setting: the rows of a candidate table cannot be intervened on, and the change may be the reason to want it.

**Results.** Hold-out, 75 candidates: detects 67%, no false alarms on 10 fresh samples. Relation changes that keep the values: no child of S in 21 of 25, the changed column named in 2 of 25. Theorem 2 assumes a faithful model, and this is the same blind spot as CD-NOD, which shares the engine. Clean CaDrift: no false alarms on 14, drifted column in C on 14 of 14 real, 12 of 14 virtual, 9 of 12 severe, with 1 to 2 columns in C. A averages about 5 columns on the level, slope and add candidates. Median 0.5 s.

**Where it is ahead of us.** Precision on relation changes that move the values: on CaDrift's real drifts both find the column in 14 of 14, naming 1.2 columns against our 5.2. Overall on CaDrift it finds the column in 35 of 40 and ours in 33 of 40. A formal meaning for its answer, under its assumptions.

### Beyond Conditional Independence: RCA-DCM (Rahman et al., 2026 preprint)

Read: abstract, contributions, sample-size and cost appendices, limits, and the authors' README. **Not run.** It needs its own packages and one neural model per column on each candidate, and the question it answers is clear from the paper. Every number here is the authors'.

**Goal.** Root causes of an anomaly when hidden confounders may exist. It does not find confounders and does not return them: confounding is something it copes with, using bidirected edges in the graph it is given.

**Input and output.** A normal and an anomalous dataset, already separated, and a causal graph or its total order. The anomalous system is modelled as a change in the functions of the same causal model. For each column it trains a model with that column's mechanism shared across both datasets, and scores how far the two generated distributions stay apart. The output is a ranking. Its main metric takes the top k with k set to the true number of root causes. Its limits section notes the score may never reach zero even with no shift, so it gives no "same" verdict. It says nothing about how a mechanism changed.

**Cost.** One model on normal data plus one per column. Median 41 s per dataset at 12 variables and 1,000 rows per table, with up to 10 parallel workers: about 100 times RCD and 1,000 to 10,000 times BARO. About 2 to 3 minutes at 2,000 and 1,000 rows. The authors list training cost as a limitation.

**Small tables.** Perfect recovery falls from 0.63 at 1,000 and 1,000 rows to 0.27 at 1,000 and 100, and 0.23 at 100 and 100, where a lightweight baseline does as well. Small candidates are common in a data lake.

**Where it is ahead of us.** Hidden confounders, which we do not address, and tolerance of a wrong graph: 0.88 with the true one, 0.84 with 50% extra edges, 0.76 with 50% removed. It does not screen on shifts in values or use conditional independence tests, so it may not share the blind spot of the PC methods. Not tested.

### DCI: Direct Estimation of Differences in Causal Graphs (Wang, Squires, Belyaeva, Uhler)

[arXiv 1802.05631](https://arxiv.org/abs/1802.05631). Read: abstract, model, method and discussion. Code: `causaldag` 0.1a130 through `kinds/dci_tests.py`. Results: `kinds/results/closest/dci_*.csv`.

**Correction to earlier numbers.** `others.py` ran DCI with `alpha_ug=1.0`, which removes nearly every candidate edge, so it missed even a doubled slope on clean linear data. The 39% on the hold-out tables and the DCI lines of `others_summary.csv` come from that setting and should not be used. With `alpha_ug=0.1` it agrees with the authors' stability selection on all 13 synthetic cases, 3 seeds at 0.1 and 1 at stability. On the real tables stability selection finished only `mice_protein`, because of the 15-minute limit, so the numbers below use 0.1.

**Input and output.** Two datasets from linear Gaussian causal models with a shared column order. No target, and no need to learn either graph: its central idea is estimating the difference directly, which helps when the graphs are dense and the difference is sparse. The output is a graph of the edges whose weights differ, oriented where possible. Both a changed weight and a new edge are simply a differing edge. The labels variation, relationship and none used in the scoring are our rule on top of it.

**Results at 0.1.** Hold-out, 75 candidates: values vs relations 61% (ours 85%), kind by our rule 49% (ours 80%), false alarms on 3 of 10 fresh samples (ours 0). Clean CaDrift: 52% (ours 57%, CD-NOD 75%); real 79, severe 42, virtual 36. Median 2.4 s on the hold-out tables, similar to ours; stability selection about 46 s.

**What the linear assumption costs.** Less than expected at finding relation changes, more at telling them from new regions.
- It finds changes where the linear fit moves, including line to square and line to wave.
- It misses a change only when neither table has a linear trend: square flipped and product flipped. Ours also misses product flipped in 2 of 3.
- It uses covariances, so a level shift is invisible on clean data and missed in 3 of 5 hold-out tables.
- A new region on a curved relation looks like a relation change, because the best straight line differs. On synthetic tables it flagged an edge in 5 of 5 on a curve and 0 of 5 on a line; ours said region in all 10. On the hold-out tables it reads the region candidates as relations in 14 of 15.

**No PC blind spot.** It compares coefficients given a conditioning set, so relation changes that keep the values are flagged: 24 of 25 on the hold-out tables, where CD-NOD, StableRCA and Komnick et al. mostly say same. So finding these changes does not separate us from DCI. Telling them from new regions and naming them does. It also caught a halved slope that ours missed in 2 of 3.

**Where it is ahead of us.** Formal consistency guarantees under its assumptions, and it orients edges, which we do not. It was built for sparse differences in large dense graphs, such as gene networks.

### Understanding Concept Drift (Webb, Lee, Goethals, Petitjean)

[arXiv 1704.00362](https://arxiv.org/abs/1704.00362). Read: sections 1 to 6 and conclusions. Code: `kinds/webb_measures.py`, with the paper's measures on 5 equal-frequency bins. Results: `kinds/results/closest/webb_*.csv`. "Conditional drift magnitude" was a name we took from a survey. The paper's terms are drift magnitude, conditioned marginal covariate drift and posterior drift. The earlier `cdm` run in `closest.py` is our adaptation, not these measures.

**Input and output.** A stream with time stamps. Numbers: total variation for any column or set of columns, plus covariate, class, conditioned covariate and posterior drift. These are shown as plots over time and heat maps of pairs, for a person to read. No test, no verdict, no kinds, no decision. The word causal does not appear. It assumes a classification setting but says the techniques generalise to no target, and the pair maps use no label.

**It does reach specific pairs.** The heat map gives drift over each pair of columns. Median over 5 hold-out tables, on the known changed pair:

| Candidate | x | y | pair | pair minus larger column |
|---|---|---|---|---|
| Fresh sample | 0.03 | 0.02 | 0.04 | 0.02 |
| New region | 0.69 | 0.62 | 0.70 | 0.00 |
| Level change | 0.03 | 0.30 | 0.47 | 0.17 |
| Flip | 0.03 | 0.03 | 0.69 | 0.58 |
| Weak link | 0.03 | 0.03 | 0.23 | 0.17 |
| Blend | 0.03 | 0.02 | 0.21 | 0.09 |
| No information | 0.02 | 0.02 | 0.46 | 0.42 |

A person who knows which pair to look at can see a relation change that keeps the values. No PC blind spot and no linear assumption.

**Limits of reading it.** Numbers carry sampling noise, which the paper notes: `mice_protein` (132 rows) has 0.18 on a fresh sample's pair, above blend on `students` (0.10). So no fixed cut works, and a pair has to be chosen among 45.

**A rule on its numbers.** Ours, not the paper's: a pair above chance beyond its columns means relation, a column above chance means values, else same. Hold-out, 75 candidates: values vs relations 67% (ours 85%), detection 93% (ours 88%), no false alarms on 10 fresh samples, value-keeping changes flagged in 23 of 25. Region candidates read as relations in 9 of 15, since other pairs are affected even when the changed pair is clean. Clean CaDrift: 55% (ours 57%); real 86, severe 33, virtual 43. It finds the drifted column in 37 of 40, naming 4.6 columns on average.

**Where it is ahead of us.** Simplicity, with almost no assumptions, and a fair baseline for us: our extra machinery has to justify itself against it. Tracking how drift evolves over time, which we do not address.

### On the Need for a Language Describing Distribution Shifts: WhyShift (Liu, Wang, Cui, Namkoong, NeurIPS 2023 Datasets and Benchmarks)

Read: sections 1 and 3, limits. Code: `kinds/whyshift_region.py`, Algorithm 1 written from the paper for a numeric target, showing the top leaf instead of a threshold. Their package was not run. Results: `kinds/results/closest/whyshift_region.csv`, 6 candidates on 2 tables.

**What it is.** Mainly a benchmark: real source and target pairs on 5 tabular datasets, 22 algorithms, 86,000 model configurations, with shifts decomposed by DISDE. Main finding: on these tables, performance loss is mostly due to Y given X shifts.

**The method.** A target, a classifier for source vs target, weights towards a distribution shared by both, one model per table, and a shallow tree on where the two models disagree. The output is a region of rows with its rule. The paper then shows by hand, in a case study, how the region can suggest collecting data from it or adding a feature.

**What it does not give.** Which relation changed or how. A kind. A decision. It gives a region for one target, and needs labels and models.

**What the run shows.** The rule alone says little: a fresh sample also gets one (`jannis` T1: V17 <= -8.89), close to the one for a flip (V17 <= -8.58). The average disagreement says more. With the right target, in standard deviations, on `jannis` and `students`: fresh sample 0.06 and 0.23, new region 0.07 and 0.32, flip 0.63 and 1.28, so restricting to shared rows keeps a new region from looking like a relation change. With another target this mostly disappears: level change on `students` 0.24, the same as the fresh sample.

**Useful to us.** It states that different shifts require different interventions and calls for a refined language, which supports our framing, in a target-based setting. Its finding that Y given X shifts dominate real tabular data supports caring about relations. It compares only on rows both tables can have, as we do. Its real pairs could be our missing test on real data. That needs ACS downloads, not done.

**Where it is ahead of us.** Real data at scale, which we lack. Its comparison on a shared distribution is more developed than our comparable rows.

### Causal Modeling in Multi-Context Systems (Rabel, Günther, Runge, Gerhardus, 2024 preprint)

[arXiv 2410.20405](https://arxiv.org/abs/2410.20405). Read: abstract, sections 1 and 2, selected results. Theory, with toy examples; a systematic method is left to future work. Tests: `kinds/support_tests.py`, results in `kinds/results/closest/support_tests.csv`.

**What it says.** A link can look absent in one context for two reasons: the mechanism differs, or the context does not hold the values where the link shows (y depends on temperature only above freezing, and winter data never gets there). It separates a graph that describes what each context shows from one that describes the mechanisms. With overlapping values the two reasons can be told apart in some cases, and with negligible overlap they generally cannot.

**Why it matters to us.** It is not niche for our purpose. The paper draws the consequence itself: with one mechanism across contexts, learning on all the data and extrapolating with the other context is in principle safe, and with changed mechanisms it is not. That is our union versus keep provenance. It is the theoretical basis for region versus variation and for "not comparable", and it says the automated method is future work.

**Test on tables.** 10 synthetic cases, 5 seeds, built by us after reading the paper.

| Case | Ours | CD-NOD | DCI | Rule on Webb |
|---|---|---|---|---|
| Hinge, no overlap, link appears | not comparable | values | relationship | relation |
| Hinge, no overlap, link vanishes | **none (wrong)** | values | none | relation |
| Hinge, some overlap, link appears | region | values | variation | values |
| Hinge, some overlap, link vanishes | region | values | variation | values |
| Gate, closed in Q, open in T | not comparable | values | relationship | values |
| Gate, mostly closed, mostly open | not comparable (imprecise) | values | no change | values |
| Changed, same range, link appears | relationship | relation | relationship | values |
| Changed, same range, link vanishes | none | relation | none | values |
| Changed, some overlap, link appears | relationship | values | relationship | relation |
| Same table | same | same | no change | same |

**A fault this found in our method.** `characterise` checks for no live links in T before it checks for columns where the tables do not overlap (`method.py`). So a candidate with no overlap and a flat part of a relation gets "none", which maps to reject, where it should get "not comparable". Not fixed: v3 is frozen and changing it needs a decision and new held-out data.

**Limits.** CD-NOD's "values" comes from our reading, and it gets 9 of 10 on values vs relations here, but it gives no warning at no overlap, where the paper says the cause cannot be identified.

### Detecting and Rationalizing Concept Drift: CDDRM (Yang, Cheng, Luo, Zhou, Zhang, Expert Systems with Applications 260, 2025)

[DOI 10.1016/j.eswa.2024.125365](https://dl.acm.org/doi/10.1016/j.eswa.2024.125365). Read: whole paper. Code: `kinds/cddrm.py`, written from the paper with our own linear NOTEARS, not gCastle, since their repository only generates data. It reproduces the paper's worked example (p = 0.053) but **not its STAGGER results**, so numbers below are for our version, not for CDDRM, and should not be published as its performance. Results: `kinds/results/closest/cddrm_*.csv`, one seed, one thread.

**Closest paper in aim.** Two batches, automatic, names kinds of change per feature, says "why" rather than "when", no classifier. It cites that kinds help decision-making. Must be cited, and any claim that named kinds are new has to be dropped.

**Method.** Definition 3.1 requires an outcome. NOTEARS on each batch, keeping only the coefficients from features to the outcome; again with features shuffled as a baseline. A feature is a cause if its coefficient beats that one shuffle. Causes get a weight by rank, others get 1. A chi-squared test on the two weight vectors reports drift.

**Output.** Type 1: a feature stops being a cause. Type 2: a feature becomes a cause. Type 3: causes change rank. Type 4: same causes, read as a change of intensity.

| Ours | CDDRM |
|---|---|
| Same | No drift |
| New relationship | Type 2, for the outcome only |
| Lost relation, no information | Type 1, for the outcome only |
| New variation | Type 3 or 4 at best, with no direction |
| New region | No type: counted as drift through Type 1 or 2 |
| Different mix | None |
| Not comparable | None |
| Decision | None; "insights to data owners" |

**Major differences.**
1. It does not separate values from relations. The paper says so: under virtual drift "feature distribution differs, leading to changes in causal relations", and scores detecting it as a success. Our central split is absent. On tables, a link that appears gets Type 2 on x and one that vanishes gets Type 1 on x, whether the mechanism is the same (6 cases) or really changed (3 cases).
2. One outcome, and only feature to outcome, though it could be extended: NOTEARS returns all edges, and Fig. 9 shows them. Running it for every column is an obvious reviewer suggestion, so target-free alone is a weak difference.
3. No "not comparable" and no support handling: a link missing for lack of values reads as a feature that stopped being a cause.
4. No decision and no stage in a pipeline. Aim is detection in streams, scored by F1, and understanding for a person.

**Weaknesses in the method itself.** The test uses ranks only, so sample size and coefficient size play no part, and it depends on lambda and the number of features. By computation, with 9 features: losing the only cause gives p = 0.23, losing one of three 0.17, gaining a second cause 0.13, swapping the top two causes about 1.0. Replacing the only cause gives p below 0.001. Doubling every slope leaves both vectors equal, so p = 1 and intensity alone cannot trigger it; Type 4 labels any case with unchanged causes. One shuffle sets each baseline. Linear, with centred data, so coefficients do not see a level shift directly. Unconstrained, NOTEARS can point arrows from the outcome to the features, leaving nothing to read; the paper does not say how it avoids this. The paper admits unstable causality gives false drifts.

**Settings it does not state.** Results swing on them. An edge threshold of 0.3, the default we first assumed, makes it nearly silent. No threshold, as its tables suggest (coefficients of 0.02), makes it flag almost everything. Check against its STAGGER detection, published 1.00, 0.73, 1.00: outcome with no children, no threshold, scaled columns gives 0.93, 0.53, 0.75, the closest found; unscaled gives 0.00, 0.00, 0.98; earlier settings were further off.

**Run at the test's 0.05, right target.**

| | Threshold 0.3 | No threshold (closest) | Ours |
|---|---|---|---|
| Hold-out, false alarms on 10 fresh samples | 3 | 10 | 0 |
| Hold-out, detection | 12% | 63% | 88% |
| Hold-out, values vs relations | 36% | 47% | 85% |
| Clean CaDrift, false alarms on 14 | 2 | 14 | 0 |
| Clean CaDrift, drifted streams flagged | 10% | 85% | 92% |
| Clean CaDrift, values vs relations on drifted | 30% | 60% | 57% |

The 60% is not a real lead: it calls almost everything a relation, including all 14 streams with no drift and 86% of the value changes. Nothing has both few false alarms and good detection. Likely cause, not proven: a noise feature beats its single shuffle about half the time, so with no threshold causes appear at random. With another target the test still fires on most candidates, so the cost of the wrong target could not be measured this way; the changed column was named in 24 of 45.

**Same-mechanism cases, closest settings, 3 seeds, 6 columns.** The test fires on none of them, and on 1 of 3 same-table runs. Reading the types anyway, x gets Type 2 when the link appears and Type 1 when it vanishes, whether the mechanism is the same or changed; one of 18 same-mechanism runs gives no type on x.

**Cost.** On the same chain tables as ours, one thread, with our NOTEARS, while another experiment was running (`cddrm_cost.csv`). 10 columns: 4.4 to 5.0 s from 500 to 8,000 rows per table (ours 4.6 to 7.2). 2,000 rows: 1.1, 5.2, 21 and 87 s at 5, 10, 20 and 40 columns (ours 3.7, 7.4, 16 and 64). Rows matter little here partly because our NOTEARS works from a covariance matrix. Paper's own, on a laptop with 9 features: 0.26 s at 500 rows, 1.59 s at 10,000, without saying if that covers the four NOTEARS runs. So no real speed difference at this size. Timed with a threshold of 0.3, applied after fitting; on our tables the median is about 3 s under both settings. Ranks use absolute values, so a flipped slope alone leaves the weights unchanged.

**Where it is ahead of us.** A real application, with ranks of feature importance towards an outcome, simple to compute, and a recurring-drift evaluation. Its detection on streams is out of our scope.
