# Union search with dependencies: working notes (22 Oct 2026)

Discussion with the user: can DIADA judge what a unionable table T *adds* to a query table Q
(not only whether the union is correct)? Initial idea: compare the DIADA graph of Q with the graph of T.

## Literature checked
- DUST, Khatiwada, Shraga, Miller, EDBT 2026 (arXiv 2509.01012). Returns k tuples that are unionable
  and diverse with respect to Q. Holistic column alignment (RoBERTa column embeddings plus clustering),
  a fine-tuned RoBERTa tuple embedding (about 30 GPU-hours, trained on TUS pairs), pruning,
  hierarchical clustering into k*p clusters, re-ranking by minimum distance to Q. Per-query time:
  alignment 24-46 s, diversification 85 s on SANTOS. Does not model column relationships or value
  distributions, and does not evaluate downstream ML.
- Novel Table Search (ANTs), Kassaie and Miller, arXiv 2603.07235 (March 2026). Table-level novelty,
  with axioms (blatant duplicate, dilution). The score is syntactic: per-attribute (1-syn_sim)^b *
  sem_sim, using Jaccard for large domains and JSD over values for small ones. Scores each attribute
  separately, so there are no relationships between columns. One IMDb regression experiment. Benchmarks
  are TUS, SANTOS and Ugen-v2, with "diluted" copies added.
- SANTOS (Khatiwada et al., SIGMOD 2023) uses semantic column relationships to decide whether a union
  is *correct*. A statistical relationship that differs between tables can therefore also mean a wrong
  match, not novelty.

## Toy experiment (`toy_union.py`, output in `out/`)
Q has 3000 flats (zone, size, rooms, year, price). DIADA (jar) edges of Q: zone-price, size-price,
rooms-price, size-rooms. The candidates:

| T | what it is | graph diff, added / lost edges | union with source column S: direct S links |
|---|---|---|---|
| T1 | same generator | 0 / 0 | none |
| T7 | same generator, 300 rows | 0 / 2 | none |
| T2 | bigger flats, same price rule | 0 / 0 | size (rooms and price are explained by size) |
| T3 | price x1.5 per m2 | 0 / 0 | price (not explained) |
| T4 | price set by zone and year | 1 (year-price) / 2 | price, plus relations that change |
| T5 | each column shuffled | 0 / 4 | none, visible only conditionally (I(S;price)=0.001, I(S;price given size)=0.20) |
| T6 | rooms is really the floor | 0 / 2 | rooms, which has no relations left in T |

Findings:
1. Ranking by symmetric graph difference puts noise first (T5), then a wrong match (T6) and a small
   sample (T7), and misses T2 and T3.
2. Counting only the edges T *adds* is robust, because noise, small samples and wrong matches can only
   remove edges (soundness). It still misses coverage (T2) and level shifts (T3).
3. Union view: Q+T plus a source column S. Union value then becomes a DIADA question with S acting as
   a hub. The categories are redundant (S linked to nothing), coverage (S linked directly only to
   "input" columns, the rest explained), relation change (a direct S link that nothing explains), and
   suspicious (a direct link to a column that lost all its relations in T, or no structure in T).
4. Blind spot: a change in relations alone (T5) leaves no pairwise S edge, so DIADA's Apriori rule never
   explores {S, A, C}. A check on S together with a pair of columns is needed (HSIC per S value).
   Taking the maximum over single conditioning columns over-flags through colliders (T2 zone given
   price, T3 size given price). Proper conditioning sets are needed, i.e. a PC-style procedure on the
   union graph.

## Open questions for the user
- What is "utility"? Exploration (novel information) or a downstream target (ARDA-style)?
- Benchmark: the TUS, SANTOS and UGEN benchmarks label unionability, not utility. A semi-synthetic
  option is to split real tables into Q and T by selection, noise or wrong matches.

## Related work found for the novelty assessment (22 Oct)
- Statistical ingredients that already exist outside data management:
  - CD-NOD (Zhang, Huang et al., IJCAI 2017 / JMLR 2020, arXiv 1903.01672) adds a domain index as an
    extra variable and runs PC, i.e. the "source column S" trick. JCI (Mooij et al., JMLR 2020) is similar.
  - Feature shift localisation (Kulinski, Bagchi, Inouye, NeurIPS 2020, arXiv 2107.06929) finds which
    features shifted, using conditional distribution tests (our part A).
  - DCI (Wang, Squires et al., NeurIPS 2018, arXiv 1802.05631) estimates which edges changed between two
    datasets (our part B). It notes that running PC on each dataset and subtracting misses edges present
    in both with a different strength, which is the flaw of a plain graph difference.
- Table union search context:
  - "Something's Fishy in the Data Lake" (Boutaleb et al., TRL@ACL 2025, arXiv 2505.21329): table union
    search benchmarks are weak; over 90% of ground-truth pairs share at least 50% of exact column names.
  - Table-centric table union search (arXiv 2603.17298, 2026).
  - LakeMLB (2026 preprint): a machine-learning benchmark over data lakes with union scenarios.
- No paper found that uses statistical dependencies between columns to judge what a union adds.

## Fixes for errors 1, 2, 3a (`union_profile.py`, 28 Oct; output in out/profile_*.csv; 5 seeds, about 5 min)
- Error 1: keep a "hidden" flag only when the conditioning column has no shift of its own. The about 10
  false flags per seed (T2, T3, T4, T6) go to 0, except one chance flag (T6 year, seed 2). T5's 4 flags are
  kept in 5/5 seeds.
- Errors 2 and 3a, part B: for every DIADA edge of Q or T, the pair-space agree/differ MI inside Q vs inside T
  (each table bucketed on its own, distinct pairs). The difference gets a 95% interval from half-samples
  without replacement, with a 20% margin. A "range" check follows: if P(C|A) or P(A|C) is unchanged on the
  stacked table, the strength moved only because of a shift in the other column.
  - T3 vs T4 are now separated in 5/5 seeds (T3: no relation changes; T4: size-price and rooms-price
    weaker, year-price stronger).
  - T5 in 5/5: all relations weaker, values unchanged, "broken".
  - T6 in 5/5: rooms lost all relations and changed values, "wrong match?".
  - T7 (300 rows): no false alarms in 5/5.
- First version used a bootstrap. Duplicated rows look like extra agreement, which made T7 look
  "stronger" in 2/5 seeds. Half-sampling removed that.
- Verdicts 31/35 correct (first run 28/35). All 4 errors are T2 (bigger flats) read as "relation changed":
  - Seeds 1, 2, 4: price-rooms gets stronger. It is a transitive link (through size), so neither of its
    single conditionals is preserved. Fix: apply V2 to the graph before comparing, or condition the range
    check on the edge's neighbours.
  - Seed 0: rooms-size range check is borderline (I(S;rooms|size) = 0.0053 against a floor of about 0.0058).
- "same" is almost never reached (0-1 links per candidate). At 3000 rows the interval is wider than a 20%
  margin, so the output is "changed" or "no evidence of change". Calling links "same" needs roughly
  2-8x more rows (more for weak links), or a larger margin.
- Part A chance errors: 2 of 175 column checks across seeds (T4 zone seed 1, T6 year seed 2), from many
  tests at mean + 3 sd.

## Benchmarks checked (28 Oct)
- TUS-Small/Large and SANTOS-Small: seed tables split into smaller tables by random sampling of rows and
  columns (SANTOS adapts the TUS procedure); same seed means unionable. Averages: TUS-Small lake 3778x9,
  SANTOS-Small lake 5473x11, queries 21402x12; 65-90% string columns ("Something's Fishy", arXiv 2505.21329).
  Because rows are random samples of the same seed, candidates are statistically the query's population,
  so our expected answer is "redundant" for all. Use: a false-alarm control at scale on real data.
- UGEN-V1/V2 (8-107 rows, LLM-generated), Pylon (53-90 rows), LB-Webtable (35 rows): too small for statistics.
- LakeBench OpenData: real data.gov tables, about 72k rows x 19 columns, human unionability labels. Labels
  say nothing about what a table adds. Use: scalability and real cases.
- Novel Table Search's "diluted" TUS/SANTOS: copies mixed with Q's tuples. Syntactic novelty only; for us
  both the original and the diluted copy are "redundant".
- LakeMLB (arXiv 2602.10441): 3 union pairs from different cities (MSTraffic MD/Seattle, NCBuilding NY/Chicago,
  NCTaxi NY/Chicago), 10k-100k rows, with a downstream classification task. Appending rows gave an
  average of -0.55 points (33% win rate) and sometimes hurt a lot. Use: a case study for predicting when
  a union helps or hurts. Only 3 pairs, partly aligned schemas, label taxonomies mapped.
- Plan: build our own semi-synthetic benchmark from real tables, following the critique's criteria
  (controllable generation, labels richer than binary): random split (redundant), split by a column
  range (coverage, with known direct S link), natural splits with the split column dropped (real
  heterogeneity), corruptions (shuffle, wrong match, unit change), and rule changes. Score with
  ground-truth categories plus downstream ML gain.

## Expected behaviour of competitors (28 Oct, reasoning only, not measured)
- DUST judges each row alone, by the distance of its text embedding to the nearest Q row. A relation is a
  property of many rows, so:
  - rule changes whose rows each look plausible (T4) are missed;
  - shuffled or wrong rows (T5, T6) look new, and so are rewarded (its pruning step also keeps outlying
    rows) — if the embedding notices number combinations at all;
  - if it doesn't, numeric coverage (T2) and level shifts (T3) are missed instead.
  It can't tell "new and consistent" from "new and contradictory" either way. Good on text and new
  categories.
- Novel Table Search (ANTs) scores each column separately (Jaccard / JSD of values):
  - T5 (shuffled) looks identical to Q, so noise is not rewarded, but it isn't flagged either;
  - wrong matches (T6) look novel;
  - a random split of continuous columns looks novel, because exact values rarely repeat.
- Cost: DUST about 30 GPU-hours of fine-tuning, an embedding for every row in the lake, 24-46 s of
  alignment plus about 85 s of diversification per query on SANTOS. Ours: counts per column pair,
  no GPU; part A is O(columns^2) conditional tests per candidate, which needs sketches for wide lakes.

## DUST run on the toy (29 Oct, `dust_on_toy.py`, seed 0; output in out/dust_*.csv)
- DUST's code and its fine-tuned RoBERTa checkpoint (tus_finetune_roberta, from the authors' Drive zip,
  1.3 GB, extracted to external/dust/out_model), run on CPU with main.py's settings. Lake = all 7
  candidates (18,300 rows, sampled to 10,000); query sampled to 100 rows; k = 100 and 500.
- Embeddings barely separate anything: the distance to the nearest query row is about 2e-5 cosine for
  every candidate (mean 2.3e-5 for T1 to 3.0e-5 for T3/T6).
- Selection is close to proportional to each table's share of the lake. Enrichment (selected share /
  lake share) at k=500: T1 0.65, T2 0.86, T3 1.25, T4 1.25, T5 1.03, T6 0.97, T7 0.86; k=100 similar.
  So DUST mildly avoids the redundant table and mildly prefers rows with shifted prices. It neither
  rewards nor avoids noise (T5) or the wrong match (T6), and it slightly under-picks the coverage table (T2).
- My prediction "rewards noise" was wrong. The other side of the dilemma happened: on numeric rows the
  embedding sees little, so it can't tell any of the cases apart.
- Cost: 685 s to embed 21,300 rows on CPU (about 31 rows/s); 42-44 s of selection per k.
- Caveat: one seed, one sample; the toy is almost all numeric, which is outside the text-heavy data DUST
  was trained on.

## Benchmark v1 (29 Oct): bench/{generate,ours,dust_baseline,utility,report}.py, results in bench/results/
- Three bases (house_sales, bank, diamonds). Q = 3000 rows of a sub-population (coverage column in its
  lower 60% and natural group A). Eight candidates each: redundant, small, coverage, natural, level, rule
  (target re-paired to follow another column), noise, wrong (column holds another attribute).
  Held out: Q_test and a clean full_test.
- Ours: 19/21 known-type verdicts correct, 1-4 s per candidate. Misses are both wrong matches:
  - bank: campaign has no links in Q's graph, so there are no anchors to check it against;
  - house: sqft_lot gains a link with lat, so the rule "all of its Q links got weaker" fails. A relaxed
    rule ("all Q links changed") would pass, but that would be post-hoc and is not applied.
- Utility (HistGradientBoosting; gain vs Q alone; positive = helps):
  - coverage helps most on full_test (+58% diamonds, +26% house, +2% bank);
  - rule and noise hurt (-6% to -190% on Q_test), and adding the source column S removes most of that harm;
  - redundant gives small gains (+1.5% to +6% on Q_test; more rows);
  - level and wrong matches are nearly harmless for trees;
  - diamonds natural (other colours) hurts without S (-21%) and helps with S (+6%), consistent with our
    "price differs directly".
- DUST enrichment at k=500:
  - diamonds: favours coverage (3.31) and the unit change (2.54); avoids noise (0.18), rule (0.16) and
    redundant (0.21);
  - bank and house: near 1 for everything except the level change (1.5-1.7).
  DUST does not separate harmful from useful candidates, and its strongest preference (unit changes) has
  about 0 utility.
- Plain graph difference ranks noise (house -17 edges) and small tables (house -12) as most novel.

## Paper framing, user's decisions (1 Nov)
- Point of the work: extend DIADA from columns to rows. Find schema-compatible data whose rows show
  statistical patterns the query table doesn't have, or more nuanced versions of its patterns, so that the
  data better characterises the domain. Data with the same information is fine but limiting.
- Target-agnostic; a target is optional at most. A union may make a model worse on Q's own population; the
  answer is to keep provenance, not to reject the data. "System" is acceptable (it will be built).
- Not claimed: first to add rows for a model (Kitana, Mileena do; they need a target). Claimed: first to
  judge a union by the statistical patterns it adds. State-of-the-art analysis comes second.
- Open points raised:
  - a consistent but false pattern can't be told apart from a real one by statistics alone;
  - a change of shape with similar strength (linear vs non-linear) is not named by the current method;
  - evaluation must also test on T's own population and on several targets per table;
  - a ranking score is still undefined.
