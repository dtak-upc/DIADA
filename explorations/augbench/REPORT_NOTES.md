## Setup

**Lakes and queries.** The AutoFeat lakes and queries of the Matryoshka paper (`benchmarks/paper/autofeat_queries.json`,
Zenodo 10.5281/zenodo.23663494). The archive's copies of each query table were removed from the lakes. Query tables
are prepared with the paper's `prepare_query_table_paper`, setup "categorical": key, categorical features, target
(numeric query features dropped). In six lakes the query table holds only its key and a constant column, so the base
predicts the majority class.

**Evaluation.** The paper's protocol: the query table plus the system's added columns (left join on the key),
`prepare_augmented_table`, then `detect_target_leakage` drops columns with Pearson > 0.99 or R² > 0.999 with the
target. One 80/20 split of the query keys (random_state 10), the same for every system. AutoGluon with AutoFeat's
four models (RF, LightGBM, extra trees, XGBoost), default hyper-parameters; the metric is their mean test accuracy.
A table with no usable feature scores the majority class.

**Fairness.** One (system, lake) per Docker container, sequentially, nothing else running. Each system's own budget is
300 s; a run is killed at 360 s. A system that times out on a lake is not run on bigger lakes. Index builds are
separate runs (limit 3600 s), reported as offline time.

**Discovery for the baselines.** As in the paper: ARDA, AutoFeat, Kitana and METAM use the LSH Ensemble index
(containment ≥ 0.1 with the query key, top 20 columns); QCR, COCOA and Matryoshka use their own PostgreSQL indexes.

**Discovery for DIADA and the G-test: FREYJA** (github.com/dtim-upc/FREYJA)

| Step | Setting |
|---|---|
| Profiling | every column (`varchar_only=False`; the lakes' keys are integers, which FREYJA's text-only default skips), 4 workers |
| Query table | its key column only (like every other system's discovery; the target and features are never join columns) |
| Ranking | FREYJA's pre-trained model `gradient_boosting_ne100_lr0.05_md3_ss0.8_msl10.pkl`, top 10 per query column |
| Search | breadth-first from the query key, up to 4 hops; later hops query every non-float column of the tables reached in the previous hop, except the column each was joined on |
| Join rule (ours) | an unreached table joins on its best-ranked column; no score cut-off (FREYJA has none); a non-unique join column is aggregated first (numeric mean, text mode) |

**Discovery "FREYJA guided"** (ours, `guided_joins.py`): FREYJA's candidates (top 50 per non-float column, ties
included) resolved by the target. In these lakes every key column holds the same values, so FREYJA's profiles (and
LSH's containment) tie the right key with the wrong ones; a wrong-key join pairs each query row with an unrelated row,
so the joined columns come out independent of the target.

| Step | Setting |
|---|---|
| Test | the candidate table aligned to the query rows through the candidate join, then each of its columns against the target: G-test on 10 buckets (equal values in one bucket), on 5,000 sampled query rows |
| Choice | breadth-first, up to 4 hops; each table joins through its most dependent candidate if p < 0.01 / (the hop's tests) |
| Bridge | a table with no dependent column may join if a table reached through it has one (one hop of lookahead; Bonferroni over all the hop's tests) |
| Guard | a column that itself depends on the target is never a join column |
| Check | on the 6 synthetic lakes (correct joins known): 79 of the 93 reachable tables joined, every one through its correct key (rows identical to the correct join); the 14 left out have no column dependent on the target |

**Discoveries "LSH guided" and "Matryoshka overlap guided"** (`candidates.py`): the same guided resolution on the
candidates of two other generic, target-agnostic discoveries, to test whether the result depends on FREYJA.
"LSH" is the LSH Ensemble index the LSH-based systems use (ARDA, AutoFeat, Kitana, METAM): MinHash query at
containment 0.1, then exact containment. "Matryoshka overlap" is Matryoshka's key-overlap seeker: COUNT(DISTINCT key)
over its PostgreSQL index, restricted to the columns that index treats as keys. Both use the top 50 candidates per
column, as for FREYJA.

| | FREYJA guided | LSH guided | Matryoshka overlap guided |
|---|---|---|---|
| Tables joined (of 93 reachable, 6 synthetic lakes) | 79 | 80 | 77 |
| Wrong-key joins | 0 | 0 | 0 |
| Candidate queries, online (s) | 0.3 to 16 | 0.1 to 14 | 0.1 to 156 (miniboone) |
| Differences | | bioresponse: 34 tables instead of 33 | credit: 2 of 5 tables, so DIADA scores 0.668, below the base 0.690 (the bridge tables' keys are likely not among its index's key columns; not checked); school: 13 joins, 70 columns instead of about 260, and DIADA D/E neighbours score 0.989 instead of 0.970 |

DIADA's accuracy is identical across the three discoveries on steel, eyemove, jannis and miniboone. It is within
0.01 on bioresponse (0.777 to 0.795). FREYJA and LSH also match on credit and school. So the result does not
depend on FREYJA: the LSH index the dedicated systems already use gives the same numbers once the guided step
resolves its candidates.

**DIADA and the G-test.** One composition of the joined relation (target included, all query rows), 10 buckets,
missing values as their own bucket. DIADA C: `=`/`≠` (DIADA's default); D: the six ordered operators; E: `=`, `≠`,
`<`, `>` (the paper's operators). CompiledLIMA (bitset search, identical output to LIMA), edges with soundness > 4,
empty_after 1,000,000, patterns of at most 3 predicates (`check_maxsize.py`: wherever the exact search finishes, the
same neighbours and components, at most 18 of 20,588 edges missed; school's exact search runs out of memory). G-test: every pair, Bonferroni 0.01. Selected features: the lake columns adjacent to the target
(neighbours) or in its connected component (component).

## Departures from the systems' defaults

- **Threads.** 12 CPUs (the paper: 128); n_jobs 12 (the paper: 16).
- **Budget.** 300 s for every system (the paper: Matryoshka 1000 s).
- **QCR** needs a numeric target: run on the 0/1 target (our adaptation).
- **COCOA** has no default k: 20 joinable and 20 correlated columns.
- **METAM.** The adapter's patches (all LSH join paths instead of the first; the target renamed to "class", which its
  oracle hard-codes; three crash fixes: an off-by-one in its first centre, an endless recursion, a stop when nothing
  is left to query). On reaching its budget it returns the best table it scored.
- **AutoFeat.** Patched mRMR redundancy: with nothing selected yet (a query table holding only its key) the original
  indexes with an empty array and crashes; the patch scores relevance alone, mRMR's first step. AutoFeat's adapter
  writes the query table, target included, into the lake folder; we delete it after every AutoFeat run, otherwise the
  indexes built later expose the target (we found and reran this).
- **Kitana.** A stand-in for its missing `PreProcessor` (reads the prepared query table).

## Known problems and caveats

- **One split.** Every score comes from one 80/20 split (the paper's protocol); test sets are 200 (credit) to 14,600
  (miniboone) rows. On the small lakes a difference of 0.01 to 0.02 is a handful of rows.
- **School key case.** The paper's preparation lowercases the key (`01m015`), the lake has `01M015`; the LSH search is
  case-sensitive, so ARDA and Kitana got nothing on school. Fixed: their LSH search reads the raw key; both rerun.
- **METAM** stopped at its 300 s budget on eyemove (‡). The rule counted that as a timeout, so METAM is skipped from
  bioresponse on.
- **DIADA on school** timed out in the first run. FREYJA's joins give about 500 columns there, many of them text
  with up to 1,774 distinct values (DIADA keeps text columns as they are). Fixed by the bitset search and the
  3-predicate cap. DIADA now finishes on school in every setting:
  - FREYJA: C 43 s, E 98 s, D 205 s online.
  - FREYJA guided: up to 290 s (D, close to the 300 s budget).
  - Matryoshka overlap guided: 26 to 31 s, since it leads to fewer columns.

  It no longer runs outside the rule (†) on jannis and miniboone.
- **FREYJA's weak joins.** The integer keys all get the same profile score, so FREYJA also joins the query key to
  other tables' keys (`Key_0_0 = Key_1_1`); the LSH join paths contain the same joins (containment 1.0). Some later
  hops add near-zero-score joins (e.g. `pe.Borough = gender.Category` on school).
- **COCOA** always adds one column, its target-rank artefact, which the leakage check drops: it never changes the base.
- **Covertype** is left out. Matryoshka ran out of memory there (12 workers, 10.7 GB), ARDA and Kitana timed out, and
  its scoring was stopped. DIADA ran on it (†, 44 to 46 s online, 0 to 5 columns) but is not scored.
- **Not run.** CAAFE (skipped by decision), Retrieve-Merge-Predict and FeatNavigator (not integrated yet).
