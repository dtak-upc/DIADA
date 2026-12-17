# Running the resubmission experiments on another machine

State on 17 Dec 2026. This guide covers the new framing: relate data, compute information (G-test), serve. It replaces
`HANDOFF.md`, which describes the old LIMA / predicate framing.

## 1. What changed in the code

The method now lives in a new package, `src/diada/lake/`. The old `src/diada` (LIMA, predicates) is untouched and
unused here.

| Step | File | What it does |
|---|---|---|
| 1. relate | `discover.py` | Every table is a base. Its columns are scored against the other tables (containment by default; FREYJA and WarpGate as options). Only pairs with a key column on one side are compared. The best pair per table is kept and cut at the elbow. |
| 2. information | `information.py` | Builds each base's wide table **in memory only**: left joins, the added table reduced to one row per join value. Runs the sequential G-test of MI ≤ δ (δ = 0.005) on pairs with a base column. Writes **one dependency graph**, where each link records the base it was found in. |
| 3. serve | `serve.py` | When a target arrives: looks up its links, then **rebuilds just those columns on the target table's rows** (through the stored joins). No wide table is stored. |
| 3. options | `select.py` | everything (default), elbow, top-k, unique (coverage + conditional test), unique_elbow, plus variants (`unique_d001`, `unique_b20`). |
| driver | `build.py`, `cli.py` | `python -m diada.lake build | serve | info` |

What a build stores, in its output folder:
- `build.json`: settings, seconds per stage, sizes.
- `nodes.parquet`: one row per column.
- `joins.parquet`: step 1's joins.
- `edges.parquet`: the graph, as `a, b, mi, base, kind`.
- `wide.csv`: per base table, the rows read, pairs, links and seconds.

The structure size is the size of the first four.

There are no predicates and no LIMA anywhere in the new code. All variants are `diada.lake.Settings` fields:
- step 1: scorer, traversal;
- step 2: pairs, delta, sample, sequential, decision.

**Checked on this machine** (Kitana lake, 309 tables):

| What | Result |
|---|---|
| Step 1 joins, containment / FREYJA / WarpGate | identical to the earlier runs (30,116 / 23,226 / 67,544 joins chosen) |
| Step 2 links | identical: 1,189,218 links, strengths equal to the last digit |
| Served columns (4 targets) | identical columns and strengths. Only one True/False column has its two codes in swapped order, which changes no model split |
| Models (2 targets) | the same improvements as before, within RF noise (for example t089: 30.6 vs 31.4 %) |
| Build time | step 1: about 30 s; step 2: about 170 s; structures: 7 MB (after the speedups of 17 Dec, results unchanged) |

## 2. Files to commit

The user commits and pushes; this guide is part of that commit. Everything below is untracked unless noted:
- `src/diada/lake/` (new package);
- `resubmission/` (runners, `run.sh`, this guide);
- `explorations/augbench/common.py` (modified, 3 lines: it now also reads `resubmission/augbench_queries.json`);
- `explorations/step1/` and `explorations/select_eval.py` (earlier step 1-3 explorations, kept for reference);
- `pyproject.toml` (modified: numba and pyarrow added to the dependencies);
- `HANDOFF.md` (a note at the top pointing here).

`results/resub/` is empty: the test outputs from this machine were deleted, so the runners start clean.

## 3. Setup on the other machine

1. **Repository.** Pull the branch. If the paths differ from `C:\Projects\DIADA` and `C:\Projects\DIADA_external`, set
   `DIADA_HOST`, `KITANA_HOST`, `REAL_HOST` and `FREYJA_HOST` before calling `resubmission/run.sh`. The older wrappers
   (`explorations/augbench/run.sh`, `run_all.sh`, `explorations/kitana/run.sh`) have `C:/Projects/DIADA` written in
   them: edit those lines if the path is different.
2. **Docker.** The images `augbench` and `freyja-runner`, the network `mnet` and the PostgreSQL container
   `matryoshka-pg`: as in `HANDOFF.md` section 2. The PostgreSQL database must be empty or disposable: the systems
   rebuild their indexes.
   - Give Docker 32 GB of memory or more.
   - Check the image: `docker run --rm augbench python -c "import numba, lightgbm, pyarrow, scipy"`.
3. **Data to copy** (none of it is in git):

| What | From (this machine) | Size | Needed for |
|---|---|---|---|
| Kitana lake | `DIADA_external/kitana/mk_lake/`, `tables/`, `meta.json` | 1.1 GB | R3, all Kitana ablations |
| FREYJA profiles, WarpGate embeddings | `DIADA_external/kitana/step1/profiles/`, `step1/warpgate/` | 14 MB | step 1 ablation (FREYJA, WarpGate configs) |
| FREYJA code and model | `DIADA_external/FREYJA/` | — | step 1 ablation (FREYJA configs) |
| AugBench + DIADA lakes and queries | Docker volume `augdata` (export / import: `HANDOFF.md` section 2) | — | R1, R2 |
| DIADA noisy tables | `data/noise_un/` | — | only to rebuild the `diada_*` lakes (`build_diada.py`) |
| bnlearn networks and truths | `data/benchmarks/bnlearn/`, `bnlearn_gaussian/`, `results/ground_truth/bnlearn/` | 17 MB | step 2 test ablation |
| Real lakes (NYC, CUK) and the ITW query tables | already on the other machine (earlier ITW run) | 27 GB | R4 |

   Put the real lakes under `REAL_HOST` as `nyc/`, `cuk/` and `itw_queries/` (one `<query>.csv` per query, the
   `query_table` names of `itw_queries.json`).
4. **Smoke test** (about 10 minutes):
   ```
   sh resubmission/run.sh python /diada/resubmission/kitana.py build main
   sh resubmission/run.sh python /diada/resubmission/kitana.py serve main --targets 3
   ```

`resubmission/run.sh` mounts everything: repo, Kitana, real lakes, FREYJA, the `augdata` volume and
`results/augbench`. It also takes a lock, so only one run goes at a time (fair timings); set `NO_LOCK=1` to skip it.
Every runner resumes: finished lakes, targets and builds are skipped. Outputs go to `results/resub/`. Use `CPUS=16`
to pin the cores; record the machine (CPU, cores, memory) with the results.

## 4. The experiments

The times below were measured on this machine (one Kitana build), so treat them as rough.

### R1 "remove noise" (DIADA's 17 noisy tables) and R2 "find and select" (AugBench)

Lakes:
- R1: `diada_*` (17 of them).
- R2: the 8 AutoFeat lakes, in two settings, every system run with its base configuration:
  - **(a) own discovery:** `credit steel eyemove bioresponse school jannis miniboone covertype` as published
    (multi-hop). Each system finds its joins as it implements it; DIADA with its step 1.
  - **(b) reconstructed table:** `<lake>_one`, the original table rebuilt from the true joins and put in the lake as
    one table, so every system starts from the same table. Built for the lakes with true joins (`build_one.py` says when
    it skips one: `school` has none, and `covertype` only if all its tables hold the query key).

Steps:
1. Build the reconstructed lakes, once (they need the `_tj` lakes of `build_tj.py` and the prepare step):
   ```
   sh explorations/augbench/run_all.sh "credit steel eyemove bioresponse jannis miniboone covertype" prepare
   sh resubmission/run.sh python /diada/explorations/augbench/build_tj.py --lakes credit steel eyemove bioresponse jannis miniboone
   sh resubmission/run.sh python /diada/resubmission/build_one.py credit steel eyemove bioresponse jannis miniboone covertype
   ```
   The `_tj` lakes are already in the `augdata` volume if it was copied; then only the last line is needed.
2. Systems, on the same machine. Their outputs in `results/augbench` are not in git.
   ```
   sh explorations/augbench/run_diada_rest.sh                                          # R1: every system + index sizes
   sh explorations/augbench/run_all.sh "credit steel eyemove bioresponse school jannis miniboone covertype"   # R2 (a)
   sh explorations/augbench/run_all.sh "credit_one steel_one eyemove_one bioresponse_one jannis_one miniboone_one covertype_one"   # R2 (b)
   ```
   Allow up to about one hour per lake (13 steps of at most 6 minutes).
3. DIADA, on the same lake names (R1 shown with one lake; list them all):
   ```
   sh resubmission/run.sh python /diada/resubmission/bench.py build diada_bank credit credit_one ...
   sh resubmission/run.sh python /diada/resubmission/bench.py eval  diada_bank credit credit_one ...
   sh resubmission/run.sh python /diada/resubmission/bench.py eval  diada_bank credit credit_one ... --model rf
   sh resubmission/run.sh python /diada/resubmission/bench.py sizes diada_bank credit credit_one ...
   ```

What `eval` compares, all on the same rows and splits (80/20, seeds 0-4):
- the query alone;
- whole (query + its whole step 1 wide table);
- DIADA everything / elbow / top20 / top50 / unique / unique_elbow;
- every system.

Measures:
- the score (accuracy / R²);
- columns added;
- injected noise sent (R1);
- unused columns and irrelevant / redundant groups;
- offline seconds (steps 1-2) and online seconds (serve + select);
- structure bytes.

Outputs: `results/resub/bench/runs.csv`, `runs_rf.csv`, `serve.csv`, `sizes.csv`.

### R3 "one lake, many targets" (Kitana) and the Kitana ablations

**Targets: 137, settled.** They come from the 256 queries of the Kitana leave-one-out benchmark (the set the
Matryoshka paper uses), cut by size and copies, never by results:

| Step | Queries left |
|---|---|
| Kitana benchmark | 256 |
| At most 20,000 rows (to keep every system's per-target runs affordable) | 200 |
| At least 300 rows (enough rows for 5-fold CV) | 182 |
| One copy per table (identical target, rows and keys) | 137 |

The 56 tables over 20,000 rows are left out for time; the paper should report this selection. `kitana.py` (`targets()`)
applies these rules, in the seeded order of the earlier runs.

```
sh resubmission/run.sh python /diada/resubmission/kitana.py build  main                 # about 3-4 min
sh resubmission/run.sh python /diada/resubmission/kitana.py serve  main                 # 137 targets, about 6 min
sh resubmission/run.sh python /diada/resubmission/kitana.py models main [--systems]     # RF + GBM, about 13 s per target and option
```

- `kitana.py list` shows every config.
- `serve` reads the lake's tables first (a warm service); `--cold` times the reads too (`read_s` per target).
- `models` uses the Matryoshka paper's protocol: categorical query setup, leakage filter, RF (tuned) and GBM, 5-fold
  CV, improvement over the query alone.

Systems on Kitana (`--systems`):
```
sh resubmission/run.sh python /diada/resubmission/kitana_systems.py matryoshka            # one index, each target excluded
sh resubmission/run.sh python /diada/resubmission/kitana_systems.py layout              # a lake per target for the rest
sh explorations/augbench/run_all.sh "kitana_t012 kitana_t089 ..." "prepare lsh arda autofeat kitana index_qcr qcr index_cocoa cocoa metam"
```
See issue 2 about the cost.

Outputs:
- `results/resub/kitana/<config>/` (builds);
- `served/<config>/` and `served_<config>.csv` (columns sent per option, seconds);
- `runs.csv`.

### Step 1 ablation: discovery variants

Configs: `main` plus `containment_key_all`, `containment_all_all`, `containment_all_base`, `freyja_key_base`,
`freyja_key_all`, `freyja_all_all`, `freyja_all_base`, `warpgate_key_base`, `warpgate_key_all`. Each config is
build → serve → `models --options everything`.

Measures:
- preparation, search and selection seconds (`build.json` step1);
- wide-table seconds and size (`wide.csv`);
- step 2 seconds;
- the improvement.

Builds with every pair (`*_all`) take 40-90 minutes each. Allow about 6-8 hours for the builds and about 1 hour of
models per config.

### Step 2 ablation: the choice of test

```
python resubmission/tests_known.py run       # bnlearn: 9 discrete, 4 Gaussian, 4 mixed networks, 2,000 / 20,000 / 200,000 rows
python resubmission/tests_known.py tables    # table 1: how many links (and errors) per method; table 2: which pairs
```

Methods:
- DIADA (step 2's test as is), DIADA δ = 0, DIADA every row;
- `e3_known.py`'s families: plain G-test, MI and Cramér's V thresholds, Pearson / Spearman, correlation sketch,
  CORDS, AFD, PC-stable, Chow-Liu.

This runs on the host or in Docker; it needs causal-learn for PC-stable (`CAUSAL_LEARN_PATH`, see `e3_known.py`).

### Step 2 ablation: all column pairs against base-table pairs only

Configs `main` against `containment_key_all` (same joins), plus the FREYJA and WarpGate pairs. Compare links, step 2
seconds and the improvement.

### Step 2 ablation: sampling

```
sh resubmission/run.sh python /diada/resubmission/kitana.py build rows_all rows_1000 rows_5000 rows_20000 share_0.01 share_0.05 share_0.1 share_0.2 threshold_all sequential_all
sh resubmission/run.sh python /diada/resubmission/sampling.py kitana
python resubmission/tests_known.py run --methods DIADA "DIADA all rows" "DIADA 1000 rows" "DIADA 5000 rows" "DIADA 20000 rows" "DIADA 1% rows" "DIADA 10% rows" "DIADA threshold" "DIADA sequential uncapped"
```

The four arms:
- (i) every row;
- (ii) fixed samples, by rows and by share;
- (iii) the threshold (estimated MI ≥ δ, no test);
- (iv) dynamic: our sequential test (`main`: batches of 1,000 rows, doubling until each pair is decided, at most
  128,000; `sequential_all`: no cap). See issue 5.

Measures:
- links found;
- "false" links: on Kitana, links the every-row reference doesn't have; on bnlearn, links between truly independent
  columns;
- missed links;
- seconds;
- rows read.

### Step 3: which columns to send

The options are already run by R1-R3:
- `kitana.py serve/models` with every option;
- `bench.py eval`.

Report columns sent against utility per option. Not implemented: relations of 3 and one-hop serving (issue 6).

### R4 real data lakes

```
sh resubmission/run.sh python /diada/resubmission/real.py build nyc --lake /real/nyc --queries /real/itw_queries
sh resubmission/run.sh python /diada/resubmission/real.py eval  nyc                    # Part A: energy fire realestate trees
sh resubmission/run.sh python /diada/resubmission/real.py build cuk --lake /real/cuk --queries /real/itw_queries
sh resubmission/run.sh python /diada/resubmission/real.py eval  cuk                    # Part A: jobs arrest hospital
sh resubmission/run.sh python /diada/resubmission/real.py candidates nyc --want 10      # Part B: 10 random queries
sh resubmission/run.sh python /diada/resubmission/real.py candidates cuk --want 10      # (20 in all)
sh resubmission/run.sh python /diada/resubmission/real.py eval  nyc --part b --protocol splits
sh resubmission/run.sh python /diada/resubmission/real.py layout nyc [--part b]        # then run_all.sh on real_<query>
sh resubmission/run.sh python /diada/resubmission/real.py check nyc                    # Part B: does any method improve?
```

- Part A uses the Matryoshka paper's protocol (`evaluate_paper_protocol`) and our 5 splits (LightGBM + RF).
- Part B uses the splits. If `check` finds no query that any method improves, run `candidates` again with
  `--round 2` (new tables only), then eval, layout and check on the new queries.

Outputs: `results/resub/real/<lake>/`.

Then, for any experiment, `python resubmission/report.py` writes `results/resub/report.md` with every summary table.

## 5. Issues and decisions

1. **AugBench: settled, two settings.** (a) The published lakes, each system with its own discovery. On these
   multi-hop lakes DIADA serves only tables that join the query table directly: with base-table pairs, a column two
   joins away is never tested against the target. That is part of the result, not a bug. (b) The reconstructed
   single table (`<lake>_one`), where every system starts from the same table. `school` is only in (a).
2. **Systems on Kitana: settled, all 137 targets.** Each target is a leave-one-out query: its own table must leave
   the lake. Matryoshka excludes it at query time from one shared index. The other systems index a lake folder, so
   each target gets its own folder (`layout`) and its own LSH, COCOA and QCR indexes. This takes at most about one
   hour per target (each system's 6-minute budget plus the indexes), so up to about 5-6 days in all. Run it last.
3. **Real-lake scale is untested.** CUK has 11,801 tables. Two things may be slow:
   - Step 1 phase 2: tables without any key column compare their non-key columns with every other column. It never
     ran on Kitana, and on real lakes many tables have no unique column.
   - Step 2 re-reads joined tables when more than 400 are in use (`cache_tables`).
   Run NYC first and watch the log. If phase 2 dominates, decide whether to keep it.
4. **One build per real lake.** It drops the union of every Part A query's `exclude_tables` (each query's copy in the
   lake). So each query also loses the other queries' copies. These are 1 table per query, against 1,069 / 11,801.
5. **Dynamic sampling (iv) was still undefined.** I used our sequential test (growing batches until each pair is
   decided) as that arm. Confirm, or define another.
6. **Relations of 3 and one-hop serving are not implemented.** The graph has what one-hop needs, the links from
   other bases, but there is no serving option for it yet.
7. **Systems on the real lakes.** `real.py layout` makes AugBench-style lakes (symlinks to the whole lake), so
   `run_all.sh` runs every system. Indexing 11,801 tables per query will be very slow for LSH, COCOA and QCR: use
   the earlier ITW system outputs if they exist on the other machine. Copy them to
   `results/augbench/real_<query>/<system>.parquet`, keyed by the query key.
   **RMP is not here**: no code, no data, no protocol in this repo.
8. **The paper protocol and many columns.** `evaluate_paper_protocol` imputes with an iterative HistGB over every
   column. With "everything" or "whole" (hundreds to thousands of columns) it may take very long. The earlier ITW run
   capped the wide table at 300 columns. If it is too slow, use `--protocol splits` for those methods.
9. **Part B: settled, random search.** Tables are drawn at random. A table is kept when it has at least 1,000
   rows, a join column that at least 3 tables join, and a usable target (rules in `real.py`). Stop at 10 per lake
   (20 in all). Run DIADA and the systems on them, then `check`. If no method improves any query, search again with
   `--round 2` (new tables only).
10. **Timings.** Run everything in Docker on the one machine, one run at a time:
    - online DIADA time = `serve` + `select`, with the tables in memory (warm), reads reported separately;
    - offline time = steps 1-2 (`build.json`).
    The critical values of the test (about 60 s on Kitana) are part of step 2: computed once per build.
11. **Old code.** `src/diada` (LIMA) and the explorations remain. Remove them later, or keep them as legacy.
12. **FREYJA inside Docker** is untested: its model is a scikit-learn pickle and may need the same version. Fallback:
    run the FREYJA builds on the host (`PYTHONPATH=src python resubmission/kitana.py build freyja_key_base`, with
    `FREYJA_HOME` set).

## 6. Suggested order

1. Smoke test (section 3).
2. R3 `main`: build, serve, models (about 5 hours).
3. Step 2 tests (bnlearn).
4. Sampling builds and `sampling.py kitana`.
5. Step 1 ablation builds and models.
6. R1 / R2: systems, then `bench.py`.
7. R4: NYC, then CUK (see issue 3).
8. Systems on Kitana (all targets, issue 2).
9. `report.py`.
