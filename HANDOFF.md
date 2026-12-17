# DIADA resubmission: handoff (state on 1 Dec 2026)

> **17 Dec 2026: superseded for the new framing (relate, compute information with the G-test, serve).** To run the
> resubmission's experiments, follow `resubmission/RUN_EXPERIMENTS.md`. The setup steps below (Docker images,
> network, database, volume) still apply.


This note lets a new machine, or a new Claude session, pick up the resubmission work. It covers what the paper now
claims, how to run every experiment, what has been found so far, and what is left.

## 1. Context

DIADA (PVLDB #1888) was rejected by three reviewers. The resubmission reframes it as **target-agnostic preparation of
lake data for unknown ML workloads**:

1. **Gather**: join each lake table with its best joinable tables into wide tables (no target involved).
2. **Compose**: DIADA builds a dependence graph on each wide table, once.
3. ~~Organize into materialized tables~~ **dropped on 30 Nov 2026**: the graph is the stored artifact.
4. **Serve**: when a model arrives with a target, send the columns the graph links to it.

The emphasis is data management and being target-agnostic: one composition serves every later target, while the
augmentation systems (ARDA, AutoFeat, Kitana, METAM, Matryoshka, QCR, COCOA) search again for every target.

Current defaults:
- DIADA setting **E**: 10 buckets, predicates {=, !=, <, >} on pairs of rows, patterns of at most 3 columns.
- Links kept at z > 4.
- Missing values filled at random before DIADA (see section 5).
- Serving rule **top-20** (the 20 strongest links); "direct links" and "1-hop" kept as alternatives.

Working preferences of the author:
- Commit only when asked, and never add Co-Authored-By/Claude lines.
- Ask before downloading anything.
- Run experiments one at a time, so timings are fair.
- Lead with the answer and use concrete numbers.

## 2. Layout and setup

Keep these exact paths: several scripts have them written in.

| Path | What | In git? |
|---|---|---|
| `C:\Projects\DIADA` | this repository (branch `jar-port-engine`) | yes |
| `C:\Projects\DIADA\data` | benchmarks, incl. `data/noise_un/*_un_noise.csv` (the 17 DIADA noisy tables) | no (ignored): copy |
| `C:\Projects\DIADA\results` | all results (4.4 GB) | partly: copy if needed |
| `C:\Projects\DIADA_external` | Dockerfiles, Matryoshka, FREYJA, AutoFeat code, Kitana data | no: copy |
| Docker volume `augdata` | AugBench lakes (`/aug/lakes`), prepared queries (`/aug/q`), LSH indexes (`/aug/lsh`) | export/import |
| Docker container `matryoshka-pg` | PostgreSQL holding QCR/COCOA/Matryoshka indexes (~67 GB here) | do not move: rebuilt by the runs |

Software needed:
- Git with Git Bash: the scripts are `sh`.
- Docker Desktop with plenty of memory. Here it had 10.7 GB and Matryoshka ran out of memory; its paper used up to
  16.7 GB, so give it 32 GB or more.
- Miniconda (Python 3.12, pandas, pyyaml), for the report scripts run outside Docker.

Docker pieces:
- **Images `augbench` and `freyja-runner`.**
  - Safest is to carry them over: `docker save augbench freyja-runner | gzip > images.tar.gz`, then
    `docker load < images.tar.gz`.
  - Or rebuild them from `C:\Projects\DIADA_external`:
    `docker build -f Dockerfile.augbench -t augbench .` and `docker build -f Dockerfile.freyja -t freyja-runner .`.
  - After rebuilding, check `docker run --rm augbench python -c "import numba, lightgbm"`, since DIADA's compiled
    LIMA needs numba.
- **Network and database:**
  ```
  docker network create mnet
  docker run -d --name matryoshka-pg --network mnet -e POSTGRES_PASSWORD=matryoshka -e POSTGRES_DB=matryoshka -p 5432:5432 postgres:16
  ```
  The scripts connect with `postgresql://postgres:matryoshka@matryoshka-pg:5432/matryoshka`.
- **Volume `augdata`:**
  - Export here:
    `docker run --rm -v augdata:/aug -v C:/tmp:/out augbench tar czf /out/augdata.tgz -C /aug .`
  - Import there: `docker volume create augdata`, then
    `docker run --rm -v augdata:/aug -v C:/tmp:/out augbench tar xzf /out/augdata.tgz -C /aug`.
- **After a reboot:** start Docker Desktop, then `docker start matryoshka-pg`.

Claude context: the author's Claude memory notes live in
`C:\Users\<user>\.claude\projects\C--Projects-DIADA\memory\`. Copy that folder to the same place on the new PC; it is
picked up when the repository is at the same path.

## 3. Experiments and how to run them

All Docker runs go through wrappers:
- `explorations/augbench/run.sh "<cmd>"`: the augbench image, with `/diada`, `/res = results/augbench` and `/aug`
  mounted.
- `explorations/kitana/run.sh aug|freyja "<cmd>"`: for the Kitana experiment.

The scripts' own docstrings give the details.

### E1: serving vs. augmentation systems, one table, no discovery (the 17 DIADA noisy tables)

- **Build the lakes:** `sh explorations/augbench/run.sh "python /diada/explorations/augbench/build_diada.py name:task ..."`
  builds the one-table lakes `diada_<name>`. Tasks come from `benchmarks.yaml`.
- **Run the systems and our evaluation:**
  - `sh explorations/augbench/run_diada_rest.sh ["diada_x diada_y"]` runs every system (via `run_all.sh`), records
    the index sizes, drops Matryoshka's index, then runs `explorations/organize_eval.py` on each lake.
  - `run_diada_followups.sh` holds the reruns we needed.
- **Report:** `python explorations/augbench/diada_tables_report.py` splits the results by task, adds MSE (via
  `test_target_var.py`) and built-once vs. per-target times. It writes
  `results/augbench/organize_eval/diada_by_task.{csv,txt}` and `diada_regression_mse.csv`.
- **Per-system timings and index sizes:** `results/augbench/<lake>/<system>.json` and `_index_sizes.txt`.

### E1 on the AugBench lakes (with joins)

- **Data:** `credit, steel, eyemove, jannis, miniboone, bioresponse` (true-join `_tj` versions), `school`, `covertype`.
- **Run:** `sh explorations/augbench/run_all.sh "<lakes>" "<steps>"` runs the systems; `organize_eval.py` scores
  ours. Our wide table uses the declared true joins (FREYJA on `school`).
- **Caveat:** our runs exclude discovery time. The systems got LSH Ensemble join paths, or their own retrieval.
  The plan is to give everyone the same join paths.

### E2: compose once, serve many (Kitana leave-one-out lake)

- **Data:** `C:\Projects\DIADA_external\kitana`.
  - 309 NYC open-data tables from `github.com/zachary62/Kitana-Experiment`; all join on `DBN`.
  - 256 regression queries.
  - The benchmark spec is `kitana_loo_benchmark.json`, from Matryoshka's `benchmarks/paper`.
- **Steps**, from `explorations/kitana`:
  1. `sh run.sh aug "python /diada/explorations/kitana/prepare.py"`: per-key aggregated tables (`agg/`) and
     `meta.json`.
  2. `sh run.sh freyja "python /diada/explorations/kitana/freyja_rank.py"`: Freyja scores for every table pair.
  3. `sh run.sh aug "python /diada/explorations/kitana/e2.py <n_queries> <tag>"`.
     - Gathers with two join-quality variants: Freyja score, or key containment.
     - Uses two criteria: 1 = a wide table per table; 2 = greedy, each table visited once (about 30 wide tables
       for the lake).
     - Stops joining at the elbow of the quality curve, with at most 300 columns.
     - Runs DIADA, then serves direct links, 1-hop and top-20.
     - Scores with Matryoshka's paper protocol (`evaluate_paper_protocol`): improvement =
       (base RMSE - augmented RMSE) / base RMSE.
  4. `sh run.sh aug "python /diada/explorations/kitana/mk_loo.py <n> <jobs> [queries]"`: Matryoshka with the paper's
     settings. It builds one index and excludes each query's own table.
- **Results:** `C:\Projects\DIADA_external\kitana\results\`.
  - `e2_runs_v1.csv`: the first pilot, without filling missing values.
  - `e2_runs_v2.csv`: the current setup.
  - `mk_runs.csv`, `mk_index.json`.

### E3 and E4: not run yet (design agreed)

- **E3, dependency detection:**
  1. bnlearn networks against the known structure (`compare_bnlearn.py`, `ground_truth_bnlearn.py`,
     `scaling_bnlearn.py` already exist). Still to add: an MI baseline with a permutation test, and correlation
     sketches.
  2. A planted-dependency generator: linear, monotone, x^2, periodic, step, categorical, numeric-categorical,
     heteroscedastic, XOR. Each at increasing strength, 50 seeds, detection curves, against G-test, Pearson,
     Spearman, MI and distance correlation, for DIADA settings C/D/E.
  3. False links as k independent columns (10 to 500) and rows (1k to 1M) are added: false links per 1,000 pairs
     and the table-wide error rate.
- **E4, ablations:** one factor at a time around the defaults:
  - sampling domain: single rows (the G-test family) vs. pairs of rows;
  - predicates: C / E / D;
  - lattice cap: 2 / 3 / 4;
  - buckets;
  - z threshold;
  - sampling budget;
  - missing values: as a value vs. filled;
  - serving rule and k.
  
  Scored on E3's correctness measures plus serving utility: the 17 DIADA tables and about 50 Kitana queries.
  Earlier pieces exist (`compose_once_predicates.py`, `results/augbench/ablation_levels.md`), but they used the old
  target-aware evaluation, so they need a rerun.

## 4. Results so far (all on the laptop: rerun on one machine before reporting times)

**E1, 17 DIADA noisy tables** (`results/augbench/organize_eval/diada_by_task.txt`):

- **Classification (10 tables):**
  - Direct links: +0.002 vs. the whole table, with 25 columns and 0 injected noise. Within 0.005 of the whole
    table on 9 of 10.
  - Systems: Kitana -0.003 (sends about 46 noise columns), ARDA -0.017, AutoFeat -0.026, QCR -0.043.
- **Regression (7 tables):** 1-hop beats the whole table's MSE on 7 of 7 (mean ratio 0.91). Direct links miss on
  diamonds and pol (MSE 3-6x).
- **Times:** ours about 9-11 s once, including about 7 s of one-off Numba compilation per process. Systems 2-290 s
  per target.
- **Systems that cannot run everywhere:**
  - Matryoshka skips tables over 100 columns, drops near-unique columns (dry_beans: nothing left), and ran out of
    memory on default_payment.
  - METAM ran out of memory on jannis and miniboone.
  - ARDA timed out on superconductivity.
  - COCOA only returns `rank_target`, which leaks the target, so we exclude it.

**E2 pilot, 10 Kitana queries** (`e2_runs_v2.csv`, `mk_runs.csv`):

- **Our top-20 serving** wins on 8-9 of 10 queries with a mean gain of +21% to +28%, depending on the configuration.
- **Matryoshka** wins on 9 of 10 with a mean of +25.7%.
- **Each side wins different queries:**
  - we win clearly on t149 and t181;
  - Matryoshka wins on t154 and t089.
- **Criterion 2 (one composition for many targets)** is as good as one wide table per query.
- **Cost:** criterion 2 prepares the whole lake in about 2 minutes. Matryoshka took 27 minutes for 10 queries (a
  309 s index build, then 13-740 s per query).

## 5. Fixes made along the way (uncommitted)

- **`explorations/augbench/run_baselines.py`:**
  - AutoFeat now gets `multiclass` when there are more than 2 classes.
  - The skip-after-timeout rule no longer applies across `diada_*` lakes.
  - Patches for AutoFeat join paths and Ridge, Matryoshka's memory tier and key, and stale QCR/COCOA indexes.
- **`explorations/augbench/metam_all_paths.py`:**
  - `R2Oracle` for regression.
  - `MacroF1Oracle` for more than 2 classes (METAM's own oracle assumes 2 classes).
- **`explorations/organize_eval.py`:**
  - uses the benchmark's declared task (pol is regression);
  - `SYS_HELPERS` excludes COCOA's leaking column.
- **`explorations/kitana/e2.py`:** missing values are filled at random before DIADA (`fill_missing`). Without it,
  columns of a joined table missing the same schools all linked to each other (about 90% dense graphs).
- **`explorations/kitana/mk_loo.py`:** renames the target while Matryoshka runs, because Matryoshka crashes on a
  target name containing "/".

## 6. Next steps

1. **E2 at full size:**
   - all 256 Kitana queries, criterion 2, containment and Freyja;
   - then ARDA, AutoFeat, Kitana and QCR on the same queries, so everything is compared on the same machine.
2. **Equal starting point for the AugBench E1 runs:** build our wide table from the same LSH join paths the systems
   get, and count the discovery time.
3. **E3 and E4,** as designed in section 3.
4. **Text-only points from the reviews:**
   - the sampling domain is pairs of rows (R3 W7);
   - the list of parameters (R3 W5);
   - Equation 2 vs. dropping one predicate at a time (R3 W3);
   - softening the "multivariate" and "all links significant" claims;
   - related work: Nargesian et al. SIGMOD 2020; Papenbrock & Naumann EDBT 2017.
