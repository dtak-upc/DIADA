# Step 1-3 results on the Kitana lake

309 tables, 8,175 columns; 10 targets (test_targets in serve.py). Accuracy: error reduction over the query table alone
(1 - RMSE / RMSE of the query table), 5-fold, averaged over targets. Leak-free protocol (serve_clean, runs_clean.csv).

## Step 1: discovery

| Variant                  |   Prepare s |   Search s |   Comparisons (M) |   Joins chosen |   Tables per base (median) |
|:-------------------------|------------:|-----------:|------------------:|---------------:|---------------------------:|
| Containment, key columns |        75.0 |        3.2 |               2.4 |          30116 |                       93.0 |
| FREYJA, key columns      |       140.8 |        3.8 |               2.4 |          23226 |                       59.0 |
| WarpGate, key columns    |       115.5 |        0.4 |               2.4 |          67544 |                      266.0 |
| FREYJA, all pairs        |       140.8 |       53.2 |              33.0 |          33359 |                      113.0 |
| Containment, all pairs   |        73.6 |        5.3 |              33.0 |          67558 |                      230.0 |

## Step 2: G-test

| Variant                                    |   Pairs tested (M) |   Links (M) |   Test s |   Join + code + critical + merge s |   Total min |
|:-------------------------------------------|-------------------:|------------:|---------:|-----------------------------------:|------------:|
| Containment, key columns                   |              455.7 |        66.8 |    463.2 |                              184.3 |        10.8 |
| FREYJA, key columns                        |              648.3 |        60.0 |    509.3 |                              184.0 |        11.6 |
| WarpGate, key columns                      |            3,160.0 |       330.5 |  4,507.8 |                              537.0 |        84.1 |
| FREYJA, all pairs                          |            1,172.4 |       286.7 |  2,014.2 |                              322.1 |        38.9 |
| Containment, all pairs                     |            2,374.5 |       772.1 |  4,871.2 |                              526.9 |        90.0 |
| Containment, key columns, base-table pairs |               12.7 |         1.3 |     13.8 |                              193.4 |         3.5 |
| FREYJA, key columns, base-table pairs      |               13.2 |         0.9 |     10.4 |                              172.5 |         3.0 |
| WarpGate, key columns, base-table pairs    |               32.2 |         2.8 |     44.9 |                              554.7 |        10.0 |

## Step 3: accuracy (every direct link served)

| Variant                                      |   Columns sent |   Random forest % |   Gradient boosting % |   RF, 7 targets shared with Matryoshka % |   Boosting train s |
|:---------------------------------------------|---------------:|------------------:|----------------------:|-----------------------------------------:|-------------------:|
| Query table only                             |            0.0 |               0.0 |                   0.0 |                                      0.0 |                0.6 |
| Containment, key columns                     |        2,337.2 |              33.3 |                  59.7 |                                     28.6 |               40.1 |
| FREYJA, key columns                          |        1,790.8 |              29.5 |                  59.4 |                                     25.5 |               25.7 |
| WarpGate, key columns                        |        3,704.3 |              29.4 |                  60.3 |                                     25.7 |               61.7 |
| FREYJA, all pairs                            |        3,935.3 |              25.6 |                  58.6 |                                     19.7 |               79.1 |
| Containment, all pairs                       |        5,092.1 |              21.2 |                  58.9 |                                     14.7 |               96.1 |
| Containment, key columns, base-table pairs   |          873.5 |              36.4 |                  59.1 |                                     31.2 |               13.1 |
| FREYJA, key columns, base-table pairs        |          548.6 |              36.0 |                  58.6 |                                     31.1 |                7.0 |
| WarpGate, key columns, base-table pairs      |        1,402.3 |              33.1 |                  59.8 |                                     27.5 |               22.1 |
| Matryoshka (earlier run, random forest only) |          103.1 |             nan   |                 nan   |                                     34.3 |              nan   |

Per target, error reduction %:

**Random forest**

| table   |   Containment, key columns |   FREYJA, key columns |   WarpGate, key columns |   FREYJA, all pairs |   Containment, all pairs |   Containment, key columns, base-table pairs |   FREYJA, key columns, base-table pairs |   WarpGate, key columns, base-table pairs |
|:--------|---------------------------:|----------------------:|------------------------:|--------------------:|-------------------------:|---------------------------------------------:|----------------------------------------:|------------------------------------------:|
| t012    |                        7.1 |                   9.1 |                     6.7 |                 3.6 |                     11.6 |                                          6.1 |                                    14.6 |                                       8.0 |
| t089    |                       30.8 |                  32.7 |                    29.2 |                -2.3 |                     28.9 |                                         31.3 |                                    30.6 |                                      27.6 |
| t105    |                       10.6 |                  19.8 |                     7.2 |                 7.2 |                      4.3 |                                         17.3 |                                    25.0 |                                      17.0 |
| t133    |                       50.9 |                  25.3 |                    36.8 |                42.3 |                     45.7 |                                         55.7 |                                    49.2 |                                      54.3 |
| t143    |                       16.5 |                  16.8 |                    16.7 |                16.7 |                     16.4 |                                         17.5 |                                    16.7 |                                      16.7 |
| t149    |                       19.4 |                  17.4 |                    15.3 |                18.6 |                     12.5 |                                         27.5 |                                    34.6 |                                      26.0 |
| t154    |                       10.2 |                  12.2 |                     3.8 |               -10.3 |                    -25.5 |                                          1.6 |                                     1.1 |                                      -5.1 |
| t181    |                       65.0 |                  47.9 |                    58.5 |                56.6 |                     12.1 |                                         70.3 |                                    64.3 |                                      65.9 |
| t183    |                       51.5 |                  42.0 |                    49.7 |                55.0 |                     47.2 |                                         64.4 |                                    55.4 |                                      53.7 |
| t225    |                       71.0 |                  71.5 |                    69.8 |                68.3 |                     58.8 |                                         72.0 |                                    68.5 |                                      67.1 |

**Gradient boosting**

| table   |   Containment, key columns |   FREYJA, key columns |   WarpGate, key columns |   FREYJA, all pairs |   Containment, all pairs |   Containment, key columns, base-table pairs |   FREYJA, key columns, base-table pairs |   WarpGate, key columns, base-table pairs |
|:--------|---------------------------:|----------------------:|------------------------:|--------------------:|-------------------------:|---------------------------------------------:|----------------------------------------:|------------------------------------------:|
| t012    |                       52.7 |                  53.5 |                    52.7 |                47.9 |                     56.6 |                                         52.1 |                                    51.6 |                                      52.2 |
| t089    |                       61.2 |                  59.0 |                    60.8 |                58.1 |                     61.0 |                                         57.9 |                                    56.2 |                                      58.2 |
| t105    |                       46.6 |                  45.9 |                    45.7 |                42.4 |                     44.0 |                                         44.5 |                                    45.0 |                                      44.3 |
| t133    |                       68.8 |                  65.9 |                    71.8 |                68.0 |                     66.5 |                                         68.3 |                                    65.3 |                                      71.3 |
| t143    |                       10.7 |                  12.7 |                    12.5 |                13.5 |                     12.3 |                                         12.9 |                                    12.9 |                                      11.8 |
| t149    |                       76.3 |                  76.0 |                    75.7 |                75.3 |                     72.8 |                                         76.2 |                                    76.2 |                                      75.9 |
| t154    |                       41.2 |                  45.4 |                    46.4 |                45.5 |                     39.9 |                                         41.2 |                                    45.8 |                                      46.8 |
| t181    |                       77.5 |                  79.3 |                    77.9 |                75.6 |                     74.9 |                                         77.9 |                                    77.1 |                                      78.1 |
| t183    |                       76.9 |                  71.6 |                    74.3 |                73.2 |                     76.3 |                                         74.7 |                                    70.8 |                                      73.2 |
| t225    |                       85.0 |                  85.2 |                    85.5 |                86.7 |                     84.4 |                                         85.3 |                                    84.9 |                                      85.7 |

## Step 3: selection options (containment, key columns, base-table pairs)

select_features.py; copies of the target (|correlation| > 0.99) removed before every option.

| Option                                             |   Columns sent |   Random forest % |   Gradient boosting % |   RF, 7 targets shared with Matryoshka % |   RF, 3 targets with repeated keys % |   Boosting, 3 targets with repeated keys % |   Selection s per target |
|:---------------------------------------------------|---------------:|------------------:|----------------------:|-----------------------------------------:|-------------------------------------:|-------------------------------------------:|-------------------------:|
| Everything                                         |          873.5 |              36.4 |                  59.1 |                                     31.2 |                                 35.0 |                                       61.5 |                      0.0 |
| Top 20                                             |           20.0 |              38.2 |                  48.7 |                                     30.3 |                                 46.2 |                                       60.5 |                      0.2 |
| Top 50                                             |           50.0 |              46.3 |                  57.4 |                                     42.0 |                                 41.7 |                                       61.5 |                      0.2 |
| Elbow                                              |           69.3 |              48.4 |                  59.3 |                                     44.8 |                                 45.6 |                                       61.9 |                      0.2 |
| Coverage >= 50%                                    |          683.7 |              36.8 |                  59.0 |                                     31.1 |                                 34.1 |                                       61.5 |                      0.4 |
| Re-test on one row per key                         |          409.5 |              40.3 |                  59.0 |                                     34.7 |                                 38.0 |                                       62.0 |                      0.7 |
| Non-redundant (triples)                            |           60.1 |              45.4 |                  57.6 |                                     39.7 |                                 39.9 |                                       61.7 |                      8.3 |
| Coverage + non-redundant + elbow                   |           12.3 |              46.5 |                  57.3 |                                     41.3 |                                 48.0 |                                       61.1 |                      6.6 |
| Coverage + one row per key + non-redundant + elbow |            2.5 |              46.7 |                  55.5 |                                     42.0 |                                 48.7 |                                       55.0 |                      1.3 |

**Random forest**

| table   |   Everything |   Top 20 |   Top 50 |   Elbow |   Coverage >= 50% |   Re-test on one row per key |   Non-redundant (triples) |   Coverage + non-redundant + elbow |   Coverage + one row per key + non-redundant + elbow |
|:--------|-------------:|---------:|---------:|--------:|------------------:|-----------------------------:|--------------------------:|-----------------------------------:|-----------------------------------------------------:|
| t012    |          6.1 |     19.1 |     28.0 |    32.2 |               9.2 |                         15.3 |                      21.1 |                               21.1 |                                                 21.1 |
| t089    |         31.3 |     47.8 |     47.6 |    47.4 |              31.0 |                         38.2 |                      33.2 |                               44.9 |                                                 43.0 |
| t105    |         17.3 |     29.3 |     29.4 |    30.9 |              22.1 |                         28.0 |                      37.3 |                               33.7 |                                                 33.7 |
| t133    |         55.7 |     62.9 |     62.3 |    63.3 |              58.3 |                         59.5 |                      62.9 |                               62.9 |                                                 62.9 |
| t143    |         17.5 |      0.0 |     16.5 |    15.5 |              17.0 |                         17.0 |                      16.0 |                               14.1 |                                                 14.1 |
| t149    |         27.5 |     -2.9 |     60.7 |    67.3 |              29.6 |                         38.0 |                      62.6 |                               57.4 |                                                 57.4 |
| t154    |          1.6 |     13.2 |      0.6 |    13.2 |               1.1 |                          2.7 |                      11.2 |                               20.1 |                                                 26.8 |
| t181    |         70.3 |     74.5 |     74.0 |    72.8 |              69.6 |                         70.0 |                      68.6 |                               70.1 |                                                 70.1 |
| t183    |         64.4 |     60.2 |     66.9 |    65.3 |              60.4 |                         61.5 |                      65.4 |                               61.1 |                                                 61.1 |
| t225    |         72.0 |     77.6 |     76.9 |    76.3 |              70.1 |                         72.9 |                      75.3 |                               79.0 |                                                 76.5 |

**Gradient boosting**

| table   |   Everything |   Top 20 |   Top 50 |   Elbow |   Coverage >= 50% |   Re-test on one row per key |   Non-redundant (triples) |   Coverage + non-redundant + elbow |   Coverage + one row per key + non-redundant + elbow |
|:--------|-------------:|---------:|---------:|--------:|------------------:|-----------------------------:|--------------------------:|-----------------------------------:|-----------------------------------------------------:|
| t012    |         52.1 |     48.8 |     46.7 |    54.8 |              52.0 |                         50.8 |                      48.8 |                               48.8 |                                                 48.8 |
| t089    |         57.9 |     56.4 |     59.0 |    59.4 |              58.0 |                         59.6 |                      59.0 |                               58.0 |                                                 49.6 |
| t105    |         44.5 |     36.7 |     41.0 |    41.6 |              43.8 |                         44.6 |                      45.2 |                               41.3 |                                                 41.3 |
| t133    |         68.3 |     71.5 |     70.7 |    70.8 |              68.9 |                         69.0 |                      65.6 |                               65.6 |                                                 65.6 |
| t143    |         12.9 |      0.0 |      7.8 |     9.3 |              13.6 |                         12.6 |                      10.0 |                               13.2 |                                                 13.2 |
| t149    |         76.2 |     -0.0 |     73.1 |    76.1 |              75.8 |                         75.8 |                      71.7 |                               71.6 |                                                 71.6 |
| t154    |         41.2 |     41.4 |     41.1 |    41.4 |              41.3 |                         41.1 |                      41.3 |                               41.4 |                                                 33.4 |
| t181    |         77.9 |     78.0 |     77.7 |    77.6 |              77.9 |                         77.9 |                      76.3 |                               77.0 |                                                 77.0 |
| t183    |         74.7 |     70.2 |     72.4 |    76.5 |              73.5 |                         73.4 |                      72.8 |                               72.0 |                                                 72.0 |
| t225    |         85.3 |     83.8 |     84.5 |    84.9 |              85.1 |                         85.2 |                      84.8 |                               83.9 |                                                 82.1 |

## Notes

- First run (serve/, runs.csv) leaked the target through joins on hidden numeric columns or on a copy of the target table (t190 = t143); serve.py now excludes those joins.
- t105: its CITYWIDE total row (99.8% of the target's variance) is dropped in models.py.
- Matryoshka's runs used the same query tables and random forest, earlier (results/mk_runs.csv); its baseline RMSE differs slightly.