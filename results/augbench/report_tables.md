# Augmentation benchmark on the AutoFeat lakes

Seven of the eight AutoFeat lakes of the Matryoshka paper (covertype left out: its scoring was stopped), lakes ordered by size on disk. One system and one lake at a time, alone on the machine (Docker, 12 CPUs, 10.7 GB).

Marks: **†** run outside the timeout rule (DIADA timed out on school, so the rule skips it on bigger lakes; run anyway and reported apart). **‡** the system stopped at its own 300 s budget and returned its best table. **timeout** killed at 360 s. **skipped** timed out on a smaller lake (the rule). **error** the system crashed.

## Effectiveness: mean test accuracy of AutoFeat's four models (RF, LightGBM, extra trees, XGBoost)

|                                  |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |   mean (credit, steel, eyemove) | mean gain over base (lakes scored)   |
|:---------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|--------------------------------:|:-------------------------------------|
| Base (query table)               |    0.69  |   0.668 | 0.488     | 0.491         | 0.634    | 0.496    | 0.500       |                           0.615 | +0.000 (7)                           |
| ARDA                             |    0.665 |   0.695 | 0.515     | 0.591         | error    | 0.498    | 0.862       |                           0.625 | +0.082 (6)                           |
| AutoFeat                         |    0.665 |   0.632 | 0.510     | timeout       | skipped  | skipped  | skipped     |                           0.602 | -0.013 (3)                           |
| Kitana                           |    0.661 |   0.697 | 0.531     | 0.582         | 0.634    | 0.503    | 0.857       |                           0.63  | +0.071 (7)                           |
| METAM                            |    0.665 |   0.668 | 0.666‡    | skipped       | skipped  | skipped  | skipped     |                           0.666 | +0.051 (3)                           |
| QCR (0-1 target)                 |    0.666 |   0.68  | 0.526     | 0.530         | 0.970    | 0.502    | 0.778       |                           0.624 | +0.098 (7)                           |
| COCOA                            |    0.69  |   0.668 | 0.488     | 0.491         | 0.634    | 0.496    | 0.500       |                           0.615 | +0.000 (7)                           |
| Matryoshka                       |    0.667 |   0.688 | 0.526     | 0.529         | 0.960    | 0.509    | 0.862       |                           0.627 | +0.111 (7)                           |
| Matryoshka (category indicators) |    0.67  |   0.688 | 0.519     | 0.529         | 0.958    | 0.509    | 0.862       |                           0.626 | +0.110 (7)                           |
| DIADA C neighbours (FREYJA)      |    0.688 |   0.668 | 0.488     | 0.491         | timeout  | 0.496†   | 0.802†      |                           0.614 | +0.050 (6)                           |
| DIADA C component (FREYJA)       |    0.688 |   0.668 | 0.488     | 0.491         | timeout  | 0.496†   | 0.802†      |                           0.614 | +0.050 (6)                           |
| DIADA D neighbours (FREYJA)      |    0.688 |   0.665 | 0.498     | 0.505         | timeout  | 0.496†   | 0.802†      |                           0.617 | +0.053 (6)                           |
| DIADA D component (FREYJA)       |    0.688 |   0.661 | 0.591     | 0.496         | timeout  | 0.496†   | 0.802†      |                           0.647 | +0.067 (6)                           |
| DIADA E neighbours (FREYJA)      |    0.688 |   0.769 | 0.498     | 0.521         | timeout  | 0.496†   | 0.802†      |                           0.651 | +0.073 (6)                           |
| DIADA E component (FREYJA)       |    0.688 |   0.661 | 0.591     | 0.496         | timeout  | 0.496†   | 0.802†      |                           0.647 | +0.067 (6)                           |
| G-test neighbours (FREYJA)       |    0.69  |   0.661 | 0.488     | 0.491         | 0.970    | 0.496    | 0.802       |                           0.613 | +0.090 (7)                           |
| G-test component (FREYJA)        |    0.666 |   0.63  | 0.501     | 0.491         | 0.962    | 0.496    | 0.802       |                           0.599 | +0.083 (7)                           |

Best system per lake: credit COCOA (0.690), steel DIADA E neighbours (FREYJA) (0.769), eyemove METAM (0.666), bioresponse ARDA (0.591), school QCR (0-1 target) (0.970), jannis Matryoshka (0.509), miniboone Matryoshka (0.862).

## Columns added

|                                  |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |
|:---------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|
| Base (query table)               |        0 |       0 | 0         | 0             | 0        | 0        | 0           |
| ARDA                             |        1 |      28 | 8         | 2             | error    | 4        | 12          |
| AutoFeat                         |        6 |       3 | 10        | timeout       | skipped  | skipped  | skipped     |
| Kitana                           |        5 |      39 | 22        | 100           | 0        | 47       | 27          |
| METAM                            |        5 |       1 | 2‡        | skipped       | skipped  | skipped  | skipped     |
| QCR (0-1 target)                 |        6 |      20 | 20        | 20            | 20       | 20       | 20          |
| COCOA                            |        1 |       1 | 1         | 1             | 1        | 1        | 1           |
| Matryoshka                       |        4 |      22 | 15        | 75            | 12       | 31       | 8           |
| Matryoshka (category indicators) |       28 |      22 | 15        | 75            | 60       | 31       | 8           |
| DIADA C neighbours (FREYJA)      |        1 |       0 | 0         | 0             | timeout  | 0†       | 3†          |
| DIADA C component (FREYJA)       |        1 |       0 | 0         | 0             | timeout  | 0†       | 3†          |
| DIADA D neighbours (FREYJA)      |        1 |       7 | 1         | 17            | timeout  | 0†       | 3†          |
| DIADA D component (FREYJA)       |        1 |      25 | 10        | 95            | timeout  | 0†       | 3†          |
| DIADA E neighbours (FREYJA)      |        1 |       5 | 1         | 11            | timeout  | 0†       | 3†          |
| DIADA E component (FREYJA)       |        1 |      25 | 10        | 95            | timeout  | 0†       | 3†          |
| G-test neighbours (FREYJA)       |        2 |       3 | 1         | 11            | 324      | 2        | 8           |
| G-test component (FREYJA)        |        8 |       4 | 12        | 11            | 489      | 2        | 8           |

## Efficiency: online time (s), discovery + selection, joins included

DIADA and the G-test: FREYJA's queries + joins + labelling + composition (Numba's one-off compilation, about 8 s, not counted). LSH-based systems: wall time of the system's call (discovery + selection + its joins). Matryoshka: wall time of its run.

|                                  |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |
|:---------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|
| ARDA                             |      9.2 |    20.8 | 72.5      | 71.5          | error    | 94.1     | 104.8       |
| AutoFeat                         |     42.9 |   127.5 | 44.1      | timeout       | skipped  | skipped  | skipped     |
| Kitana                           |      3.6 |     7.9 | 12.6      | 23.1          | 4.3      | 127.4    | 109.6       |
| METAM                            |    162.9 |   231.3 | 300.7‡    | skipped       | skipped  | skipped  | skipped     |
| QCR (0-1 target)                 |      0.9 |     1.3 | 1.5       | 1.3           | 1.8      | 3.4      | 3.7         |
| COCOA                            |      1   |     1.2 | 1.2       | 1.1           | 1.1      | 2.1      | 2.3         |
| Matryoshka                       |     16.8 |    25.2 | 21.3      | 39.1          | 38.4     | 78.3     | 151.2       |
| Matryoshka (category indicators) |     20.6 |    23.9 | 22.6      | 38.4          | 89.8     | 78.6     | 152.9       |
| DIADA C neighbours (FREYJA)      |      1   |     2.5 | 0.8       | 3.5           | timeout  | 5.3†     | 8.2†        |
| DIADA C component (FREYJA)       |      1   |     2.5 | 0.8       | 3.5           | timeout  | 5.3†     | 8.2†        |
| DIADA D neighbours (FREYJA)      |      1.1 |     2.9 | 1.1       | 11.6          | timeout  | 7.4†     | 10.9†       |
| DIADA D component (FREYJA)       |      1.1 |     2.9 | 1.1       | 11.6          | timeout  | 7.4†     | 10.9†       |
| DIADA E neighbours (FREYJA)      |      1   |     2.7 | 0.9       | 5.9           | timeout  | 5.7†     | 9.0†        |
| DIADA E component (FREYJA)       |      1   |     2.7 | 0.9       | 5.9           | timeout  | 5.7†     | 9.0†        |
| G-test neighbours (FREYJA)       |      1.3 |     2.5 | 0.6       | 4.7           | 52.7     | 5.1      | 8.9         |
| G-test component (FREYJA)        |      1.3 |     2.5 | 0.6       | 4.7           | 52.7     | 5.1      | 8.9         |

## Efficiency: offline time (s), index / profiling

ARDA, AutoFeat, Kitana, METAM: the LSH Ensemble index (shared). QCR, COCOA, Matryoshka: their own index (PostgreSQL). DIADA and the G-test: FREYJA's profiling.

|                                  |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |
|:---------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|
| ARDA                             |      0.6 |     1.5 | 1.2       | 3.4           | error    | 10.6     | 13.8        |
| AutoFeat                         |      0.6 |     1.5 | 1.2       | timeout       | skipped  | skipped  | skipped     |
| Kitana                           |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| METAM                            |      0.6 |     1.5 | 1.2‡      | skipped       | skipped  | skipped  | skipped     |
| QCR (0-1 target)                 |      0.2 |     1   | 0.9       | 7.5           | 22.7     | 9.6      | 12.2        |
| COCOA                            |      1.2 |     5.9 | 11.1      | 110.7         | 60.4     | 0.3      | 0.3         |
| Matryoshka                       |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| Matryoshka (category indicators) |      7.4 |    18   | 15.5      | 189.3         | 212.2    | 420.5    | 569.0       |
| DIADA C neighbours (FREYJA)      |      0.4 |     0.6 | 0.4       | 3.6           | timeout  | 2.5†     | 3.4†        |
| DIADA C component (FREYJA)       |      0.4 |     0.6 | 0.4       | 3.6           | timeout  | 2.5†     | 3.4†        |
| DIADA D neighbours (FREYJA)      |      0.4 |     0.6 | 0.4       | 3.6           | timeout  | 2.5†     | 3.4†        |
| DIADA D component (FREYJA)       |      0.4 |     0.6 | 0.4       | 3.6           | timeout  | 2.5†     | 3.4†        |
| DIADA E neighbours (FREYJA)      |      0.4 |     0.6 | 0.4       | 3.6           | timeout  | 2.5†     | 3.4†        |
| DIADA E component (FREYJA)       |      0.4 |     0.6 | 0.4       | 3.6           | timeout  | 2.5†     | 3.4†        |
| G-test neighbours (FREYJA)       |      0.4 |     0.6 | 0.4       | 3.6           | 7.7      | 2.5      | 3.4         |
| G-test component (FREYJA)        |      0.4 |     0.6 | 0.4       | 3.6           | 7.7      | 2.5      | 3.4         |
