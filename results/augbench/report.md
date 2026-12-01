# Augmentation benchmark on the AutoFeat lakes

Seven of the eight AutoFeat lakes of the Matryoshka paper (covertype left out: its scoring was stopped), lakes ordered by size on disk. One system and one lake at a time, alone on the machine (Docker, 12 CPUs, 10.7 GB).

Marks: **†** run outside the timeout rule (a system that timed out on a smaller lake, run anyway and reported apart). **‡** the system stopped at its own 300 s budget and returned its best table. **timeout** killed at 360 s. **skipped** timed out on a smaller lake (the rule). **error** the system crashed.

## Effectiveness: mean test accuracy of AutoFeat's four models (RF, LightGBM, extra trees, XGBoost)

|                                                |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |   mean (credit, steel, eyemove) | mean gain over base (lakes scored)   |
|:-----------------------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|--------------------------------:|:-------------------------------------|
| Base (query table)                             |    0.69  |   0.668 | 0.488     | 0.491         | 0.634    | 0.496    | 0.500       |                           0.615 | +0.000 (7)                           |
| ARDA                                           |    0.665 |   0.695 | 0.515     | 0.591         | 0.987‡   | 0.498    | 0.862       |                           0.625 | +0.121 (7)                           |
| AutoFeat                                       |    0.665 |   0.632 | 0.510     | timeout       | skipped  | skipped  | skipped     |                           0.602 | -0.013 (3)                           |
| Kitana                                         |    0.661 |   0.697 | 0.531     | 0.582         | 0.768    | 0.503    | 0.857       |                           0.63  | +0.091 (7)                           |
| METAM                                          |    0.665 |   0.668 | 0.666‡    | skipped       | skipped  | skipped  | skipped     |                           0.666 | +0.051 (3)                           |
| QCR (0-1 target)                               |    0.666 |   0.68  | 0.526     | 0.530         | 0.970    | 0.502    | 0.778       |                           0.624 | +0.098 (7)                           |
| COCOA                                          |    0.69  |   0.668 | 0.488     | 0.491         | 0.634    | 0.496    | 0.500       |                           0.615 | +0.000 (7)                           |
| Matryoshka                                     |    0.667 |   0.688 | 0.526     | 0.529         | 0.960    | 0.509    | 0.862       |                           0.627 | +0.111 (7)                           |
| Matryoshka (category indicators)               |    0.67  |   0.688 | 0.519     | 0.529         | 0.958    | 0.509    | 0.862       |                           0.626 | +0.110 (7)                           |
| DIADA C neighbours (FREYJA)                    |    0.688 |   0.668 | 0.488     | 0.491         | 0.973    | 0.496    | 0.802       |                           0.614 | +0.091 (7)                           |
| DIADA C component (FREYJA)                     |    0.688 |   0.668 | 0.488     | 0.491         | 0.963    | 0.496    | 0.802       |                           0.614 | +0.090 (7)                           |
| DIADA D neighbours (FREYJA)                    |    0.688 |   0.665 | 0.498     | 0.591         | 0.968    | 0.496    | 0.802       |                           0.617 | +0.106 (7)                           |
| DIADA D component (FREYJA)                     |    0.688 |   0.661 | 0.591     | 0.570         | 0.963    | 0.496    | 0.802       |                           0.647 | +0.115 (7)                           |
| DIADA E neighbours (FREYJA)                    |    0.688 |   0.769 | 0.498     | 0.486         | 0.968    | 0.496    | 0.802       |                           0.651 | +0.106 (7)                           |
| DIADA E component (FREYJA)                     |    0.688 |   0.661 | 0.591     | 0.570         | 0.963    | 0.496    | 0.802       |                           0.647 | +0.115 (7)                           |
| G-test neighbours (FREYJA)                     |    0.69  |   0.661 | 0.488     | 0.616         | 0.970    | 0.496    | 0.802       |                           0.613 | +0.108 (7)                           |
| G-test component (FREYJA)                      |    0.666 |   0.63  | 0.501     | 0.668         | 0.962    | 0.496    | 0.802       |                           0.599 | +0.109 (7)                           |
| DIADA C neighbours (FREYJA guided)             |    0.688 |   0.857 | 0.488     | 0.711         | 0.968    | 0.770    | 0.922       |                           0.677 | +0.205 (7)                           |
| DIADA C component (FREYJA guided)              |    0.745 |   0.825 | 0.488     | 0.787         | 0.960    | 0.801    | 0.934       |                           0.686 | +0.225 (7)                           |
| DIADA D neighbours (FREYJA guided)             |    0.688 |   0.809 | 0.614     | 0.788         | 0.970    | 0.801    | 0.933       |                           0.704 | +0.234 (7)                           |
| DIADA D component (FREYJA guided)              |    0.745 |   0.81  | 0.605     | 0.785         | 0.960    | 0.804    | 0.935       |                           0.72  | +0.240 (7)                           |
| DIADA E neighbours (FREYJA guided)             |    0.688 |   0.814 | 0.608     | 0.795         | 0.970    | 0.801    | 0.933       |                           0.703 | +0.235 (7)                           |
| DIADA E component (FREYJA guided)              |    0.745 |   0.81  | 0.605     | 0.785         | 0.960    | 0.804    | 0.934       |                           0.72  | +0.240 (7)                           |
| G-test neighbours (FREYJA guided)              |    0.736 |   0.825 | 0.602     | 0.786         | 0.965    | 0.804    | 0.934       |                           0.721 | +0.241 (7)                           |
| G-test component (FREYJA guided)               |    0.745 |   0.825 | 0.605     | 0.791         | 0.960    | 0.804    | 0.934       |                           0.725 | +0.243 (7)                           |
| DIADA C neighbours (LSH guided)                |    0.688 |   0.857 | 0.488     | 0.702         | 0.971    | 0.770    | 0.922       |                           0.677 | +0.205 (7)                           |
| DIADA C component (LSH guided)                 |    0.745 |   0.825 | 0.488     | 0.791         | 0.961    | 0.801    | 0.934       |                           0.686 | +0.226 (7)                           |
| DIADA D neighbours (LSH guided)                |    0.688 |   0.809 | 0.614     | 0.785         | 0.970    | 0.801    | 0.933       |                           0.704 | +0.234 (7)                           |
| DIADA D component (LSH guided)                 |    0.745 |   0.81  | 0.605     | 0.777         | 0.961    | 0.804    | 0.935       |                           0.72  | +0.239 (7)                           |
| DIADA E neighbours (LSH guided)                |    0.688 |   0.814 | 0.608     | 0.786         | 0.970    | 0.801    | 0.933       |                           0.703 | +0.233 (7)                           |
| DIADA E component (LSH guided)                 |    0.745 |   0.81  | 0.605     | 0.777         | 0.961    | 0.804    | 0.934       |                           0.72  | +0.239 (7)                           |
| G-test neighbours (LSH guided)                 |    0.736 |   0.825 | 0.602     | 0.783         | 0.965    | 0.804    | 0.934       |                           0.721 | +0.240 (7)                           |
| G-test component (LSH guided)                  |    0.745 |   0.825 | 0.605     | 0.791         | 0.958    | 0.804    | 0.934       |                           0.725 | +0.242 (7)                           |
| DIADA C neighbours (Matryoshka overlap guided) |    0.668 |   0.857 | 0.488     | 0.702         | 0.989    | 0.770    | 0.922       |                           0.671 | +0.204 (7)                           |
| DIADA C component (Matryoshka overlap guided)  |    0.668 |   0.825 | 0.488     | 0.782         | 0.975    | 0.801    | 0.934       |                           0.66  | +0.215 (7)                           |
| DIADA D neighbours (Matryoshka overlap guided) |    0.668 |   0.809 | 0.614     | 0.785         | 0.989    | 0.801    | 0.933       |                           0.697 | +0.233 (7)                           |
| DIADA D component (Matryoshka overlap guided)  |    0.668 |   0.81  | 0.605     | 0.778         | 0.975    | 0.804    | 0.935       |                           0.694 | +0.230 (7)                           |
| DIADA E neighbours (Matryoshka overlap guided) |    0.668 |   0.814 | 0.608     | 0.778         | 0.989    | 0.801    | 0.933       |                           0.697 | +0.232 (7)                           |
| DIADA E component (Matryoshka overlap guided)  |    0.668 |   0.81  | 0.605     | 0.778         | 0.975    | 0.804    | 0.934       |                           0.694 | +0.229 (7)                           |
| G-test neighbours (Matryoshka overlap guided)  |    0.728 |   0.825 | 0.602     | 0.776         | 0.981    | 0.804    | 0.934       |                           0.718 | +0.240 (7)                           |
| G-test component (Matryoshka overlap guided)   |    0.704 |   0.825 | 0.605     | 0.785         | 0.975    | 0.804    | 0.934       |                           0.711 | +0.238 (7)                           |

Best system per lake (only if it beats the base): credit DIADA C component (FREYJA guided) (0.745); steel DIADA C neighbours (FREYJA guided) (0.857); eyemove METAM (0.666); bioresponse DIADA E neighbours (FREYJA guided) (0.795); school DIADA C neighbours (Matryoshka overlap guided) (0.989); jannis DIADA D component (FREYJA guided) (0.804); miniboone DIADA D component (FREYJA guided) (0.935). The mean gain column averages over each system's scored lakes (their number in brackets), so it is not comparable between systems with different counts; the credit-steel-eyemove mean is.

## Columns added

|                                                |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |
|:-----------------------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|
| Base (query table)                             |        0 |       0 | 0         | 0             | 0        | 0        | 0           |
| ARDA                                           |        1 |      28 | 8         | 2             | 36‡      | 4        | 12          |
| AutoFeat                                       |        6 |       3 | 10        | timeout       | skipped  | skipped  | skipped     |
| Kitana                                         |        5 |      39 | 22        | 100           | 100      | 47       | 27          |
| METAM                                          |        5 |       1 | 2‡        | skipped       | skipped  | skipped  | skipped     |
| QCR (0-1 target)                               |        6 |      20 | 20        | 20            | 20       | 20       | 20          |
| COCOA                                          |        1 |       1 | 1         | 1             | 1        | 1        | 1           |
| Matryoshka                                     |        4 |      22 | 15        | 75            | 12       | 31       | 8           |
| Matryoshka (category indicators)               |       28 |      22 | 15        | 75            | 60       | 31       | 8           |
| DIADA C neighbours (FREYJA)                    |        1 |       0 | 0         | 0             | 256      | 0        | 3           |
| DIADA C component (FREYJA)                     |        1 |       0 | 0         | 0             | 491      | 0        | 3           |
| DIADA D neighbours (FREYJA)                    |        1 |       7 | 1         | 20            | 260      | 0        | 3           |
| DIADA D component (FREYJA)                     |        1 |      25 | 10        | 113           | 491      | 0        | 3           |
| DIADA E neighbours (FREYJA)                    |        1 |       5 | 1         | 13            | 260      | 0        | 3           |
| DIADA E component (FREYJA)                     |        1 |      25 | 10        | 113           | 491      | 0        | 3           |
| G-test neighbours (FREYJA)                     |        2 |       3 | 1         | 18            | 324      | 2        | 8           |
| G-test component (FREYJA)                      |        8 |       4 | 12        | 26            | 489      | 2        | 8           |
| DIADA C neighbours (FREYJA guided)             |        4 |      18 | 0         | 5             | 277      | 11       | 38          |
| DIADA C component (FREYJA guided)              |       17 |      31 | 0         | 215           | 541      | 25       | 47          |
| DIADA D neighbours (FREYJA guided)             |        4 |      31 | 7         | 191           | 281      | 25       | 45          |
| DIADA D component (FREYJA guided)              |       17 |      37 | 11        | 233           | 541      | 26       | 49          |
| DIADA E neighbours (FREYJA guided)             |        4 |      30 | 6         | 166           | 281      | 24       | 45          |
| DIADA E component (FREYJA guided)              |       17 |      37 | 11        | 233           | 541      | 26       | 47          |
| G-test neighbours (FREYJA guided)              |        5 |      29 | 8         | 104           | 353      | 26       | 47          |
| G-test component (FREYJA guided)               |       17 |      31 | 11        | 214           | 541      | 26       | 47          |
| DIADA C neighbours (LSH guided)                |        4 |      18 | 0         | 6             | 232      | 11       | 38          |
| DIADA C component (LSH guided)                 |       17 |      31 | 0         | 224           | 494      | 25       | 47          |
| DIADA D neighbours (LSH guided)                |        4 |      31 | 7         | 201           | 235      | 25       | 45          |
| DIADA D component (LSH guided)                 |       17 |      37 | 11        | 243           | 494      | 26       | 49          |
| DIADA E neighbours (LSH guided)                |        4 |      30 | 6         | 179           | 235      | 24       | 45          |
| DIADA E component (LSH guided)                 |       17 |      37 | 11        | 243           | 494      | 26       | 47          |
| G-test neighbours (LSH guided)                 |        5 |      29 | 8         | 112           | 345      | 26       | 47          |
| G-test component (LSH guided)                  |       17 |      31 | 11        | 223           | 495      | 26       | 47          |
| DIADA C neighbours (Matryoshka overlap guided) |        2 |      18 | 0         | 6             | 69       | 11       | 38          |
| DIADA C component (Matryoshka overlap guided)  |        2 |      31 | 0         | 213           | 168      | 25       | 47          |
| DIADA D neighbours (Matryoshka overlap guided) |        2 |      31 | 7         | 190           | 70       | 25       | 45          |
| DIADA D component (Matryoshka overlap guided)  |        2 |      37 | 11        | 233           | 168      | 26       | 49          |
| DIADA E neighbours (Matryoshka overlap guided) |        2 |      30 | 6         | 168           | 70       | 24       | 45          |
| DIADA E component (Matryoshka overlap guided)  |        2 |      37 | 11        | 233           | 168      | 26       | 47          |
| G-test neighbours (Matryoshka overlap guided)  |        4 |      29 | 8         | 97            | 90       | 26       | 47          |
| G-test component (Matryoshka overlap guided)   |        7 |      31 | 11        | 213           | 168      | 26       | 47          |

## Efficiency: online time (s), discovery + selection, joins included

DIADA and the G-test: FREYJA's queries + joins + labelling + composition (Numba's one-off compilation, about 8 s, not counted). LSH-based systems: wall time of the system's call (discovery + selection + its joins). Matryoshka: wall time of its run.

|                                                |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |
|:-----------------------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|
| ARDA                                           |      9.2 |    20.8 | 72.5      | 71.5          | 354.7‡   | 94.1     | 104.8       |
| AutoFeat                                       |     42.9 |   127.5 | 44.1      | timeout       | skipped  | skipped  | skipped     |
| Kitana                                         |      3.6 |     7.9 | 12.6      | 23.1          | 39.6     | 127.4    | 109.6       |
| METAM                                          |    162.9 |   231.3 | 300.7‡    | skipped       | skipped  | skipped  | skipped     |
| QCR (0-1 target)                               |      0.9 |     1.3 | 1.5       | 1.3           | 1.8      | 3.4      | 3.7         |
| COCOA                                          |      1   |     1.2 | 1.2       | 1.1           | 1.1      | 2.1      | 2.3         |
| Matryoshka                                     |     16.8 |    25.2 | 21.3      | 39.1          | 38.4     | 78.3     | 151.2       |
| Matryoshka (category indicators)               |     20.6 |    23.9 | 22.6      | 38.4          | 89.8     | 78.6     | 152.9       |
| DIADA C neighbours (FREYJA)                    |      0.9 |     3.1 | 1.3       | 3.1           | 43.3     | 4.3      | 7.0         |
| DIADA C component (FREYJA)                     |      0.9 |     3.1 | 1.3       | 3.1           | 43.3     | 4.3      | 7.0         |
| DIADA D neighbours (FREYJA)                    |      1   |     3.1 | 1.5       | 5.6           | 204.5    | 4.4      | 7.1         |
| DIADA D component (FREYJA)                     |      1   |     3.1 | 1.5       | 5.6           | 204.5    | 4.4      | 7.1         |
| DIADA E neighbours (FREYJA)                    |      1   |     3.1 | 1.3       | 3.4           | 98.2     | 4.1      | 7.1         |
| DIADA E component (FREYJA)                     |      1   |     3.1 | 1.3       | 3.4           | 98.2     | 4.1      | 7.1         |
| G-test neighbours (FREYJA)                     |      1.5 |     3.4 | 1.6       | 4.9           | 43.8     | 4.4      | 7.4         |
| G-test component (FREYJA)                      |      1.5 |     3.4 | 1.6       | 4.9           | 43.8     | 4.4      | 7.4         |
| DIADA C neighbours (FREYJA guided)             |      1.4 |     3.4 | 1.8       | 22.5          | 71.1     | 15.1     | 23.2        |
| DIADA C component (FREYJA guided)              |      1.4 |     3.4 | 1.8       | 22.5          | 71.1     | 15.1     | 23.2        |
| DIADA D neighbours (FREYJA guided)             |      1.6 |     3.6 | 1.9       | 54.6          | 289.7    | 15.7     | 24.7        |
| DIADA D component (FREYJA guided)              |      1.6 |     3.6 | 1.9       | 54.6          | 289.7    | 15.7     | 24.7        |
| DIADA E neighbours (FREYJA guided)             |      1.4 |     3.6 | 1.8       | 33.0          | 140.6    | 15.3     | 24.1        |
| DIADA E component (FREYJA guided)              |      1.4 |     3.6 | 1.8       | 33.0          | 140.6    | 15.3     | 24.1        |
| G-test neighbours (FREYJA guided)              |      1.3 |     3.4 | 1.8       | 28.2          | 67.9     | 15.4     | 24.8        |
| G-test component (FREYJA guided)               |      1.3 |     3.4 | 1.8       | 28.2          | 67.9     | 15.4     | 24.8        |
| DIADA C neighbours (LSH guided)                |      1.1 |     2.4 | 1.7       | 27.8          | 44.9     | 14.3     | 33.8        |
| DIADA C component (LSH guided)                 |      1.1 |     2.4 | 1.7       | 27.8          | 44.9     | 14.3     | 33.8        |
| DIADA D neighbours (LSH guided)                |      1   |     2.8 | 1.8       | 74.4          | 286.3    | 15.5     | 34.4        |
| DIADA D component (LSH guided)                 |      1   |     2.8 | 1.8       | 74.4          | 286.3    | 15.5     | 34.4        |
| DIADA E neighbours (LSH guided)                |      1.1 |     2.5 | 1.7       | 40.2          | 134.1    | 15.3     | 34.7        |
| DIADA E component (LSH guided)                 |      1.1 |     2.5 | 1.7       | 40.2          | 134.1    | 15.3     | 34.7        |
| G-test neighbours (LSH guided)                 |      1   |     2.3 | 1.6       | 35.0          | 48.7     | 15.5     | 34.7        |
| G-test component (LSH guided)                  |      1   |     2.3 | 1.6       | 35.0          | 48.7     | 15.5     | 34.7        |
| DIADA C neighbours (Matryoshka overlap guided) |      1   |     4.9 | 3.3       | 74.8          | 25.6     | 57.1     | 172.3       |
| DIADA C component (Matryoshka overlap guided)  |      1   |     4.9 | 3.3       | 74.8          | 25.6     | 57.1     | 172.3       |
| DIADA D neighbours (Matryoshka overlap guided) |      1   |     5.5 | 3.4       | 115.9         | 30.8     | 57.1     | 173.5       |
| DIADA D component (Matryoshka overlap guided)  |      1   |     5.5 | 3.4       | 115.9         | 30.8     | 57.1     | 173.5       |
| DIADA E neighbours (Matryoshka overlap guided) |      0.9 |     5.3 | 3.1       | 86.4          | 26.9     | 57.4     | 173.5       |
| DIADA E component (Matryoshka overlap guided)  |      0.9 |     5.3 | 3.1       | 86.4          | 26.9     | 57.4     | 173.5       |
| G-test neighbours (Matryoshka overlap guided)  |      0.9 |     5.1 | 3.0       | 83.9          | 26.5     | 57.2     | 173.6       |
| G-test component (Matryoshka overlap guided)   |      0.9 |     5.1 | 3.0       | 83.9          | 26.5     | 57.2     | 173.6       |

## Efficiency: offline time (s), index / profiling

ARDA, AutoFeat, Kitana, METAM: the LSH Ensemble index (shared). QCR, COCOA, Matryoshka: their own index (PostgreSQL). DIADA and the G-test: FREYJA's profiling.

|                                                |   credit |   steel | eyemove   | bioresponse   | school   | jannis   | miniboone   |
|:-----------------------------------------------|---------:|--------:|:----------|:--------------|:---------|:---------|:------------|
| ARDA                                           |      0.6 |     1.5 | 1.2       | 3.4           | 3.0‡     | 10.6     | 13.8        |
| AutoFeat                                       |      0.6 |     1.5 | 1.2       | timeout       | skipped  | skipped  | skipped     |
| Kitana                                         |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| METAM                                          |      0.6 |     1.5 | 1.2‡      | skipped       | skipped  | skipped  | skipped     |
| QCR (0-1 target)                               |      0.2 |     1   | 0.9       | 7.5           | 22.7     | 9.6      | 12.2        |
| COCOA                                          |      1.2 |     5.9 | 11.1      | 110.7         | 60.4     | 0.3      | 0.3         |
| Matryoshka                                     |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| Matryoshka (category indicators)               |      7.4 |    18   | 15.5      | 189.3         | 212.2    | 420.5    | 569.0       |
| DIADA C neighbours (FREYJA)                    |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA C component (FREYJA)                     |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA D neighbours (FREYJA)                    |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA D component (FREYJA)                     |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA E neighbours (FREYJA)                    |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA E component (FREYJA)                     |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| G-test neighbours (FREYJA)                     |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| G-test component (FREYJA)                      |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA C neighbours (FREYJA guided)             |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA C component (FREYJA guided)              |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA D neighbours (FREYJA guided)             |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA D component (FREYJA guided)              |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA E neighbours (FREYJA guided)             |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA E component (FREYJA guided)              |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| G-test neighbours (FREYJA guided)              |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| G-test component (FREYJA guided)               |      0.3 |     0.5 | 0.3       | 2.9           | 5.8      | 2.1      | 2.9         |
| DIADA C neighbours (LSH guided)                |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| DIADA C component (LSH guided)                 |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| DIADA D neighbours (LSH guided)                |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| DIADA D component (LSH guided)                 |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| DIADA E neighbours (LSH guided)                |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| DIADA E component (LSH guided)                 |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| G-test neighbours (LSH guided)                 |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| G-test component (LSH guided)                  |      0.6 |     1.5 | 1.2       | 3.4           | 3.0      | 10.6     | 13.8        |
| DIADA C neighbours (Matryoshka overlap guided) |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| DIADA C component (Matryoshka overlap guided)  |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| DIADA D neighbours (Matryoshka overlap guided) |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| DIADA D component (Matryoshka overlap guided)  |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| DIADA E neighbours (Matryoshka overlap guided) |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| DIADA E component (Matryoshka overlap guided)  |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| G-test neighbours (Matryoshka overlap guided)  |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |
| G-test component (Matryoshka overlap guided)   |      6.4 |    18.6 | 15.7      | 197.9         | 104.9    | 423.7    | 521.7       |

## Every system given the correct joins (true-join lakes)

Each synthetic lake rebuilt so that every table is re-keyed to the query key through its correct join path and every other key column dropped (build_tj.py; the idea of Kitana's multi-hop mode): the only join left is the correct one. Every system runs unchanged, its own discovery and selection included; DIADA and the G-test join every table on the key (no discovery). The timeout rule applies within these lakes. School is real (no known joins) and covertype is left out.

### Summary

| system                           |   avg. improvement (÷ 6 lakes) |   avg. over lakes run |   lakes run |   timeouts |   skipped |   median online s |
|:---------------------------------|-------------------------------:|----------------------:|------------:|-----------:|----------:|------------------:|
| DIADA E component (true joins)   |                          0.237 |                 0.237 |           6 |          0 |         0 |               2.4 |
| G-test component (true joins)    |                          0.237 |                 0.237 |           6 |          0 |         0 |               3.2 |
| DIADA D component (true joins)   |                          0.237 |                 0.237 |           6 |          0 |         0 |               2.7 |
| G-test neighbours (true joins)   |                          0.226 |                 0.226 |           6 |          0 |         0 |               3.2 |
| Kitana                           |                          0.224 |                 0.224 |           6 |          0 |         0 |              26.5 |
| DIADA D neighbours (true joins)  |                          0.22  |                 0.22  |           6 |          0 |         0 |               2.7 |
| DIADA E neighbours (true joins)  |                          0.217 |                 0.217 |           6 |          0 |         0 |               2.4 |
| QCR (0-1 target)                 |                          0.213 |                 0.213 |           6 |          0 |         0 |               1.3 |
| DIADA C component (true joins)   |                          0.208 |                 0.208 |           6 |          0 |         0 |               2.2 |
| AutoFeat                         |                          0.2   |                 0.2   |           6 |          0 |         0 |              57.2 |
| Matryoshka (category indicators) |                          0.186 |                 0.186 |           6 |          0 |         0 |              27.7 |
| DIADA C neighbours (true joins)  |                          0.182 |                 0.182 |           6 |          0 |         0 |               2.2 |
| Matryoshka                       |                          0.181 |                 0.181 |           6 |          0 |         0 |              26.9 |
| METAM                            |                          0.083 |                 0.166 |           3 |          1 |         3 |             245.3 |
| ARDA                             |                          0.023 |                 0.068 |           2 |          1 |         4 |             191.7 |
| COCOA                            |                          0     |                 0     |           6 |          0 |         0 |               1.2 |

### Mean accuracy

|                                  |   credit | steel   | eyemove   | bioresponse   | jannis   | miniboone   |
|:---------------------------------|---------:|:--------|:----------|:--------------|:---------|:------------|
| Base (query table)               |    0.69  | 0.668   | 0.488     | 0.491         | 0.496    | 0.500       |
| ARDA                             |    0.696 | 0.799‡  | skipped   | skipped       | skipped  | skipped     |
| AutoFeat                         |    0.72  | 0.817   | 0.605     | 0.770         | 0.752    | 0.864       |
| Kitana                           |    0.694 | 0.821   | 0.655     | 0.783         | 0.792    | 0.930       |
| METAM                            |    0.705 | 0.744   | 0.896‡    | skipped       | skipped  | skipped     |
| QCR (0-1 target)                 |    0.696 | 0.794   | 0.655     | 0.755         | 0.795    | 0.915       |
| COCOA                            |    0.69  | 0.668   | 0.488     | 0.491         | 0.496    | 0.500       |
| Matryoshka                       |    0.691 | 0.668   | 0.606     | 0.786         | 0.769    | 0.898       |
| Matryoshka (category indicators) |    0.723 | 0.668   | 0.606     | 0.786         | 0.769    | 0.897       |
| DIADA C neighbours (true joins)  |    0.688 | 0.857   | 0.488     | 0.702         | 0.770    | 0.922       |
| DIADA C component (true joins)   |    0.745 | 0.825   | 0.488     | 0.787         | 0.801    | 0.934       |
| DIADA D neighbours (true joins)  |    0.688 | 0.828   | 0.612     | 0.789         | 0.801    | 0.933       |
| DIADA D component (true joins)   |    0.745 | 0.825   | 0.658     | 0.787         | 0.804    | 0.934       |
| DIADA E neighbours (true joins)  |    0.688 | 0.831   | 0.595     | 0.789         | 0.801    | 0.933       |
| DIADA E component (true joins)   |    0.745 | 0.825   | 0.658     | 0.787         | 0.804    | 0.934       |
| G-test neighbours (true joins)   |    0.736 | 0.825   | 0.606     | 0.783         | 0.804    | 0.934       |
| G-test component (true joins)    |    0.745 | 0.825   | 0.658     | 0.789         | 0.804    | 0.934       |

### Columns added

|                                  |   credit | steel   | eyemove   | bioresponse   | jannis   | miniboone   |
|:---------------------------------|---------:|:--------|:----------|:--------------|:---------|:------------|
| Base (query table)               |        0 | 0       | 0         | 0             | 0        | 0           |
| ARDA                             |        3 | 27‡     | skipped   | skipped       | skipped  | skipped     |
| AutoFeat                         |        4 | 3       | 6         | 32            | 11       | 4           |
| Kitana                           |        5 | 31      | 21        | 100           | 49       | 28          |
| METAM                            |        5 | 3       | 2‡        | skipped       | skipped  | skipped     |
| QCR (0-1 target)                 |        5 | 20      | 20        | 20            | 20       | 20          |
| COCOA                            |        1 | 1       | 1         | 1             | 1        | 1           |
| Matryoshka                       |        4 | 6       | 8         | 59            | 7        | 12          |
| Matryoshka (category indicators) |       21 | 6       | 8         | 59            | 7        | 12          |
| DIADA C neighbours (true joins)  |        4 | 18      | 0         | 6             | 11       | 38          |
| DIADA C component (true joins)   |       17 | 31      | 0         | 248           | 25       | 47          |
| DIADA D neighbours (true joins)  |        4 | 30      | 9         | 220           | 25       | 45          |
| DIADA D component (true joins)   |       17 | 31      | 21        | 248           | 26       | 47          |
| DIADA E neighbours (true joins)  |        4 | 29      | 7         | 197           | 24       | 45          |
| DIADA E component (true joins)   |       17 | 31      | 21        | 248           | 26       | 47          |
| G-test neighbours (true joins)   |        5 | 29      | 6         | 111           | 26       | 47          |
| G-test component (true joins)    |       17 | 31      | 21        | 247           | 26       | 47          |

Eyemove: the label is constant within each (assgNo, titleNo) pair (2,310 pairs over 7,608 rows), so a random split lets a model memorise the pair. METAM's two columns are exactly these (0.896); that is the benchmark's grouping, not a transferable gain.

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
