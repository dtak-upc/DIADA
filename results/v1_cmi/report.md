# V1.cmi_exact and V1.cmi_sample on bnlearn (20,000 rows)

## Triangles against the network's exact s

explained = exact s < 0.2 (split is right); not explained = exact s >= 0.2 (keep is right); colliders = exact s > 1;
spurious = A, C independent in the network (the base graph's A-C edge is false). accuracy: on explained + not explained.

| method | network | triangles | explained | split_right | not_explained | split_wrong | colliders | collider_split | spurious | spurious_split | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | asia | 30 | 14 | 14 | 16 | 0 | 1 | 0 | 0 | 0 | 1.0 |
| exact | sachs | 108 | 20 | 19 | 88 | 1 | 27 | 0 | 0 | 0 | 0.981 |
| exact | child | 375 | 86 | 83 | 289 | 0 | 129 | 0 | 0 | 0 | 0.992 |
| exact | insurance | 1050 | 249 | 229 | 801 | 7 | 281 | 0 | 0 | 0 | 0.974 |
| exact | alarm | 2421 | 953 | 921 | 1425 | 20 | 449 | 0 | 43 | 1 | 0.978 |
| exact | hailfinder | 582 | 157 | 157 | 425 | 1 | 378 | 0 | 0 | 0 | 0.998 |
| exact | win95pts | 10608 | 2130 | 1944 | 6122 | 111 | 2190 | 0 | 2356 | 460 | 0.964 |
| exact | andes | 1695 | 401 | 390 | 1268 | 13 | 463 | 0 | 26 | 10 | 0.986 |
| exact | pigs | 1524 | 102 | 101 | 1419 | 6 | 239 | 0 | 3 | 0 | 0.995 |
| exact | all | 18393 | 4112 | 3858 | 11853 | 159 | 4157 | 0 | 2428 | 471 | 0.974 |
| sample | asia | 30 | 14 | 14 | 16 | 0 | 1 | 0 | 0 | 0 | 1.0 |
| sample | sachs | 108 | 20 | 19 | 88 | 1 | 27 | 0 | 0 | 0 | 0.981 |
| sample | child | 375 | 86 | 83 | 289 | 0 | 129 | 0 | 0 | 0 | 0.992 |
| sample | insurance | 1050 | 249 | 230 | 801 | 16 | 281 | 1 | 0 | 0 | 0.967 |
| sample | alarm | 2421 | 953 | 910 | 1425 | 27 | 449 | 0 | 43 | 1 | 0.971 |
| sample | hailfinder | 582 | 157 | 157 | 425 | 1 | 378 | 0 | 0 | 0 | 0.998 |
| sample | win95pts | 10608 | 2130 | 1931 | 6122 | 219 | 2190 | 5 | 2356 | 503 | 0.949 |
| sample | andes | 1695 | 401 | 391 | 1268 | 15 | 463 | 0 | 26 | 10 | 0.985 |
| sample | pigs | 1524 | 102 | 101 | 1419 | 7 | 239 | 0 | 3 | 0 | 0.995 |
| sample | all | 18393 | 4112 | 3836 | 11853 | 286 | 4157 | 6 | 2428 | 514 | 0.965 |

## Share split, by the network's exact s (non-spurious triangles, all networks)

| method | true_s | triangles | split_pct |
|---|---|---|---|
| exact | (-inf, 0.01] | 1806 | 98.7 |
| exact | (0.01, 0.1] | 1086 | 99.2 |
| exact | (0.1, 0.15] | 583 | 95.5 |
| exact | (0.15, 0.2] | 637 | 69.2 |
| exact | (0.2, 0.25] | 491 | 23.4 |
| exact | (0.25, 0.3] | 433 | 3.9 |
| exact | (0.3, 0.5] | 1575 | 1.4 |
| exact | (0.5, 1.0] | 5197 | 0.1 |
| exact | (1.0, inf] | 4157 | 0.0 |
| sample | (-inf, 0.01] | 1806 | 98.4 |
| sample | (0.01, 0.1] | 1086 | 98.7 |
| sample | (0.1, 0.15] | 583 | 95.4 |
| sample | (0.15, 0.2] | 637 | 67.7 |
| sample | (0.2, 0.25] | 491 | 28.7 |
| sample | (0.25, 0.3] | 433 | 10.9 |
| sample | (0.3, 0.5] | 1575 | 4.6 |
| sample | (0.5, 1.0] | 5197 | 0.4 |
| sample | (1.0, inf] | 4157 | 0.1 |

## cmi_sample against cmi_exact (same table)

rows: cmi_sample's outcome (small = split, large = keep, borderline = keep)

| sample outcome | exact keeps | exact splits |
|---|---|---|
| borderline | 22 | 26 |
| large | 13686 | 23 |
| small | 197 | 4439 |

How cmi_sample ended (exact switch: the next batch would have passed 20,000 pairs per stream)

| network | sampled | exact_switch | mean_pairs |
|---|---|---|---|
| asia | 16 | 14 | 7366 |
| sachs | 71 | 37 | 7722 |
| child | 252 | 123 | 6756 |
| insurance | 696 | 354 | 6703 |
| alarm | 1729 | 692 | 5938 |
| hailfinder | 467 | 115 | 5159 |
| win95pts | 6191 | 4417 | 7284 |
| andes | 1072 | 623 | 7377 |
| pigs | 977 | 547 | 9223 |

## Link F1 (arcs, direction ignored)

| method | asia | sachs | child | insurance | alarm | hailfinder | win95pts | andes | pigs |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 | 0.73 | 0.67 | 0.46 | 0.42 | 0.34 | 0.51 | 0.28 | 0.53 | 0.85 |
| DIADA V2 exact | 0.70 | 0.73 | 0.54 | 0.43 | 0.39 | 0.53 | 0.27 | — | 0.85 |
| G-test level 1 | 0.88 | 0.71 | 0.83 | 0.61 | 0.81 | 0.66 | 0.76 | 0.78 | 0.63 |
| PC-stable | 0.86 | 1.00 | 1.00 | 0.91 | 0.97 | 0.67 | 0.82 | 0.90 | — |
| DIADA V1 (two-sided) | 0.70 | 0.67 | 0.46 | 0.40 | 0.33 | 0.51 | 0.24 | 0.51 | 0.84 |
| DIADA V1.cmi_exact | 1.00 | 0.75 | 0.77 | 0.58 | 0.58 | 0.55 | 0.42 | 0.63 | 0.89 |
| DIADA V1.cmi_sample | 0.63 | 0.75 | 0.79 | 0.57 | 0.58 | 0.56 | 0.31 | 0.65 | 0.89 |

## Link precision

| method | asia | sachs | child | insurance | alarm | hailfinder | win95pts | andes | pigs |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 | 0.57 | 0.56 | 0.31 | 0.29 | 0.21 | 0.39 | 0.17 | 0.45 | 0.73 |
| DIADA V2 exact | 0.53 | 0.75 | 0.39 | 0.32 | 0.24 | 0.56 | 0.16 | — | 0.74 |
| G-test level 1 | 0.88 | 0.55 | 0.71 | 0.47 | 0.69 | 0.88 | 0.74 | 0.71 | 0.46 |
| PC-stable | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.95 | 0.97 | — |
| DIADA V1 (two-sided) | 0.53 | 0.56 | 0.31 | 0.28 | 0.20 | 0.38 | 0.14 | 0.42 | 0.72 |
| DIADA V1.cmi_exact | 1.00 | 0.80 | 0.69 | 0.53 | 0.44 | 0.60 | 0.29 | 0.65 | 0.81 |
| DIADA V1.cmi_sample | 0.55 | 0.80 | 0.75 | 0.55 | 0.44 | 0.62 | 0.21 | 0.69 | 0.81 |

## Link recall

| method | asia | sachs | child | insurance | alarm | hailfinder | win95pts | andes | pigs |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 | 1.00 | 0.82 | 0.84 | 0.75 | 0.96 | 0.76 | 0.91 | 0.65 | 1.00 |
| DIADA V2 exact | 1.00 | 0.71 | 0.88 | 0.65 | 0.98 | 0.50 | 0.89 | — | 1.00 |
| G-test level 1 | 0.88 | 1.00 | 1.00 | 0.90 | 0.98 | 0.53 | 0.78 | 0.87 | 1.00 |
| PC-stable | 0.75 | 1.00 | 1.00 | 0.83 | 0.94 | 0.52 | 0.72 | 0.84 | — |
| DIADA V1 (two-sided) | 1.00 | 0.82 | 0.88 | 0.75 | 0.98 | 0.77 | 0.96 | 0.65 | 1.00 |
| DIADA V1.cmi_exact | 1.00 | 0.71 | 0.88 | 0.64 | 0.85 | 0.50 | 0.80 | 0.62 | 1.00 |
| DIADA V1.cmi_sample | 0.75 | 0.71 | 0.84 | 0.60 | 0.83 | 0.50 | 0.61 | 0.61 | 1.00 |

## Time (seconds, whole method)

| method | asia | sachs | child | insurance | alarm | hailfinder | win95pts | andes | pigs |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 | 0.08 | 0.10 | 0.24 | 0.48 | 0.73 | 0.91 | 2.18 | 22 | 144 |
| DIADA V2 exact | 0.17 | 0.39 | 1.34 | 3.66 | 8.48 | 2.70 | 38 | >900 | 535 |
| G-test level 1 | 0.02 | 0.05 | 0.25 | 0.77 | 0.64 | 1.02 | 2.06 | 8.97 | 177 |
| PC-stable | 0.05 | 0.34 | 1.74 | 4.42 | 2.40 | 4.20 | 9.86 | 107 | >900 |
| DIADA V1 (two-sided) | 0.03 | 0.06 | 0.22 | 0.52 | 1.41 | 1.07 | 8.44 | 23 | 142 |
| DIADA V1.cmi_exact | 0.04 | 0.11 | 0.38 | 0.95 | 2.41 | 1.30 | 13 | 24 | 143 |
| DIADA V1.cmi_sample | 0.11 | 0.39 | 1.21 | 3.23 | 7.03 | 2.37 | 37 | 28 | 147 |

## Time of the split step alone (seconds)

| method | asia | sachs | child | insurance | alarm | hailfinder | win95pts | andes | pigs |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V1.cmi_exact | 0.02 | 0.05 | 0.16 | 0.43 | 1.00 | 0.23 | 4.45 | 0.78 | 0.71 |
| DIADA V1.cmi_sample | 0.09 | 0.32 | 0.99 | 2.71 | 5.62 | 1.30 | 28.77 | 4.68 | 4.95 |
