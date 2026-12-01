### Link F1 (direct links found, direction ignored)

| method | asia (8) | sachs (11) | child (20) | insurance (27) | alarm (37) | hailfinder (56) | win95pts (76) | andes (223) | pigs (441) |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 (published) | 0.73 | 0.67 | 0.46 | 0.42 | 0.34 | 0.51 | 0.28 | 0.53 | 0.85 |
| DIADA V1 (two-sided test, no splits) | 0.70 | 0.67 | 0.46 | 0.40 | 0.33 | 0.51 | 0.24 | 0.51 | 0.84 |
| DIADA V1.cmi_exact (all pairs) | 1.00 | 0.75 | 0.77 | 0.58 | 0.58 | 0.55 | 0.42 | 0.63 | 0.89 |
| DIADA V1.cmi_sample (sequential) | 0.63 | 0.75 | 0.79 | 0.57 | 0.58 | 0.56 | 0.31 | 0.65 | 0.89 |
| G-test, all pairs | 0.54 | 0.71 | 0.29 | 0.33 | 0.32 | 0.28 | 0.34 | 0.42 | 0.09 |
| G-test + level 1 (PC depth 1) | 0.88 | 0.71 | 0.83 | 0.61 | 0.81 | 0.66 | 0.76 | 0.78 | 0.63 |
| PC-stable | 0.86 | 1.00 | 1.00 | 0.91 | 0.97 | 0.67 | 0.82 | 0.90 | — |
| MMPC (pgmpy) | 0.78 | — | — | — | — | n/r | n/r | n/r | n/r |
| Chow-Liu tree | 0.93 | 0.59 | 0.86 | 0.61 | 0.76 | n/r | n/r | n/r | n/r |
| exact FDs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 5%) | 0.40 | 0.00 | 0.00 | 0.00 | 0.39 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 10%) | 0.18 | 0.00 | 0.21 | 0.17 | 0.40 | n/r | n/r | n/r | n/r |

### Time (seconds)

| method | asia (8) | sachs (11) | child (20) | insurance (27) | alarm (37) | hailfinder (56) | win95pts (76) | andes (223) | pigs (441) |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 (published) | 0.08 | 0.10 | 0.24 | 0.48 | 0.73 | 0.91 | 2.18 | 22 | 144 |
| DIADA V1 (two-sided test, no splits) | 0.03 | 0.06 | 0.22 | 0.52 | 1.41 | 1.07 | 8.44 | 23 | 142 |
| DIADA V1.cmi_exact (all pairs) | 0.04 | 0.11 | 0.38 | 0.95 | 2.41 | 1.30 | 13 | 24 | 143 |
| DIADA V1.cmi_sample (sequential) | 0.11 | 0.39 | 1.21 | 3.23 | 7.03 | 2.37 | 37 | 28 | 147 |
| G-test, all pairs | 0.01 | 0.01 | 0.03 | 0.07 | 0.12 | 0.27 | 0.58 | 5.76 | 19 |
| G-test + level 1 (PC depth 1) | 0.02 | 0.05 | 0.25 | 0.77 | 0.64 | 1.02 | 2.06 | 8.97 | 177 |
| PC-stable | 0.05 | 0.34 | 1.74 | 4.42 | 2.40 | 4.20 | 9.86 | 107 | >900 |
| MMPC (pgmpy) | 32 | >600 | >600 | >600 | >600 | n/r | n/r | n/r | n/r |
| Chow-Liu tree | 0.68 | 1.38 | 4.80 | 8.84 | 16 | n/r | n/r | n/r | n/r |
| exact FDs | 0.01 | 0.01 | 0.08 | 0.10 | 0.21 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 5%) | 0.01 | 0.01 | 0.05 | 0.09 | 0.20 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 10%) | 0.01 | 0.01 | 0.05 | 0.12 | 0.20 | n/r | n/r | n/r | n/r |

### Link precision

| method | asia (8) | sachs (11) | child (20) | insurance (27) | alarm (37) | hailfinder (56) | win95pts (76) | andes (223) | pigs (441) |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 (published) | 0.57 | 0.56 | 0.31 | 0.29 | 0.21 | 0.39 | 0.17 | 0.45 | 0.73 |
| DIADA V1 (two-sided test, no splits) | 0.53 | 0.56 | 0.31 | 0.28 | 0.20 | 0.38 | 0.14 | 0.42 | 0.72 |
| DIADA V1.cmi_exact (all pairs) | 1.00 | 0.80 | 0.69 | 0.53 | 0.44 | 0.60 | 0.29 | 0.65 | 0.81 |
| DIADA V1.cmi_sample (sequential) | 0.55 | 0.80 | 0.75 | 0.55 | 0.44 | 0.62 | 0.21 | 0.69 | 0.81 |
| G-test, all pairs | 0.39 | 0.55 | 0.17 | 0.20 | 0.19 | 0.16 | 0.20 | 0.28 | 0.05 |
| G-test + level 1 (PC depth 1) | 0.88 | 0.55 | 0.71 | 0.47 | 0.69 | 0.88 | 0.74 | 0.71 | 0.46 |
| PC-stable | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.95 | 0.97 | — |
| MMPC (pgmpy) | 0.70 | — | — | — | — | n/r | n/r | n/r | n/r |
| Chow-Liu tree | 1.00 | 0.80 | 1.00 | 0.92 | 0.86 | n/r | n/r | n/r | n/r |
| exact FDs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 5%) | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 10%) | 0.33 | 0.00 | 1.00 | 0.83 | 0.52 | n/r | n/r | n/r | n/r |

### Link recall

| method | asia (8) | sachs (11) | child (20) | insurance (27) | alarm (37) | hailfinder (56) | win95pts (76) | andes (223) | pigs (441) |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 (published) | 1.00 | 0.82 | 0.84 | 0.75 | 0.96 | 0.76 | 0.91 | 0.65 | 1.00 |
| DIADA V1 (two-sided test, no splits) | 1.00 | 0.82 | 0.88 | 0.75 | 0.98 | 0.77 | 0.96 | 0.65 | 1.00 |
| DIADA V1.cmi_exact (all pairs) | 1.00 | 0.71 | 0.88 | 0.64 | 0.85 | 0.50 | 0.80 | 0.62 | 1.00 |
| DIADA V1.cmi_sample (sequential) | 0.75 | 0.71 | 0.84 | 0.60 | 0.83 | 0.50 | 0.61 | 0.61 | 1.00 |
| G-test, all pairs | 0.88 | 1.00 | 1.00 | 0.92 | 0.98 | 1.00 | 0.93 | 0.88 | 1.00 |
| G-test + level 1 (PC depth 1) | 0.88 | 1.00 | 1.00 | 0.90 | 0.98 | 0.53 | 0.78 | 0.87 | 1.00 |
| PC-stable | 0.75 | 1.00 | 1.00 | 0.83 | 0.94 | 0.52 | 0.72 | 0.84 | — |
| MMPC (pgmpy) | 0.88 | — | — | — | — | n/r | n/r | n/r | n/r |
| Chow-Liu tree | 0.88 | 0.47 | 0.76 | 0.46 | 0.67 | n/r | n/r | n/r | n/r |
| exact FDs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 5%) | 0.25 | 0.00 | 0.00 | 0.00 | 0.24 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 10%) | 0.12 | 0.00 | 0.12 | 0.10 | 0.33 | n/r | n/r | n/r | n/r |

### Dependence precision (found pairs that are truly dependent)

| method | asia (8) | sachs (11) | child (20) | insurance (27) | alarm (37) | hailfinder (56) | win95pts (76) | andes (223) | pigs (441) |
|---|---|---|---|---|---|---|---|---|---|
| DIADA V0 (published) | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 1.00 | 0.76 | 0.95 | 1.00 |
| DIADA V1 (two-sided test, no splits) | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 1.00 | 0.63 | 0.92 | 1.00 |
| DIADA V1.cmi_exact (all pairs) | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 | 1.00 | 0.45 | 0.89 | 1.00 |
| DIADA V1.cmi_sample (sequential) | 1.00 | 1.00 | 1.00 | 1.00 | 0.87 | 1.00 | 0.47 | 0.88 | 1.00 |
| G-test, all pairs | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| G-test + level 1 (PC depth 1) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PC-stable | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 0.98 | — |
| MMPC (pgmpy) | 0.80 | — | — | — | — | n/r | n/r | n/r | n/r |
| Chow-Liu tree | 1.00 | 0.90 | 1.00 | 1.00 | 0.97 | n/r | n/r | n/r | n/r |
| exact FDs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 5%) | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | n/r | n/r | n/r | n/r |
| approx. FDs (g3 <= 10%) | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | n/r | n/r | n/r | n/r |

### DIADA V1.cmi: triangles A-B-C decided right (split if the network's exact s < 0.2, else keep)

| | asia | sachs | child | insurance | alarm | hailfinder | win95pts | andes | pigs |
|---|---|---|---|---|---|---|---|---|---|
| V1.cmi_exact | 1.000 | 0.981 | 0.992 | 0.974 | 0.978 | 0.998 | 0.964 | 0.986 | 0.995 |
| V1.cmi_sample | 1.000 | 0.981 | 0.992 | 0.967 | 0.971 | 0.998 | 0.949 | 0.985 | 0.995 |
| triangles | 30 | 108 | 375 | 1050 | 2378 | 582 | 8252 | 1669 | 1521 |

n/r = not run in this harness; — = no result (time limit); times in seconds, single-threaded, 20,000 rows.