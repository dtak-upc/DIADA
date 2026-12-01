#!/bin/sh
# Lattice-level ablation (ablation_levels.py): DIADA C, D, E at pattern caps 2 and 4 (cap 3 = the existing runs),
# on the true-join lakes and after FREYJA guided; the 360 s rule per cap; then only the new systems are scored.
cd "$(dirname "$0")"
TJ="credit_tj steel_tj eyemove_tj bioresponse_tj jannis_tj miniboone_tj"
L="credit steel eyemove bioresponse school jannis miniboone"
for cap in 2 4; do
  echo "$(date +%H:%M:%S) cap $cap, true joins"; TAG=_cap$cap ARGS="--max-size $cap" sh run_compose.sh "$TJ" "C D E"
  echo "$(date +%H:%M:%S) cap $cap, FREYJA guided"; TAG=_cap$cap ARGS="--max-size $cap --discovery guided" sh run_compose.sh "$L" "C D E"
done
for l in $TJ $L; do sh run.sh "python /diada/explorations/augbench/evaluate.py --lakes $l --contains ', cap '" 2>&1 | grep -E "^\[$l\]|Error|Traceback" | sed 's/  ExtraTrees.*//'; done
python ablation_levels.py
echo "levels done"
