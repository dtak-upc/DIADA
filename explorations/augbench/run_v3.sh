#!/bin/sh
# DIADA and the G-test again: DIADA's patterns capped at 3 predicates (compose_diada.MAX_SIZE, check_maxsize.py) and
# the guided discovery fixed (ties bucketed together, bridges, sampled tests); three discoveries: FREYJA, FREYJA
# guided, the true joins (<lake>_tj); then their scores. The previous outputs are kept in <lake>/_v2/.
cd "$(dirname "$0")"
R=/c/Projects/DIADA/results/augbench
L="credit steel eyemove bioresponse school jannis miniboone"
TJ="credit_tj steel_tj eyemove_tj bioresponse_tj jannis_tj miniboone_tj"
for l in $L $TJ; do
  mkdir -p "$R/$l/_v2"
  for f in "$R/$l"/DIADA* "$R/$l"/G-test* "$R/$l"/_timeout_compose_* "$R/$l"/_skipped_compose_* "$R/$l"/_outside_rule_compose_* "$R/$l"/_oom_compose_*; do
    [ -e "$f" ] && mv "$f" "$R/$l/_v2/"
  done
done
echo "$(date +%H:%M:%S) DIADA / G-test after FREYJA"; sh run_compose.sh "$L"
echo "$(date +%H:%M:%S) DIADA / G-test after FREYJA guided"; TAG=_guided ARGS="--discovery guided" sh run_compose.sh "$L"
echo "$(date +%H:%M:%S) DIADA / G-test on the true joins"; sh run_compose.sh "$TJ"
for l in $L $TJ; do sh run.sh "python /diada/explorations/augbench/evaluate.py --lakes $l --prefix DIADA G-test" 2>&1 | grep -E "^\[$l\]|Error|Traceback" | sed 's/  ExtraTrees.*//'; done
echo "v3 done"
