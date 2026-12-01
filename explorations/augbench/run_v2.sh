#!/bin/sh
# DIADA and the G-test again, with CompiledLIMA's bitset search (same output, faster), three discoveries:
#   FREYJA (as before), FREYJA guided (guided_joins.py), the true joins (<lake>_tj); then their scores.
cd "$(dirname "$0")"
R=/c/Projects/DIADA/results/augbench
L="credit steel eyemove bioresponse school jannis miniboone"
TJ="credit_tj steel_tj eyemove_tj bioresponse_tj jannis_tj miniboone_tj"
rm -f $R/*/_timeout_compose_* $R/*/_skipped_compose_* $R/*/_outside_rule_compose_*
echo "$(date +%H:%M:%S) FREYJA (with every candidate recorded)"
sh run_freyja.sh "python /diada/explorations/augbench/freyja_discovery.py --lakes $L" 2>&1 | grep -E "FREYJA:|candidates:|Error|Traceback"
echo "$(date +%H:%M:%S) guided resolution"
sh run.sh "python /diada/explorations/augbench/guided_joins.py $L" 2>&1 | grep -E "^\[|Error|Traceback"
echo "$(date +%H:%M:%S) DIADA / G-test after FREYJA"; sh run_compose.sh "$L"
echo "$(date +%H:%M:%S) DIADA / G-test after FREYJA guided"; TAG=_guided ARGS="--discovery guided" sh run_compose.sh "$L"
echo "$(date +%H:%M:%S) DIADA / G-test on the true joins"; sh run_compose.sh "$TJ"
for l in $L $TJ; do sh run.sh "python /diada/explorations/augbench/evaluate.py --lakes $l --prefix DIADA G-test" 2>&1 | grep -E "^\[$l\]|Error|Traceback" | sed 's/  ExtraTrees.*//'; done
echo "v2 done"
