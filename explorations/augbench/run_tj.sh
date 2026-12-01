#!/bin/sh
# Every system on the true-join lakes (build_tj.py), one (system, lake) at a time: the baselines (run_all.sh),
# DIADA and the G-test (run_compose.sh), then scoring (evaluate.py).
cd "$(dirname "$0")"
R=/c/Projects/DIADA/results/augbench
L="credit_tj steel_tj eyemove_tj bioresponse_tj jannis_tj miniboone_tj"
sh run_all.sh "$L"
sh run_compose.sh "$L"
for l in $L; do sh run.sh "python /diada/explorations/augbench/evaluate.py --lakes $l" 2>&1 | grep -E "^\[$l\]|Error|Traceback"; done
echo "tj done"
