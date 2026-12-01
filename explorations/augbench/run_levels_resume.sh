#!/bin/sh
# Resume of run_levels.sh after it was stopped at 17:53 on 19 Nov 2026 (shutdown): cap 4 after FREYJA guided on
# school (D, E: interrupted), jannis and miniboone (C skipped by the rule: timed out on school); then the scoring.
cd "$(dirname "$0")"
TJ="credit_tj steel_tj eyemove_tj bioresponse_tj jannis_tj miniboone_tj"
L="credit steel eyemove bioresponse school jannis miniboone"
echo "$(date +%H:%M:%S) resume: cap 4, FREYJA guided"
TAG=_cap4 ARGS="--max-size 4 --discovery guided" sh run_compose.sh "school" "D E"
TAG=_cap4 ARGS="--max-size 4 --discovery guided" sh run_compose.sh "jannis miniboone" "C D E"
for l in $TJ $L; do sh run.sh "python /diada/explorations/augbench/evaluate.py --lakes $l --contains ', cap '" 2>&1 | grep -E "^\[$l\]|Error|Traceback" | sed 's/  ExtraTrees.*//'; done
python ablation_levels.py
echo "levels done"
