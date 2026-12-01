#!/bin/sh
# Queued after run_v3.sh: is the discovery interchangeable? The guided resolution on the candidates of two other
# generic discoveries (candidates.py): the LSH Ensemble index of ARDA / AutoFeat / Kitana / METAM, and Matryoshka's
# key-overlap seeker; then DIADA and the G-test on their joins, the scores, and the report.
cd "$(dirname "$0")"
R=/c/Projects/DIADA/results/augbench
L="credit steel eyemove bioresponse school jannis miniboone"
until grep -q "^v3 done" $R/v3.log 2>/dev/null; do sleep 30; done
echo "$(date +%H:%M:%S) candidates (LSH, Matryoshka overlap)"
sh run.sh "python /diada/explorations/augbench/candidates.py --source lsh mkoverlap --lakes $L" 2>&1 | grep -E "^\[|Error|Traceback"
for src in lsh mkoverlap; do
  echo "$(date +%H:%M:%S) guided resolution on $src (joins checked against the correct ones)"
  sh run.sh "python /diada/explorations/augbench/guided_joins.py --source=$src $L" 2>&1 | grep -E "^\[|Error|Traceback"
done
for src in lsh mkoverlap; do
  echo "$(date +%H:%M:%S) DIADA / G-test after $src guided"
  TAG=_guided_$src ARGS="--discovery guided_$src" sh run_compose.sh "$L"
done
for l in $L; do sh run.sh "python /diada/explorations/augbench/evaluate.py --lakes $l --prefix DIADA G-test" 2>&1 | grep -E "^\[$l\].*(guided|Base)|Error|Traceback" | sed 's/  ExtraTrees.*//'; done
python report.py
echo "v4 done"
