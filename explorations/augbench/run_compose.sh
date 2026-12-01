#!/bin/sh
# DIADA (C, D, E) and the G-test after FREYJA, one (method, lake) per container, sequentially, each killed at 360 s
# (the other systems' rule); a method killed on a lake is not run on bigger ones (_timeout_compose_<m>.json).
# TAG: suffix of the status files and logs (a separate run, e.g. TAG=_guided ARGS="--discovery guided")
# Usage: sh run_compose.sh "school jannis" ["C D E G"]   (OUTSIDE_RULE=1: run even after a timeout on a smaller lake)
cd "$(dirname "$0")"
R=/c/Projects/DIADA/results/augbench
LOCK=$R/.sweep.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another sweep is running"; exit 1; fi
echo $$ > "$LOCK/pid"; trap 'rm -rf "$LOCK"' EXIT INT TERM
ORDER="credit steel eyemove bioresponse school jannis miniboone covertype"
LAKES=${1:-$ORDER}; METHODS=${2:-"C D E G"}
mkdir -p $R/logs
for lake in $LAKES; do
  for m in $METHODS; do
    skip=""
    case $lake in *_tj) FAM=$(for x in $ORDER; do printf "%s_tj " $x; done) ;; *) FAM=$ORDER ;; esac  # rule within a family
    for l in $FAM; do [ "$l" = "$lake" ] && break; [ -f "$R/$l/_timeout_compose_$m$TAG.json" ] && skip=$l; done
    if [ -n "$skip" ] && [ -n "$OUTSIDE_RULE" ]; then  # run anyway, marked: reported apart from the rule's results
      echo "{\"step\": \"compose_$m$TAG\", \"outside_rule\": \"timed out on $skip, run anyway\"}" > $R/$lake/_outside_rule_compose_$m$TAG.json
      rm -f $R/$lake/_skipped_compose_$m$TAG.json; skip=""; fi
    if [ -n "$skip" ]; then echo "$(date +%H:%M:%S) skip  $m $lake (timed out on $skip)"
      echo "{\"step\": \"compose_$m$TAG\", \"timed_out_on\": \"$skip\"}" > $R/$lake/_skipped_compose_$m$TAG.json; continue; fi
    echo "$(date +%H:%M:%S) start $m $lake"
    sh run.sh "timeout 360 python /diada/explorations/augbench/compose_diada.py --lakes $lake --settings $m $ARGS" > $R/logs/${lake}_compose_$m$TAG.log 2>&1
    rc=$?
    [ $rc -eq 124 ] && echo "{\"step\": \"compose_$m$TAG\", \"error\": \"timeout: killed at 360 s\"}" > $R/$lake/_timeout_compose_$m$TAG.json
    [ $rc -eq 137 ] && echo "{\"step\": \"compose_$m$TAG\", \"error\": \"killed: out of memory\"}" > $R/$lake/_oom_compose_$m$TAG.json
    echo "$(date +%H:%M:%S) end   $m $lake (exit $rc) $(grep -E "^\[$lake\].*(neighbours|joined)" $R/logs/${lake}_compose_$m$TAG.log | sed 's/; offline_s.*compose_s/ compose_s/' | tr '\n' ' ')"
  done
done
