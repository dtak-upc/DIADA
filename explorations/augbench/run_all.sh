#!/bin/sh
# Runs every system on every lake given, one (system, lake) per container, sequentially (fair timings),
# discovery + selection runs are killed after 360 s (the systems' own budget is 300 s, run_baselines.BUDGET;
# 60 s to write the result); offline runs (query preparation, LSH and the systems' indexes) get 3600 s.
# Usage: sh run_all.sh "credit steel" ["<steps>"]
cd "$(dirname "$0")"
LOCK=/c/Projects/DIADA/results/augbench/.sweep.lock  # one sweep at a time (fair timings)
if ! mkdir "$LOCK" 2>/dev/null; then echo "another sweep is running (pid $(cat $LOCK/pid 2>/dev/null)); remove $LOCK if not"; exit 1; fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT INT TERM
LAKES=${1:-"credit steel eyemove bioresponse school jannis miniboone covertype"}  # by size on disk
STEPS=${2:-"prepare lsh index_matryoshka matryoshka index_matryoshka_ci matryoshka_ci arda autofeat kitana index_qcr qcr index_cocoa cocoa metam"}
LOG=/c/Projects/DIADA/results/augbench/logs
mkdir -p $LOG
for lake in $LAKES; do
  for step in $STEPS; do
    echo "$(date +%H:%M:%S) start $step $lake"
    case $step in prepare|lsh|index_*) limit=3600 ;; *) limit=360 ;; esac
    sh run.sh "timeout $limit python /diada/explorations/augbench/run_baselines.py $step --lakes $lake" > $LOG/${lake}_${step}.log 2>&1
    rc=$?
    if [ $rc -eq 124 ]; then  # killed: record it (the system wrote nothing)
      mkdir -p /c/Projects/DIADA/results/augbench/$lake
      echo "{\"step\": \"$step\", \"error\": \"timeout: killed at $limit s\"}" > /c/Projects/DIADA/results/augbench/$lake/_timeout_$step.json
    fi
    echo "$(date +%H:%M:%S) end   $step $lake (exit $rc) $(grep -E "^\[$lake\]" $LOG/${lake}_${step}.log | tail -1)"
  done
done
