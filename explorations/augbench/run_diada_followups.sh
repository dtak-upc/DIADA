#!/bin/sh
# Follow-ups to run_diada_rest.sh, once it has finished (sequential, fair timings):
#   1. students: AutoFeat and METAM again (they failed on its 3 classes before the multiclass fixes)
#   2. default_payment: Matryoshka again with one worker (with 12 its per-target step ran out of memory); its index is
#      measured and dropped as before
#   3. scored again: students and default_payment (the new outputs), pol (now as regression, its declared task)
#   4. pol's test-set target variance (MSE), and the report split by task
cd "$(dirname "$0")"
RES=/c/Projects/DIADA/results/augbench
sh run_all.sh "diada_students" "autofeat metam"
lake=diada_default_payment
echo "$(date +%H:%M:%S) start matryoshka (one worker) $lake"
sh run.sh "timeout 3600 python /diada/explorations/augbench/run_baselines.py index_matryoshka --lakes $lake" > $RES/logs/${lake}_index_matryoshka_1worker.log 2>&1
sh run.sh "AUG_JOBS=1 timeout 1200 python /diada/explorations/augbench/run_baselines.py matryoshka --lakes $lake" > $RES/logs/${lake}_matryoshka_1worker.log 2>&1
echo "$(date +%H:%M:%S) end   matryoshka (one worker) $lake (exit $?) $(grep -E "^\[$lake\]" $RES/logs/${lake}_matryoshka_1worker.log | tail -1)"
docker exec matryoshka-pg psql -U postgres -d matryoshka -At -F '|' -c \
  "select c.relname, pg_total_relation_size(c.oid) from pg_class c where c.relkind = 'r' and c.relname like 'ab_${lake}_%'" \
  > $RES/$lake/_index_sizes_1worker.txt
docker exec matryoshka-pg psql -U postgres -d matryoshka -c "drop table if exists \"ab_${lake}_matryoshka_fs_index\""
for lake in diada_students diada_default_payment diada_pol; do
  echo "$(date +%H:%M:%S) start organize_eval $lake"
  sh run.sh "python /diada/explorations/organize_eval.py $lake" > $RES/logs/${lake}_organize_eval.log 2>&1
  echo "$(date +%H:%M:%S) end   organize_eval $lake (exit $?)"
done
sh run.sh "python /diada/explorations/augbench/test_target_var.py diada_pol" > $RES/logs/test_target_var_pol.log 2>&1
python /c/Projects/DIADA/explorations/augbench/diada_tables_report.py > $RES/organize_eval/diada_by_task.txt 2>&1
echo "$(date +%H:%M:%S) follow-ups done"
