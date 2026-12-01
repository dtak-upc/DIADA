#!/bin/sh
# The DIADA paper's remaining noisy tables (one-table lakes from build_diada.py), one lake at a time, smallest first:
#   1. every system (run_all.sh: sequential, one container per step, fair timings)
#   2. the size of each index the lake left in PostgreSQL and of its LSH index, written to
#      results/augbench/<lake>/_index_sizes.txt; then Matryoshka's index (by far the largest) is dropped, to keep the
#      disk in check (its size is kept)
#   3. our organization and every system's output scored the same way (organize_eval.py; merges into
#      results/augbench/organize_eval/)
# Matryoshka is skipped on a lake when C: has under 25 GB free (recorded in _skipped_matryoshka.json).
# Usage: sh run_diada_rest.sh ["diada_students diada_pendigits ..."]
cd "$(dirname "$0")"
RES=/c/Projects/DIADA/results/augbench
LAKES=${1:-"diada_students diada_mice_protein diada_pendigits diada_avocado_sales diada_default_payment diada_diamonds diada_pol diada_dry_beans diada_covertype diada_appliances diada_nasa diada_superconductivity diada_drive_diagnosis diada_jannis diada_miniboone"}
STEPS="prepare lsh index_matryoshka matryoshka arda autofeat kitana index_qcr qcr index_cocoa cocoa metam"
mkdir -p $RES/logs
for lake in $LAKES; do
  mkdir -p $RES/$lake
  free=$(df -BG /c | awk 'NR==2 {gsub("G", "", $4); print $4}')
  steps=$STEPS
  if [ "$free" -lt 25 ]; then
    steps=$(echo $STEPS | sed 's/index_matryoshka matryoshka //')
    echo "{\"step\": \"matryoshka\", \"skipped\": \"only $free GB free on C:\"}" > $RES/$lake/_skipped_matryoshka.json
  fi
  echo "$(date +%H:%M:%S) === $lake ($free GB free)"
  sh run_all.sh "$lake" "$steps"
  docker exec matryoshka-pg psql -U postgres -d matryoshka -At -F '|' -c \
    "select c.relname, pg_total_relation_size(c.oid) from pg_class c where c.relkind = 'r' and c.relname like 'ab_${lake}_%'" \
    > $RES/$lake/_index_sizes.txt
  sh run.sh "du -sb /aug/lsh/$lake" | awk '{print "lsh|" $1}' >> $RES/$lake/_index_sizes.txt
  docker exec matryoshka-pg psql -U postgres -d matryoshka -c "drop table if exists \"ab_${lake}_matryoshka_fs_index\""
  echo "$(date +%H:%M:%S) start organize_eval $lake"
  sh run.sh "python /diada/explorations/organize_eval.py $lake" > $RES/logs/${lake}_organize_eval.log 2>&1
  echo "$(date +%H:%M:%S) end   organize_eval $lake (exit $?)"
done
echo "$(date +%H:%M:%S) all done"
