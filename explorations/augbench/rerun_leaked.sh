#!/bin/sh
# Reruns what the query-table copy contaminated (see run_baselines.drop_query_copy): Matryoshka (both), QCR and
# COCOA, indexes rebuilt, on the five lakes where the copy sat; then AutoFeat on steel and eyemove (run before its
# redundancy patch). Waits for the running sweep to release its lock (one sweep at a time).
cd "$(dirname "$0")"
R=/c/Projects/DIADA/results/augbench
while [ -d $R/.sweep.lock ]; do sleep 30; done
LAKES="steel eyemove bioresponse school jannis"
for l in $LAKES; do
  for t in $(docker exec matryoshka-pg psql -U postgres -d matryoshka -Atc "select tablename from pg_tables where tablename like 'ab\_${l}\_%'"); do
    docker exec matryoshka-pg psql -U postgres -d matryoshka -qc "drop table if exists $t cascade"
  done
  rm -f "$R/$l/Matryoshka.json" "$R/$l/Matryoshka.parquet" "$R/$l/Matryoshka (category indicators)."* \
        "$R/$l/QCR (0-1 target)."* "$R/$l/COCOA."* $R/$l/_index_matryoshka*.json $R/$l/_index_qcr.json $R/$l/_index_cocoa.json
done
rm -f "$R/steel/AutoFeat."* "$R/eyemove/AutoFeat."*
sh run_all.sh "$LAKES" "index_matryoshka matryoshka index_matryoshka_ci matryoshka_ci index_qcr qcr index_cocoa cocoa"
sh run_all.sh "steel eyemove" "autofeat"
echo "rerun done"
