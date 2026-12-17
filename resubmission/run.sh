#!/bin/sh
# docker run wrapper for every resubmission experiment (augbench image), from Git Bash on the host:
#   sh resubmission/run.sh python /diada/resubmission/kitana.py build main
# Mounts (change the host paths here, or set them in the environment, if the other machine keeps things elsewhere):
#   DIADA_HOST   this repository                         -> /diada   (results go to /diada/results/resub)
#   KITANA_HOST  the Kitana lake (mk_lake/, meta.json)   -> /kitana
#   REAL_HOST    the real lakes and their query tables   -> /real    (nyc/, cuk/, itw_queries/)
#   FREYJA_HOST  FREYJA's code and model (step 1 ablation) -> /freyja
#   volume augdata (AugBench lakes, queries, LSH)        -> /aug ; results/augbench -> /res (the systems' outputs)
# One run at a time (fair timings): a lock in results/resub stops a second one.
export MSYS_NO_PATHCONV=1
DIADA_HOST=${DIADA_HOST:-C:/Projects/DIADA}
KITANA_HOST=${KITANA_HOST:-C:/Projects/DIADA_external/kitana}
REAL_HOST=${REAL_HOST:-C:/Projects/DIADA_external/real}
FREYJA_HOST=${FREYJA_HOST:-C:/Projects/DIADA_external/FREYJA}
CPUS=${CPUS:-}  # e.g. CPUS=16 to pin the container's cores
mkdir -p "$DIADA_HOST/results/resub" "$DIADA_HOST/results/augbench" "$REAL_HOST"
LOCK="$DIADA_HOST/results/resub/.run.lock"
if [ -z "$NO_LOCK" ]; then
  if ! mkdir "$LOCK" 2>/dev/null; then echo "another run is going ($(cat "$LOCK/cmd" 2>/dev/null)); remove $LOCK if not"; exit 1; fi
  echo "$*" > "$LOCK/cmd"
  trap 'rm -rf "$LOCK"' EXIT INT TERM
fi
docker run --rm --network mnet --name "resub_$$" ${CPUS:+--cpus $CPUS} \
  -v augdata:/aug -v "$DIADA_HOST":/diada -v "$DIADA_HOST/results/augbench":/res \
  -v "$KITANA_HOST":/kitana -v "$REAL_HOST":/real -v "$FREYJA_HOST":/freyja \
  -e MATRYOSHKA_DSN=postgresql://postgres:matryoshka@matryoshka-pg:5432/matryoshka \
  -e PYTHONPATH=/mk:/mk/src:/diada/src:/diada/explorations:/diada/explorations/augbench \
  -e AUTOFEAT_AUTOML_DIR=/tmp/autogluon -e OUT=/diada/results/resub -e RES=/res -e KITANA=/kitana \
  -e FREYJA_HOME=/freyja -e ITW_QUERIES=/mk/benchmarks/paper/itw_queries.json \
  augbench sh -c "ln -sfn /aug/q /q; ln -sfn /aug/lakes /lakes; mkdir -p /augmentation/Aurum; ln -sfn /aug/lsh /augmentation/Aurum/graphs; cd /tmp; $*"
