#!/bin/sh
# Every usable Kitana target (137), containment + key columns + base-table pairs, with the serving modes users would get:
# everything, elbow, unique information (combo), and top 20 / top 50 for reference. Every stage skips what is already
# written, so after an interruption just run this again (Docker Desktop must be running for the models).
#   sh explorations/step1/run_all_targets.sh
K=/c/Projects/DIADA_external/kitana; S=/c/Projects/DIADA/explorations; V=containment_key_base; MODES="elbow combo top20 top50"
set -o pipefail
export PYTHONIOENCODING=utf-8 N_TARGETS=137
cd $K || exit 1
date +%H:%M; python -W ignore $S/step1/serve.py mk_lake step1 $V | cut -c1-160 || exit 1
date +%H:%M; python -W ignore $S/step1/select_features.py mk_lake step1 $V $MODES | cut -c1-160 || exit 1
date +%H:%M; L="$V"; for m in $MODES; do L="$L $V+$m"; done
sh $S/kitana/run.sh aug "python /diada/explorations/step1/models.py $L"; date +%H:%M
