#!/bin/sh
# docker run wrapper for the freyja-runner image (same data volume and results folder as run.sh)
export MSYS_NO_PATHCONV=1
exec docker run --rm --name "freyja_$$" -v augdata:/aug -v C:/Projects/DIADA:/diada -v C:/Projects/DIADA/results/augbench:/res \
  -v C:/Projects/DIADA_external/Matryoshka/benchmarks/paper/autofeat_queries.json:/mk_queries.json:ro \
  freyja-runner sh -c "ln -sfn /aug/q /q; ln -sfn /aug/lakes /lakes; cd /tmp; $*"
