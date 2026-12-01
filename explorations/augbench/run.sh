#!/bin/sh
# docker run wrapper for the augbench image: data volume `augdata` at /aug, the DIADA repo at /diada,
# results at /res, PostgreSQL (matryoshka-pg on network mnet). Usage: sh run.sh <command ...>
export MSYS_NO_PATHCONV=1
mkdir -p /c/Projects/DIADA/results/augbench
exec docker run --rm --network mnet --name "augbench_$$" \
  -v augdata:/aug -v C:/Projects/DIADA:/diada -v C:/Projects/DIADA/results/augbench:/res \
  -e MATRYOSHKA_DSN=postgresql://postgres:matryoshka@matryoshka-pg:5432/matryoshka \
  -e PYTHONPATH=/mk:/diada/explorations/augbench:/diada/src -e AUTOFEAT_AUTOML_DIR=/tmp/autogluon \
  augbench sh -c "ln -sfn /aug/q /q; ln -sfn /aug/lakes /lakes; mkdir -p /augmentation/Aurum; ln -sfn /aug/lsh /augmentation/Aurum/graphs; mkdir -p /work/experiments/base_tables; for d in /aug/q/*; do ln -sfn \$d /work/experiments/base_tables/\$(basename \$d); done; cd /work; $*"
