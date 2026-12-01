#!/bin/sh
# docker run wrappers for the Kitana leave-one-out experiment (data in C:/Projects/DIADA_external/kitana, at /kitana)
#   sh run.sh aug "python /diada/explorations/kitana/prepare.py"       (augbench image: Matryoshka, DIADA)
#   sh run.sh freyja "python /diada/explorations/kitana/freyja_rank.py" (freyja-runner image)
export MSYS_NO_PATHCONV=1
image=$1; shift
case $image in
  aug) exec docker run --rm --name "kitana_$$" --network mnet -e MATRYOSHKA_DSN=postgresql://postgres:matryoshka@matryoshka-pg:5432/matryoshka -v C:/Projects/DIADA_external/kitana:/kitana -v C:/Projects/DIADA:/diada \
         -e PYTHONPATH=/mk:/mk/src:/diada/explorations:/diada/explorations/augbench:/diada/src augbench sh -c "cd /tmp; $*" ;;
  freyja) exec docker run --rm --name "kitana_freyja_$$" -v C:/Projects/DIADA_external/kitana:/kitana \
         -v C:/Projects/DIADA:/diada freyja-runner sh -c "cd /tmp; $*" ;;
esac
