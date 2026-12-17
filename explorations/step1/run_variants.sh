#!/bin/bash
# Queue after the random forest on the benchmarks (each stage resumable: rerun this script after an interruption).
#   1. Kitana, 137 targets: the triple test with similarities only to the kept columns (combo_lazy), timed on a quiet machine
#   2. Kitana: the three variants that isolate the triple test (no elbow; delta 0.001; 20 buckets), selection then models
#   3. Benchmarks: the same three variants, LightGBM then the random forest
set -o pipefail
K=/c/Projects/DIADA_external/kitana; S=/c/Projects/DIADA/explorations; V=containment_key_base
export PYTHONIOENCODING=utf-8 N_TARGETS=137
cd $K || exit 1
date +%H:%M; SELECT_SUFFIX=_lazy python -W ignore $S/step1/select_features.py mk_lake step1 $V combo > /dev/null || exit 1  # the default now: the lazy triple test
date +%H:%M; python -W ignore $S/step1/select_features.py mk_lake step1 $V unique_noelbow unique_noelbow_d001 unique_noelbow_b20 > /dev/null || exit 1
date +%H:%M; sh $S/kitana/run.sh aug "python /diada/explorations/step1/models.py $V+unique_noelbow $V+unique_noelbow_d001 $V+unique_noelbow_b20" > /dev/null || exit 1
L="diada_students diada_appliances diada_avocado_sales diada_bank diada_covertype diada_default_payment diada_diamonds diada_drive_diagnosis diada_dry_beans diada_house_sales diada_jannis diada_mice_protein diada_miniboone diada_nasa diada_pendigits diada_pol diada_superconductivity credit_tj steel_tj eyemove_tj bioresponse_tj jannis_tj miniboone_tj school"
cd $S/augbench
date +%H:%M; sh run.sh python -u /diada/explorations/select_eval.py $L --variants > /dev/null || exit 1
date +%H:%M; sh run.sh python -u /diada/explorations/select_eval.py $L --variants --model rf > /dev/null || exit 1
date +%H:%M
