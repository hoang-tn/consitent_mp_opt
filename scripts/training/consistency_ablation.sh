#!/bin/bash
# Does self-consistency help on horizons longer than the training ones?
#   A  neither option            C  consistency only
#   B  position offset only      D  both
#   E  C with the raw target     F  D with the raw target
# C and D pull the chunk's raw output toward the projected solution, E and F toward the
# raw output on the full horizon (consistency.target).
#   G  B plus the objective of the tail problem    H  F plus the objective of the tail problem
#   I  E plus the objective of the tail problem
# CHUNK_WEIGHT (default 1) scales that objective (consistency.chunk_loss_weight).
# Each run trains on tiny_<kind> and is then scored on tiny_<kind>_longer. Runs go to
# results/consistency/<arm>/, so results/proposed/ is not touched.
#   bash scripts/training/consistency_ablation.sh
#   KINDS=socp ARMS="B D" SEEDS=0 bash scripts/training/consistency_ablation.sh
#   WEIGHT=0.3 ARMS="C D" TAG=_w0.3 bash scripts/training/consistency_ablation.sh
# TAG is appended to the arm folder, so runs with other settings do not overwrite each other.
# EVAL_SPLIT=val by default: choose settings on val, then set EVAL_SPLIT=test. Create val with
#   SPLITS=val bash scripts/data_generation/generate.sh multiperiod/tiny_qp_longer multiperiod/tiny_socp_longer
# Extra arguments go to training.train.

set -euo pipefail
cd "$(dirname "$0")/../.."

ROOT="${MULTI_PERIOD_DATASETS_ROOT:-datasets}"
KINDS="${KINDS:-qp socp}"
ARMS="${ARMS:-A B C D}"
SEEDS="${SEEDS:-0 1 2}"
OFFSET="${OFFSET:-16}"
WEIGHT="${WEIGHT:-0.1}"
TAG="${TAG:-}"
OUT="${OUT:-results/consistency}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"

for kind in ${KINDS}; do
  eval_file="${ROOT}/multiperiod/tiny_${kind}_longer/data_${EVAL_SPLIT}.h5"
  if [ ! -f "${eval_file}" ]; then
    echo "missing ${eval_file}; see the top of this script" >&2
    exit 1
  fi
done

for seed in ${SEEDS}; do
  for kind in ${KINDS}; do
    for arm in ${ARMS}; do
      target=projected; chunk=0
      case "${arm}" in
        A) offset=0;           weight=0 ;;
        B) offset="${OFFSET}"; weight=0 ;;
        C) offset=0;           weight="${WEIGHT}" ;;
        D) offset="${OFFSET}"; weight="${WEIGHT}" ;;
        E) offset=0;           weight="${WEIGHT}"; target=raw ;;
        F) offset="${OFFSET}"; weight="${WEIGHT}"; target=raw ;;
        G) offset="${OFFSET}"; weight=0; chunk="${CHUNK_WEIGHT:-1}" ;;
        H) offset="${OFFSET}"; weight="${WEIGHT}"; target=raw; chunk="${CHUNK_WEIGHT:-1}" ;;
        I) offset=0;           weight="${WEIGHT}"; target=raw; chunk="${CHUNK_WEIGHT:-1}" ;;
        *) echo "unknown arm: ${arm}" >&2; exit 1 ;;
      esac
      results="${OUT}/${arm}${TAG}"
      echo "=== ${kind} arm=${arm}${TAG} seed=${seed}"
      python -m training.train --config-name "train/${kind}" \
        "datasets_root=${ROOT}" "data.dataset=multiperiod/tiny_${kind}/data_train.h5" \
        "data.seed=${seed}" "run.results_dir=${results}" \
        "pos_offset.max=${offset}" "consistency.weight=${weight}" \
        "consistency.target=${target}" "consistency.chunk_loss_weight=${chunk}" "$@"
      python -m training.test --batch-sizes 64 \
        --ckpt "${results}/proposed/multiperiod/tiny_${kind}/seed_${seed}/models/last" \
        --data "${ROOT}/multiperiod/tiny_${kind}_longer/data_${EVAL_SPLIT}.h5"
    done
  done
done
