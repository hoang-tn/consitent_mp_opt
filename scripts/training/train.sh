#!/bin/bash
# Train the stage transformer on one family/variant, then time the labeled
# test split and write testing/test/testing_results_batch_<B>.json next to the checkpoint.
# If data_val.h5 sits next to the train file, every val.every steps also appends
# validation/metrics.jsonl (gap, feasible fraction).
#   bash scripts/training/train.sh
#   VARIANT=tiny_qp bash scripts/training/train.sh
#   FAMILY=unit_commitment VARIANT=small_qp bash scripts/training/train.sh
#   FAMILY=portfolio VARIANT=small_socp bash scripts/training/train.sh
#   FAMILY=portfolio VARIANT=small_qp bash scripts/training/train.sh
#   FAMILY=lot_sizing VARIANT=small_qp bash scripts/training/train.sh
#   FAMILY=inventory VARIANT=small_socp bash scripts/training/train.sh
#   FAMILY=multiperiod VARIANT=tiny_qp bash scripts/training/train.sh
#   TEST_BATCHES=[1,2,4] bash scripts/training/train.sh
#   bash scripts/training/train.sh proj.n_iter=100

set -euo pipefail
cd "$(dirname "$0")/../.."

ROOT="${MULTI_PERIOD_DATASETS_ROOT:-datasets}"
FAMILY="${FAMILY:-multiperiod}"
VARIANT="${VARIANT:-tiny_socp}"
STEPS="${STEPS:-5000}"
BATCH="${BATCH:-64}"
TEST_BATCHES="${TEST_BATCHES:-[1]}"

python -m training.train \
  "datasets_root=${ROOT}" \
  "data.dataset=${FAMILY}/${VARIANT}/data_train.h5" \
  "optim.steps=${STEPS}" \
  "data.batch_size=${BATCH}" \
  "test.batch_sizes=${TEST_BATCHES}" \
  "$@"