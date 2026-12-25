#!/bin/bash
# Write an unlabeled train split and Gurobi-labeled val and test splits for each
# problem config given as <family>/<variant> (default: the two synthetic tiny
# sets and their longer-horizon versions). The labeled val split is what the training loop scores during training.
# Uses the MIT cluster Gurobi license and needs the matching pip gurobipy:
#   conda activate miqp && pip install gurobipy==13.0.2
# Run from anywhere:
#   bash scripts/data_generation/generate.sh
#   bash scripts/data_generation/generate.sh unit_commitment/small_qp portfolio/small_socp
#   SPLITS="train val test" bash scripts/data_generation/generate.sh multiperiod/tiny_qp_longer
# Variants named *_longer get only a test split: it checks how a model trained
# on the short horizons generalizes. Use the same SEED as the short set, so both
# share one stage template. SPLITS overrides the splits for every problem.
# NUM_TRAIN, NUM_VAL, NUM_TEST, and SEED override the sizes and the seed.

set -euo pipefail
cd "$(dirname "$0")/../.."

# Also points GRB_LICENSE_FILE at the cluster token server license.
module load gurobi/13.0.2

PROBLEMS=("$@")
if [ ${#PROBLEMS[@]} -eq 0 ]; then
  PROBLEMS=(
    multiperiod/tiny_socp multiperiod/tiny_qp
    multiperiod/tiny_socp_longer multiperiod/tiny_qp_longer
  )
fi

for problem in "${PROBLEMS[@]}"; do
  case "${problem}" in
    *_longer) splits="${SPLITS:-test}" ;;
    *)        splits="${SPLITS:-train val test}" ;;
  esac
  for split in ${splits}; do
    case "${split}" in
      train) num=${NUM_TRAIN:-50000} ;;
      val)   num=${NUM_VAL:-500} ;;
      test)  num=${NUM_TEST:-500} ;;
      *)     echo "unknown split: ${split}" >&2; exit 1 ;;
    esac
    python -m datagen.generate problem=${problem} split=${split} num=${num} seed=${SEED:-0}
  done
done
