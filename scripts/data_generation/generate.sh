#!/bin/bash
# Write an unlabeled train split and Gurobi-labeled val and test splits for each
# problem config given as <family>/<variant> (default: the two synthetic tiny
# sets). The labeled val split is what the training loop scores during training.
# Uses the MIT cluster Gurobi license and needs the matching pip gurobipy:
#   conda activate miqp && pip install gurobipy==13.0.2
# Run from anywhere:
#   bash scripts/data_generation/generate.sh
#   bash scripts/data_generation/generate.sh unit_commitment/small_qp portfolio/small_socp
# NUM_TRAIN, NUM_VAL, NUM_TEST, and SEED override the sizes and the seed.

set -euo pipefail
cd "$(dirname "$0")/../.."

# Also points GRB_LICENSE_FILE at the cluster token server license.
module load gurobi/13.0.2

PROBLEMS=("$@")
if [ ${#PROBLEMS[@]} -eq 0 ]; then
  PROBLEMS=(multiperiod/tiny_socp multiperiod/tiny_qp)
fi

for problem in "${PROBLEMS[@]}"; do
  python -m datagen.generate problem=${problem} split=train num=${NUM_TRAIN:-50000} seed=${SEED:-0}
  python -m datagen.generate problem=${problem} split=val num=${NUM_VAL:-500} seed=${SEED:-0}
  python -m datagen.generate problem=${problem} split=test num=${NUM_TEST:-500} seed=${SEED:-0}
done
