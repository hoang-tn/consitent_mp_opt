#!/bin/bash
# Submit one SLURM job per problem config under configs/problem/<family>/<variant>.yaml.
# Each job runs generate.sh for that problem (train, val, test splits; test only for *_longer).
# Logs go to logs/datagen/<family>_<variant>_<jobid>.out.
#   bash scripts/data_generation/submit_all.sh
#   PARTITION=mit_normal TIME=08:00:00 CPUS=16 MEM=64G bash scripts/data_generation/submit_all.sh
# NUM_TRAIN, NUM_VAL, NUM_TEST, SEED, and SPLITS are passed through to generate.sh.

set -euo pipefail

PARTITION="${PARTITION:-pi_donti,mit_preemptable}"
TIME="${TIME:-12:00:00}"
CPUS="${CPUS:-8}"
MEM="${MEM:-32G}"

cd "$(dirname "$0")/../.."
mkdir -p logs/datagen

for cfg in configs/problem/*/*.yaml; do
  problem="${cfg#configs/problem/}"
  problem="${problem%.yaml}"
  name="${problem//\//_}"
  sbatch \
    --job-name="gen_${name}" \
    --partition="${PARTITION}" \
    --cpus-per-task="${CPUS}" --mem="${MEM}" --time="${TIME}" \
    --output="logs/datagen/${name}_%j.out" \
    --export=ALL \
    --wrap="source ~/miniconda3/etc/profile.d/conda.sh && conda activate miqp && bash scripts/data_generation/generate.sh ${problem}"
done
