#!/bin/bash
# Submit consistency_ablation.sh to SLURM, one GPU job per problem, seed, and arm.
# Logs go to logs/consistency/<kind>_<arm>_s<seed>_<jobid>.out.
#   KINDS=socp SEEDS=0 bash scripts/training/submit_consistency.sh
#   bash scripts/training/submit_consistency.sh        # QP and SOCP, 3 seeds, 24 jobs
# OFFSET, WEIGHT, TAG, and EVAL_SPLIT are passed through. A preempted job restarts from step 0.

set -euo pipefail
cd "$(dirname "$0")/../.."

PARTITION="${PARTITION:-pi_donti_gpu_preemptable}"
GPU="${GPU:-rtx_pro_6000}"
TIME="${TIME:-01:00:00}"
CPUS="${CPUS:-8}"
MEM="${MEM:-32G}"
mkdir -p logs/consistency

for seed in ${SEEDS:-0 1 2}; do
  for kind in ${KINDS:-qp socp}; do
    for arm in ${ARMS:-A B C D}; do
      name="${kind}_${arm}${TAG:-}_s${seed}"
      sbatch --job-name="cons_${name}" --partition="${PARTITION}" --gres="gpu:${GPU}:1" \
        --cpus-per-task="${CPUS}" --mem="${MEM}" --time="${TIME}" --requeue \
        --output="logs/consistency/${name}_%j.out" --export=ALL \
        --wrap="source ~/miniconda3/etc/profile.d/conda.sh && conda activate miqp && KINDS=${kind} ARMS=${arm} SEEDS=${seed} bash scripts/training/consistency_ablation.sh"
    done
  done
done
