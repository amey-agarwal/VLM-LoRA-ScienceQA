#!/bin/bash
#SBATCH -J hw4_runs
#SBATCH -p ice-gpu,ice-bw-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-a100|gpu-a40|gpu-h100|gpu-h200|gpu-l40s|gpu-rtxpro-blackwell"
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH --array=0-7
#SBATCH -o logs/%x_%A_%a.out
# Index -> run: 0=T, 1..7 = Runs 1..7 (CLAUDE.md section 6). Same Stage 2 settings for all.
set -eo pipefail
source slurm/env.sh
V=convnext_small.fb_in22k; L=HuggingFaceTB/SmolLM2-360M-Instruct; S1=runs/stage1_AX
RANKS=(x "0 0" "0 2" "0 8" "8 0" "4 8" "8 8" "16 2")
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -eq 0 ]; then
  python train.py textonly --run-id T --llm $L --r-llm 8
else
  set -- ${RANKS[$i]}
  python train.py stage2 --run-id $i --vision $V --llm $L --stage1 $S1 --r-cnn $1 --r-llm $2
fi
