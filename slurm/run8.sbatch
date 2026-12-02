#!/bin/bash
#SBATCH -J hw4_run8
#SBATCH -p ice-gpu,ice-bw-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-a100|gpu-a40|gpu-h100|gpu-h200|gpu-l40s|gpu-rtxpro-blackwell"
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH -o logs/%x_%j.out
# Run 8: B+Y (convnext_small + SmolLM2-135M), own Stage 1, best ranks from Runs 1-7: pass R_CNN / R_LLM.
set -eo pipefail
source slurm/env.sh
L=HuggingFaceTB/SmolLM2-135M-Instruct
python train.py stage1 --vision convnext_small.fb_in22k --llm $L --out runs/stage1_BY
python train.py stage2 --run-id 8 --vision convnext_small.fb_in22k --llm $L --stage1 runs/stage1_BY \
  --r-cnn ${R_CNN:?set R_CNN} --r-llm ${R_LLM:?set R_LLM}
