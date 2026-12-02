#!/bin/bash
#SBATCH -J hw4_base
#SBATCH -p ice-gpu,ice-bw-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-a100|gpu-a40|gpu-h100|gpu-h200|gpu-l40s|gpu-rtxpro-blackwell"
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o logs/%x_%j.out
# Run 0 (text-only, no training) and Run S (Stage 1 model as is).
set -eo pipefail
source slurm/env.sh
python train.py textonly --run-id 0 --llm HuggingFaceTB/SmolLM2-360M-Instruct --r-llm 0 --no-train
python train.py eval --run-id S --ckpt runs/stage1_AX
