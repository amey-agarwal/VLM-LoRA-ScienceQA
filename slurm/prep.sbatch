#!/bin/bash
#SBATCH -J hw4_prep
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-a100|gpu-a40|gpu-h100|gpu-h200|gpu-l40s"
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o logs/%x_%j.out
# Feature caches (fp16) for Stage 1 and the r_cnn = 0 runs, then Stage 1 for A+X.
source slurm/env.sh
python train.py cache --split train
python train.py cache --split val
python train.py cache --split align
python train.py stage1 --vision convnext_small.fb_in22k --llm HuggingFaceTB/SmolLM2-360M-Instruct --out runs/stage1_AX
