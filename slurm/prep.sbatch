#!/bin/bash
#SBATCH -J hw4_prep
#SBATCH -p ice-gpu,ice-bw-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-a100|gpu-a40|gpu-h100|gpu-h200|gpu-l40s|gpu-rtxpro-blackwell"
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o logs/%x_%j.out
# Feature caches (fp16) for Stage 1 and the r_cnn = 0 runs, then Stage 1 for A+X. Skips anything already done.
set -eo pipefail
source slurm/env.sh
V=convnext_small.fb_in22k
# ScienceQA parquet files into the HF hub cache (the only network access; train / validation only).
HF_HUB_OFFLINE=0 python -c "import train; print(train.sqa_parquet('train')); print(train.sqa_parquet('val'))"
for s in train val align; do
  [ -f "$CACHE_DIR/${V}_$s.pt" ] && echo "cache $s: exists" || python train.py cache --vision $V --split $s
done
[ -f runs/stage1_AX/projector.safetensors ] && echo "stage1_AX: exists" || \
  python train.py stage1 --vision $V --llm HuggingFaceTB/SmolLM2-360M-Instruct --out runs/stage1_AX
python -c "
import torch, train
for s, n in [('train', 6218), ('val', 2097)]:
    f = torch.load(train.feat_path('$V', s)); assert f.shape == (n, 768, 7, 7), (s, f.shape); print(s, tuple(f.shape))
"
echo "PREP OK"
