#!/bin/bash -l
#SBATCH -J hw4_setup
#SBATCH -p ice-cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x_%j.out
# One-time setup (no GPU): venv + pinned packages, download backbones / ScienceQA / LLaVA-CC3M into scratch,
# check the LLaVA image paths, run the public tests. Submit from the repo root: sbatch slurm/setup.sbatch
set -eo pipefail
export SCRATCH_DIR=${SCRATCH_DIR:-$HOME/scratch}
export PIP_CACHE_DIR=$SCRATCH_DIR/pip_cache
VENV=$SCRATCH_DIR/hw4_venv

PY=$(command -v python3.12 || command -v python3)
echo "base python: $PY ($($PY --version))"
$PY -c 'import sys; assert sys.version_info[:2] == (3, 12), "need Python 3.12"'
[ -x $VENV/bin/python ] || $PY -m venv $VENV
$VENV/bin/python -m pip install -q -U pip
$VENV/bin/python -m pip install -q -r requirements.txt

export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0   # downloads allowed in this job only
source slurm/env.sh
python -c "import torch, transformers, timm; print('versions', torch.__version__, transformers.__version__, timm.__version__)"

echo "== backbones + ScienceQA (train / validation only)"
python -c "
import timm, train
from transformers import AutoModelForCausalLM, AutoTokenizer
timm.create_model('convnext_small.fb_in22k', pretrained=True)
for m in ['HuggingFaceTB/SmolLM2-360M-Instruct', 'HuggingFaceTB/SmolLM2-135M-Instruct']:
    AutoTokenizer.from_pretrained(m); AutoModelForCausalLM.from_pretrained(m)
print('train', len(train.load_sqa('train')), 'val', len(train.load_sqa('val')))
"

echo "== LLaVA-CC3M"
mkdir -p $SCRATCH_DIR/llava_cc3m
python -c "
import os
from huggingface_hub import HfApi, hf_hub_download
repo = 'liuhaotian/LLaVA-CC3M-Pretrain-595K'
files = HfApi().list_repo_files(repo, repo_type='dataset')
print('repo files:', files)
for f in ('chat.json', 'images.zip'):
    assert f in files, f'{f} not in {repo}; tell Claude the file list above'
    hf_hub_download(repo, f, repo_type='dataset', local_dir=os.environ['SCRATCH_DIR'] + '/llava_cc3m')
"
if [ ! -d $ALIGN_IMAGES ] || [ -z "$(ls -A $ALIGN_IMAGES)" ]; then
  unzip -q -o $SCRATCH_DIR/llava_cc3m/images.zip -d $ALIGN_IMAGES
fi
python -c "
import json, os
rows = json.load(open(os.environ['ALIGN_JSON']))
p = os.path.join(os.environ['ALIGN_IMAGES'], rows[0]['image'])
print('align rows', len(rows), 'first image', p, 'exists', os.path.exists(p))
print('images dir top entries:', sorted(os.listdir(os.environ['ALIGN_IMAGES']))[:5])
assert os.path.exists(p), 'image paths do not resolve; tell Claude the two lines above'
"

echo "== public tests"
python -m pytest public_tests -q
echo "SETUP OK"
