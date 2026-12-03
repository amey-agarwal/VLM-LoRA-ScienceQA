#!/bin/bash
#SBATCH -J hw4_check
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0:45:00
#SBATCH -o logs/%x_%j.out
# Export a run as the submission, rebuild submission.zip, then check it like the autograder: every public test
# (incl. the smoke test) from an unzipped copy on 4 CPU cores, plus fp16 / size / param-cap / banned-name checks.
# Usage: RUN=5 sbatch slurm/check.sbatch
set -eo pipefail
source slurm/env.sh
RUN=${RUN:?set RUN, e.g. RUN=5 sbatch slurm/check.sbatch}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} CUDA_VISIBLE_DEVICES=

rm -rf submission submission.zip
python train.py export --ckpt runs/run_$RUN --out submission --zip submission.zip
D=$(mktemp -d)
unzip -q submission.zip -d $D
unzip -l submission.zip

if grep -nE "peft|trl|Trainer|lightning|deepspeed|unsloth" $D/*.py; then echo "BANNED NAME FOUND"; exit 1; fi
if grep -nE "lecture|solution" $D/*.py; then echo "lecture/solution referenced"; exit 1; fi
python - $D <<'EOF'
import os, sys
from safetensors.torch import load_file
d = sys.argv[1]
n = 0
for f in ("projector.safetensors", "lora_adapters.safetensors"):
    sd = load_file(os.path.join(d, f))
    bad = {str(v.dtype) for v in sd.values()} - {"torch.float16"}
    assert not bad, f"{f}: non-fp16 tensors {bad}"
    n += sum(v.numel() for v in sd.values())
assert n <= 10_000_000, n
print(f"saved params {n:,} (fp16)")
EOF
ls -la submission.zip

HW4_SUBMISSION_DIR=$D python -m pytest public_tests -v -s
echo "CHECK OK: submission.zip is Run $RUN"
