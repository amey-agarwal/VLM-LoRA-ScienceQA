# CSE 6740 HW4: CNN + LLM VLM with LoRA on ScienceQA

`lora.py` (LoRA for Linear / Conv2d incl. depthwise), `vlm.py` (model, collator, `load_model`, `predict`),
`train.py` (all training / evaluation, plain PyTorch). ScienceQA `train` is used for training and `validation` for
evaluation, image questions only (6,218 / 2,097), with the image, question, choices and hint as the only inputs.

Backbones: A = `convnext_small.fb_in22k`, X = `HuggingFaceTB/SmolLM2-360M-Instruct`, Y = `HuggingFaceTB/SmolLM2-135M-Instruct`.
Projector: LayerNorm(768) → Linear(768, D) → GELU → Linear(D, D), D = LLM hidden size. 49 visual tokens + learned `pos_embed`.

## Setup

```bash
pip install -r requirements.txt
pytest public_tests -v
```

On PACE (job scripts in `slurm/`): put caches in scratch (`slurm/env.sh` sets `HF_HOME`, `CACHE_DIR`, offline mode).
Download the backbones, ScienceQA and LLaVA-CC3M once in an interactive job, with `HF_HUB_OFFLINE=0`.
Stage 1 reads LLaVA-CC3M in the LLaVA json format: `$ALIGN_JSON` (`chat.json`) + `$ALIGN_IMAGES` (image folder).

## Settings (identical for every Stage 2 run)

| | |
|---|---|
| Stage 1 | projector + `pos_embed` only, 25k LLaVA-CC3M captions (seeded subset), 1 epoch, batch 16, LR 1e-3, 30 warm-up steps, cosine |
| Stage 2 | 3 epochs, batch 2 × 8 grad accumulation, AdamW (no weight decay), LR 3e-4, 30 warm-up steps, cosine, seed 0 |
| CNN LoRA | own param group, LR 3e-5; targets `mlp.fc1`, `mlp.fc2`, `conv_dw` on the whole backbone |
| LLM LoRA | `q/k/v/o_proj`, `gate/up/down_proj` |
| LoRA | alpha = 2r, dropout 0.05 |
| Clipping | max-norm 1.0 per param group, separately |
| Precision | fp32 weights, bf16 autocast on GPU; weights exported in fp16 |
| Prediction | mean log-prob of option text + EOS, prompt + image prefix computed once and its KV cache reused |

Runs with `r_cnn = 0` (and Stage 1) train on cached frozen-CNN features (`train.py cache`).

## Commands

```bash
# Feature caches (fp16)
python train.py cache --vision convnext_small.fb_in22k --split train
python train.py cache --vision convnext_small.fb_in22k --split val
python train.py cache --vision convnext_small.fb_in22k --split align

# Stage 1
python train.py stage1 --vision convnext_small.fb_in22k --llm HuggingFaceTB/SmolLM2-360M-Instruct --out runs/stage1_AX
python train.py stage1 --vision convnext_small.fb_in22k --llm HuggingFaceTB/SmolLM2-135M-Instruct --out runs/stage1_BY

# Baselines
python train.py textonly --run-id 0 --llm HuggingFaceTB/SmolLM2-360M-Instruct --r-llm 0 --no-train
python train.py textonly --run-id T --llm HuggingFaceTB/SmolLM2-360M-Instruct --r-llm 8
python train.py eval     --run-id S --ckpt runs/stage1_AX

# Runs 1-7 (A+X):  (r_cnn, r_llm) = 1:(0,0) 2:(0,2) 3:(0,8) 4:(8,0) 5:(4,8) 6:(8,8) 7:(16,2)
python train.py stage2 --run-id 3 --vision convnext_small.fb_in22k --llm HuggingFaceTB/SmolLM2-360M-Instruct \
    --stage1 runs/stage1_AX --r-cnn 0 --r-llm 8
#   (same command with the run's --run-id / --r-cnn / --r-llm for each run; slurm/array.sbatch launches T + 1-7)

# Run 8 (B+Y, best ranks from 1-7)
python train.py stage2 --run-id 8 --vision convnext_small.fb_in22k --llm HuggingFaceTB/SmolLM2-135M-Instruct \
    --stage1 runs/stage1_BY --r-cnn <R_CNN> --r-llm <R_LLM>

# Export the submitted model (best of Runs 3-7, no extra training) -> submission/ + flat submission.zip
python train.py export --ckpt runs/run_<BEST> --out submission --zip submission.zip
```

Each run writes `results/<run_id>.json` (accuracy, map-question accuracy, trainable params, wall time, settings),
`results/<run_id>_preds.jsonl` (per-question predictions) and `logs/<run>.jsonl` (loss, LR and grad norm per group).

## Submitted model

**Run 5**: A+X, (r_cnn, r_llm) = (4, 8), the best of Runs 3–7 by validation accuracy (76.16%), exported as is:

```bash
python train.py stage2 --run-id 5 --vision convnext_small.fb_in22k --llm HuggingFaceTB/SmolLM2-360M-Instruct \
    --stage1 runs/stage1_AX --r-cnn 4 --r-llm 8
python train.py export --ckpt runs/run_5 --out submission --zip submission.zip
```

`RUN=5 sbatch slurm/check.sbatch` does the export and then runs every public test (incl. the smoke test) from an
unzipped copy on 4 CPU cores.
