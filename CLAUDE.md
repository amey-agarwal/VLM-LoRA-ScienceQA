# CLAUDE.md — CSE 6740 HW4 Programming (VLM + LoRA on ScienceQA)

**Deadline: Dec 1, 11:59 pm ET.** Time matters more than polish. Get to a valid, test-passing submission first,
then train the required runs. Do not chase the bonus tier.

The handout (`CSE6740_HW4_prog_handout.pdf`) and the docstrings in `lora.py` / `vlm.py` are the specification.
If this file disagrees with them, they win. Stop and tell the user.

---

## 1. Hard rules (breaking any of these can zero the grade)

- **Banned anywhere in any `.py` file:** `peft`, `trl`, `unsloth`, `lightning` / `pytorch_lightning`, `deepspeed`,
  and `transformers.Trainer` / `SFTTrainer` / `TrainingArguments` / `Seq2Seq*`. Write the training loop in plain PyTorch.
  `test_imports.py` scans the code with an AST, so don't import these even in comments-turned-code or dead branches.
- **Data:** train on ScienceQA `train` only and evaluate on `validation`. Never load, train on or tune on `test`.
  Keep only examples with an image (6,218 train, 2,097 val).
- **Inputs:** image, question, choices and hint only. Never read `lecture` or `solution`, not even to drop them later.
- **Trainable params ≤ 10,000,000:** projector (+ LayerNorm) + `pos_embed` + all LoRA factors, counted as `numel()`
  over the two `.safetensors` files. LoRA rank ≤ 64. `alpha = 2r` always.
- **`submission.zip` < 30 MB**, flat (no enclosing folder). Save weights in **fp16**. Never save base-model weights.
- **Never edit `public_tests/`.** Run `pytest public_tests -v` after every change to `lora.py` / `vlm.py`.
- Python 3.12 with the exact versions in `requirements.txt` (torch 2.11, transformers 5.22.1, timm 1.0.31, datasets 5.1.0).
  These are recent versions, so check the API against the installed package, not against memory.

## 2. Locked-in decisions

| Item | Value |
|---|---|
| Main backbones (A + X) | `convnext_small.fb_in22k` (C_vis = 768) + `HuggingFaceTB/SmolLM2-360M-Instruct` (D_llm = 960) |
| Run 8 pair (B + Y) | `convnext_small.fb_in22k` + `HuggingFaceTB/SmolLM2-135M-Instruct` (D_llm = 576). Needs its own Stage 1 |
| Projector | LayerNorm(768) → Linear(768, H) → GELU → Linear(H, D_llm), H = D_llm |
| Stage 1 | projector + `pos_embed` only, 25k LLaVA-CC3M captions, 1 epoch, LR 1e-3, 30 warm-up steps, cosine |
| Stage 2 (identical for every run) | 3 epochs, effective batch 16 (2 × 8 grad accumulation), AdamW, LR 3e-4, 30 warm-up steps, cosine, seed 0 |
| CNN LoRA handling | **separate optimizer param group** with LR = 3e-5 (10× lower). **Clip gradients per group separately** (max_norm 1.0 each), so the large CNN-LoRA grads don't shrink everyone else's |
| LoRA dropout | 0.05 |
| Precision | fp32 weights + `torch.autocast("cuda", dtype=torch.bfloat16)` on A100/H100/L40S. Fall back to fp16 autocast + `torch.amp.GradScaler` if the GPU lacks bf16 (V100). Save in fp16 |
| Submitted model | best of Runs 3–7 by validation accuracy, as is (no extra training) |

The CNN LoRA settings must be decided before Runs 4–7 and never changed between runs. If one setting changes, rerun every
affected run and note the change in the report.

## 3. Files

Submitted (zip these only):

| file | notes |
|---|---|
| `lora.py` | `LoRALinear`, `LoRAConv2d` (incl. depthwise `conv_dw`), `inject_lora`, merge/unmerge, state-dict save/load |
| `vlm.py` | `CustomVLM`, `VLMDataCollator`, `load_model`, `predict` |
| helper `.py` files | only if `lora.py` / `vlm.py` import them |
| `train.py` | all training and evaluation. Single entry point with subcommands (below) |
| `model_config.json` | from `model_config_template.json`, with the submitted run's ranks |
| `projector.safetensors` | `model.get_projector_state_dict()` cast to fp16 |
| `lora_adapters.safetensors` | `get_lora_state_dict(model)` cast to fp16 |
| `README.md` | exact commands for Stage 1, every run and the submitted model (replace the starter README) |

Not submitted: `slurm/` (job scripts), `cache/`, `runs/`, `logs/`, `results/`, `public_tests/`.

## 4. Implementation notes (from the docstrings and tests)

**lora.py**
- `lora_A` `(r, in)`: Kaiming-uniform. `lora_B` `(out, r)`: zeros. `scaling = alpha / r`. `r == 0` → plain `base_layer`.
  `r < 0` → `ValueError`.
- `LoRALinear.forward` must not materialize `B @ A` (tested). Use `dropout(x) @ A.T @ B.T`.
- `LoRAConv2d`: `lora_A` `(r, in_channels // groups * kH * kW)`, ΔW = `(B @ A).view(kernel_shape)`. Forward = conv with
  `W0 + scaling * ΔW` using the base stride, padding, dilation and **groups**. Dropout applies to the LoRA path's input,
  so compute `base(x) + conv(dropout(x), scaling*ΔW)`, with no bias on the LoRA conv.
- Merge must match unmerged outputs within 1e-5 in fp32. Merge and unmerge are idempotent.
- `inject_lora` freezes **all** params of the module it is given, then matches names exactly or by `"." + target` suffix.
  Call it on `self.llm` and on `self.vision.get_submodule(submodule)`, never on the whole VLM.
- `load_lora_state_dict(strict=True)`: missing → `KeyError`, unexpected → `RuntimeError`. Convert dtype on copy.

**vlm.py**
- `self.vision = timm.create_model(name, pretrained=..., num_classes=0, global_pool="")`. Use `forward_features`
  → `(B, 768, 7, 7)` → flatten to `(B, 49, 768)` → `+ pos_embed` → projector → cast to the LLM's dtype.
- Override `train()` so `self.vision` (all submodules) **always** stays in eval mode, while the LLM follows the mode.
- `image_processor`: resize the whole image to 224×224 (**no crop**) and normalize with the timm backbone's mean/std.
  Convert to RGB first.
- `forward`: concatenate visual tokens before the text embeddings, prepend 49 ones to `attention_mask` and 49 `-100`s to
  `labels`. Return `{"logits", "loss"}`, with `loss` = None when there are no labels. The loss must equal the standard
  shifted cross-entropy (tested).
- Collator prompt (match exactly):
  ```
  Context: {hint}            <- only when hint is non-empty
  Question: {question}
  Options: (A) {c0} (B) {c1} ...
  Answer with the option's text.
  ```
  Use the LLM's chat template for the user/assistant turns if it helps, but keep the test's requirements: the decoded
  input contains the question, every choice and the hint, and the labels contain only the correct option's text + EOS.
  Max length 512. Truncate **the hint only**.
- `image_processor=None` → no `pixel_values` (needed for Runs 0 and T).
- `load_model`: `CustomVLM(..., pretrained_backbone=True)` from `model_config.json` → load projector → `load_lora_state_dict`
  → `merge_lora_weights` → `.to(device).eval()`. Build in fp32 on CPU.
- `predict` (graded for **speed**: 800 questions in 33 min on 4 CPU cores, about 2.5 s/question including all options):
  score each option by the **mean log-prob over the option text + EOS tokens**, i.e. exactly the tokens the collator
  labels. Run the image + prompt prefix **once per question** and reuse its KV cache for all options (expand the cache
  over the option batch). Return letters `"A"…`.

## 5. train.py layout

One script, subcommands via argparse. Every run writes `results/<run_id>.json` with: run id, backbones,
(r_cnn, r_llm), trainable param count, val acc, map acc, wall time and settings. It also writes per-question
predictions to `results/<run_id>_preds.jsonl` (question index, chosen letter, correct letter, is_map). The report's
4.3(b) needs these.

```
python train.py cache    --vision convnext_small.fb_in22k --split {align,train,val}     # cache frozen CNN features (fp16)
python train.py stage1   --vision ... --llm ... --out runs/stage1_<pair>
python train.py stage2   --run-id 3 --vision ... --llm ... --stage1 runs/stage1_<pair> --r-cnn 0 --r-llm 8
python train.py eval     --run-id S --ckpt runs/stage1_<pair>                           # eval only, no training
python train.py textonly --run-id T --llm ... --r-llm 8                                 # Run 0 = --r-llm 0 --no-train
python train.py export   --ckpt runs/run_6 --out submission/                            # writes config + fp16 safetensors
```

- **Feature caching:** for Stage 1 and every run with `r_cnn = 0`, cache `forward_features` outputs `(N, 768, 7, 7)` in
  fp16 under `$CACHE_DIR`. Runs with CNN LoRA need full image forward/backward every step (slower).
- Map questions: question text contains `"highlighted"` or `"colony"`. Report accuracy on these separately.
- LLaVA-CC3M: inspect the schema first. The human turn is the prompt (strip any `<image>` placeholder) and the
  assistant caption is the target.
- Use gradient accumulation 2 × 8. Full-vocabulary logits at batch 16 can exceed 24 GB.
- Log loss, LR and grad norms (per param group) to `logs/`. Report 4.1(c) needs a real bug or instability. **Whenever one
  is found and fixed, append a short note to `DEBUG_LOG.md`** (symptom → how found → fix).

## 6. Run matrix (theory PDF §4.2). Same Stage 2 settings, one Stage 1 per pair, seed 0

| run | backbones | Stage 2 trains | (r_cnn, r_llm) |
|---|---|---|---|
| 0 | X only | nothing: no image, no training | – |
| T | X only | LLM LoRA, text only | (–, 8) |
| S | A+X | nothing: Stage 1 model as is | – |
| 1 | A+X | projector only | (0, 0) |
| 2 | A+X | projector + LLM LoRA | (0, 2) |
| 3 | A+X | projector + LLM LoRA | (0, 8) |
| 4 | A+X | projector + CNN LoRA | (8, 0) |
| 5 | A+X | projector + both | (4, 8) |
| 6 | A+X | projector + both | (8, 8) |
| 7 | A+X | projector + both | (16, 2) |
| 8 | B+Y | best ranks from 1–7 | best |
| submitted | A+X | best of 1–7 | best |

Order: tests pass → cache features → Stage 1 (A+X) → Runs 0, S → array-launch T, 1–7 → Stage 1 (B+Y) → Run 8 → export best.
**As soon as any Stage 2 run finishes cleanly, export it and build a valid `submission.zip`** (safety net), then replace
it with the best run later.

## 7. PACE (SLURM) conventions

- Never run training on a login node. Use `salloc` for debugging and `sbatch` for runs. Job scripts go in `slurm/`.
- Put the HF cache, feature cache and checkpoints in **scratch**, not home: `export HF_HOME=$SCRATCH_DIR/hf`,
  `CACHE_DIR=$SCRATCH_DIR/hw4_cache`. Find the scratch path with `pace-quota`.
- Download models and datasets once (interactive job), then set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` in
  batch jobs so they never depend on network access.
- Request a bf16 GPU (`--gres=gpu:A100:1`, `H100` or `L40S`. Check what's available with `sinfo` / `pace-check-queue`).
  Use 1 GPU, ~8 CPUs and ~32–64 GB RAM per job. Time limit: 1 h per Stage 2 run without CNN LoRA, 2 h with.
- Launch T and Runs 1–7 as one **job array** (`--array=0-7`) mapping index → run config, so they run in parallel.
- Job logs go to `logs/%x_%A_%a.out`. Check with `squeue -u $USER`. Make jobs resumable (save a checkpoint each epoch).

## 8. Before building the zip (checklist)

1. `pytest public_tests -v`. All tests pass, **including `test_smoke.py`**, once `model_config.json` + both
   `.safetensors` files are in the folder.
2. Unzip into an empty folder, run `HW4_SUBMISSION_DIR=<that folder> pytest public_tests -v` on CPU and check the
   per-question predict time printed by the smoke test.
3. Weights are fp16, the zip is < 30 MB and flat, and saved params ≤ 10M.
4. `grep -rnE "peft|trl|Trainer|lightning|deepspeed|unsloth" *.py` returns nothing.
5. No reference to the `test` split, `lecture` or `solution` in any data path.
6. `README.md` lists the exact commands for Stage 1 (both pairs), every run and the export of the submitted model.

## 9. Working style

- Be brief. Finish one component, run its tests, then move on.
- Don't refactor working code under time pressure. Don't add features the spec doesn't ask for.
- If a decision in §2 turns out to be unworkable (OOM, too slow, over the param cap), stop and ask before changing it.
  It affects every run in the report.
