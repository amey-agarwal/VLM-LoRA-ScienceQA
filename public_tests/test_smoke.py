"""Your trained submission: the autograder's 0-point checks, then load_model + predict on the 5 bundled validation
questions (CPU). Skipped until model_config.json and both .safetensors files are in the submission folder.

The first run downloads your two pretrained backbones into the Hugging Face / timm cache.
"""

import json
import time

import pytest
from conftest import SUBMISSION_DIR
from safetensors.torch import load_file

WEIGHTS = ["projector.safetensors", "lora_adapters.safetensors"]
READY = all((SUBMISSION_DIR / f).is_file() for f in ["model_config.json", *WEIGHTS])
pytestmark = pytest.mark.skipif(not READY, reason="no trained submission yet (model_config.json + 2 .safetensors)")

VISION_MENU = {"resnet50d", "convnext_small.fb_in22k", "convnext_base.fb_in22k"}
LLM_MENU = {"HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0"}
MAX_PARAMS, MAX_MB, MAX_RANK = 10_000_000, 30, 64
MAX_SECONDS_PER_QUESTION = 10.0  # generous locally; the autograder's budget is in predict's docstring (vlm.py)


def test_config_uses_menu_backbones():
    cfg = json.loads((SUBMISSION_DIR / "model_config.json").read_text())
    assert cfg["vision_backbone_name"] in VISION_MENU and cfg["llm_backbone_name"] in LLM_MENU


def test_parameter_cap_size_and_rank():
    tensors = {f: load_file(str(SUBMISSION_DIR / f)) for f in WEIGHTS}
    n = sum(v.numel() for d in tensors.values() for v in d.values())
    assert n <= MAX_PARAMS, f"{n:,} saved parameters (cap {MAX_PARAMS:,})"
    mb = sum((SUBMISSION_DIR / f).stat().st_size for f in WEIGHTS) / 1e6
    assert mb < MAX_MB, f"weights are {mb:.1f} MB (the whole zip must be under {MAX_MB} MB); save them in fp16"
    too_big = [k for k, v in tensors["lora_adapters.safetensors"].items() if min(v.shape) > MAX_RANK]
    assert not too_big, f"LoRA tensors with no dimension <= {MAX_RANK}: {too_big[:3]}"


def test_load_model_and_predict_on_cpu(examples):
    from vlm import load_model, predict

    start = time.time()
    model = load_model(str(SUBMISSION_DIR), device="cpu")
    load_seconds = time.time() - start
    start = time.time()
    preds = predict(model, [e["image"] for e in examples], [e["question"] for e in examples],
                    [e["choices"] for e in examples], [e["hint"] for e in examples])
    per_question = (time.time() - start) / len(examples)
    assert isinstance(preds, list) and len(preds) == len(examples)
    print(f"\nload_model {load_seconds:.1f} s, predict {per_question:.2f} s / question")
    for p, e in zip(preds, examples):
        assert p in "ABCDE"[:len(e["choices"])], f"{p!r} is not a valid letter for {len(e['choices'])} choices"
        print(f"  {e['question'][:60]!r:64} -> {p} (answer {'ABCDE'[e['answer']]})")
    assert per_question <= MAX_SECONDS_PER_QUESTION, f"predict is too slow: {per_question:.1f} s per question"
