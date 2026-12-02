"""Shared setup for the HW4 public tests (CPU only).

Run from the folder that holds your lora.py / vlm.py:
    pytest public_tests -v
or point the tests at another folder:
    HW4_SUBMISSION_DIR=/path/to/your/code pytest public_tests -v

The VLM tests build a randomly initialized convnext_small + SmolLM2-135M (`pretrained_backbone=False`). The first
run downloads SmolLM2-135M's config and tokenizer (a few MB) into the Hugging Face cache.
"""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

SUBMISSION_DIR = Path(os.environ.get("HW4_SUBMISSION_DIR", Path(__file__).resolve().parent.parent)).resolve()
sys.path.insert(0, str(SUBMISSION_DIR))

ASSETS = Path(__file__).resolve().parent / "assets"
VISION = "convnext_small.fb_in22k"
LLM = "HuggingFaceTB/SmolLM2-135M-Instruct"
CNN_TARGETS = ["mlp.fc1", "mlp.fc2", "conv_dw"]
LLM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_PARAM_NAMES = ("lora_A", "lora_B")


def lora_config(r_cnn: int, r_llm: int, submodule: str | None = None) -> dict:
    vision = {"enabled": r_cnn > 0, "r": r_cnn, "alpha": 2.0 * r_cnn, "dropout": 0.0, "target_modules": CNN_TARGETS}
    if submodule:
        vision["submodule"] = submodule
    return {"vision": vision,
            "llm": {"enabled": r_llm > 0, "r": r_llm, "alpha": 2.0 * r_llm, "dropout": 0.0,
                    "target_modules": LLM_TARGETS}}


def randomize_lora(model: torch.nn.Module, seed: int = 0, scale: float = 0.1) -> None:
    """Give every lora_A / lora_B a random nonzero value (B starts at zero, which hides bugs)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.rpartition(".")[2] in LORA_PARAM_NAMES:
                p.copy_(torch.randn(p.shape, generator=gen) * scale)


def build_vlm(r_cnn: int = 2, r_llm: int = 2, seed: int = 0, **kwargs):
    """Random-weight convnext_small + SmolLM2-135M with nonzero LoRA factors, in fp32 and eval mode."""
    from vlm import CustomVLM

    torch.manual_seed(seed)
    model = CustomVLM(VISION, LLM, lora_config=lora_config(r_cnn, r_llm, kwargs.pop("submodule", None)),
                      pretrained_backbone=False, **kwargs)
    randomize_lora(model, seed=seed)
    return model.float().eval()


def load_examples() -> list[dict]:
    """The 5 bundled ScienceQA validation questions (with their PIL images)."""
    from PIL import Image

    examples = json.loads((ASSETS / "examples.json").read_text())
    for ex in examples:
        ex["image"] = Image.open(ASSETS / ex["image"]).convert("RGB")
    return examples


@pytest.fixture(scope="session")
def examples():
    return load_examples()


@pytest.fixture(scope="session")
def vlm():
    """Shared random model. Tests that change its mode or merge it must restore it."""
    return build_vlm()
