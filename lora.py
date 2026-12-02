"""
Starter contract for Low-Rank Adaptation (LoRA)  ->  submit as `lora.py`.

The autograder's unit tests call every name, attribute and signature below. Do NOT import `peft`, `trl`,
HF `Trainer`/`SFTTrainer`, Lightning, DeepSpeed or unsloth anywhere in your submission.
"""

import torch
import torch.nn as nn
from typing import Dict, List


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        """
        h = W_0 x + b + (alpha / r) * B(A(dropout(x)))

        - Keep the layer as `self.base_layer`, with its weight and bias frozen.
        - `r < 0` raises `ValueError`. `r == 0`: no LoRA parameters; `forward` is `base_layer(x)` and
          merge/unmerge do nothing.
        - `r > 0`: `self.lora_A` `(r, in_features)` random (e.g. Kaiming-uniform), `self.lora_B` `(out_features, r)`
          zeros, both `nn.Parameter`. Store `self.r`, `self.alpha`, `self.scaling = alpha / r`, `self.merged = False`.
        - Dropout applies to the LoRA path's input only.
        """
        super().__init__()
        raise NotImplementedError("Implement LoRALinear.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`base_layer(x)` if merged (or r == 0), else `base_layer(x) + scaling * dropout(x) @ lora_A.T @ lora_B.T`.
        Never build the dense `B @ A` here (tested)."""
        raise NotImplementedError("Implement LoRALinear.forward")

    def merge(self) -> None:
        """Adds `scaling * B @ A` to `base_layer.weight` in place and sets `merged = True`; a no-op if already merged.
        Outputs must match the unmerged ones within 1e-5 (float32)."""
        raise NotImplementedError("Implement LoRALinear.merge")

    def unmerge(self) -> None:
        """Undoes `merge` in place and sets `merged = False`; a no-op if not merged."""
        raise NotImplementedError("Implement LoRALinear.unmerge")


class LoRAConv2d(nn.Module):
    def __init__(self, base_layer: nn.Conv2d, r: int, alpha: float, dropout: float = 0.0):
        """
        A low-rank update of the kernel `(out_channels, in_channels // groups, kH, kW)`, including grouped and depthwise
        convolutions (e.g. ConvNeXt's `conv_dw`).

        - The same rules as `LoRALinear` (`base_layer`, freezing, ranks, `scaling`, dropout, `merged`).
        - `self.lora_A` `(r, in_channels // groups * kH * kW)` random, `self.lora_B` `(out_channels, r)` zeros, so
          ΔW = (B @ A).view(kernel shape) = 0 at initialization.
        """
        super().__init__()
        raise NotImplementedError("Implement LoRAConv2d.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Equals a convolution with kernel `W_0 + scaling * ΔW` (plus the base bias), with the base layer's stride,
        padding, dilation and groups."""
        raise NotImplementedError("Implement LoRAConv2d.forward")

    def merge(self) -> None:
        """Adds `scaling * ΔW` to `base_layer.weight` in place and sets `merged = True`; a no-op if already merged."""
        raise NotImplementedError("Implement LoRAConv2d.merge")

    def unmerge(self) -> None:
        """Undoes `merge` in place and sets `merged = False`; a no-op if not merged."""
        raise NotImplementedError("Implement LoRAConv2d.unmerge")


def inject_lora(model: nn.Module, target_modules: List[str], r: int, alpha: float, dropout: float = 0.0) -> nn.Module:
    """
    Freezes all of `model`'s parameters, then replaces every `nn.Linear` / `nn.Conv2d` whose qualified name equals a
    target or ends with "." + target by `LoRALinear` / `LoRAConv2d`. Returns `model` (modified in place).

    "q_proj" matches "model.layers.3.self_attn.q_proj" and "mlp.fc1" matches "blocks.0.mlp.fc1"; "q_proj" does not
    match "q_proj_extra", and "proj" does not match "q_proj". Other module types are left unchanged. Call it on a
    backbone (or part of one), never on the whole VLM, so the projector stays trainable.
    """
    raise NotImplementedError("Implement inject_lora")


def merge_lora_weights(model: nn.Module) -> None:
    """Calls `.merge()` on every `LoRALinear` / `LoRAConv2d` in `model`."""
    raise NotImplementedError("Implement merge_lora_weights")


def unmerge_lora_weights(model: nn.Module) -> None:
    """Calls `.unmerge()` on every `LoRALinear` / `LoRAConv2d` in `model`."""
    raise NotImplementedError("Implement unmerge_lora_weights")


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Only the `lora_A` / `lora_B` tensors, keyed as in `model.state_dict()` (on a `CustomVLM`, keys start with
    `vision.` or `llm.`). Saved as `lora_adapters.safetensors`."""
    raise NotImplementedError("Implement get_lora_state_dict")


def load_lora_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor], strict: bool = True) -> None:
    """Copies `get_lora_state_dict` tensors into a model with the same LoRA configuration, converting dtype.
    `strict=True`: a missing or unexpected key raises `KeyError` / `RuntimeError`; `strict=False` loads the matching
    keys only."""
    raise NotImplementedError("Implement load_lora_state_dict")
