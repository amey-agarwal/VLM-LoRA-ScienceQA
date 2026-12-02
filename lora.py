"""
Low-Rank Adaptation (LoRA) for nn.Linear and nn.Conv2d (incl. grouped / depthwise), written in plain PyTorch.
"""

import math
from typing import Dict, List

import torch
import torch.nn as nn

LORA_PARAM_NAMES = ("lora_A", "lora_B")


def _init_lora(layer: nn.Module, base_layer: nn.Module, r: int, alpha: float, dropout: float,
               in_dim: int, out_dim: int) -> None:
    """Shared setup: keep + freeze the base layer and create (r, in_dim) / (out_dim, r) factors."""
    if r < 0:
        raise ValueError(f"LoRA rank must be >= 0, got {r}")
    layer.base_layer = base_layer
    for p in base_layer.parameters():
        p.requires_grad_(False)
    layer.r = int(r)
    layer.alpha = float(alpha)
    layer.scaling = float(alpha) / r if r > 0 else 0.0
    layer.merged = False
    layer.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    if r > 0:
        w = base_layer.weight
        layer.lora_A = nn.Parameter(torch.empty(r, in_dim, device=w.device, dtype=w.dtype))
        layer.lora_B = nn.Parameter(torch.zeros(out_dim, r, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(layer.lora_A, a=math.sqrt(5))
    else:
        layer.lora_A = None
        layer.lora_B = None


class _LoRAMixin:
    """merge / unmerge shared by both layer types (ΔW = scaling * (B @ A) reshaped to the kernel)."""

    def delta_weight(self) -> torch.Tensor:
        w = self.base_layer.weight
        return (self.scaling * (self.lora_B @ self.lora_A)).view(w.shape).to(w.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        if self.r == 0 or self.merged:
            return
        self.base_layer.weight.add_(self.delta_weight())
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.r == 0 or not self.merged:
            return
        self.base_layer.weight.sub_(self.delta_weight())
        self.merged = False


class LoRALinear(_LoRAMixin, nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        """h = W_0 x + b + (alpha / r) * B(A(dropout(x)))"""
        super().__init__()
        _init_lora(self, base_layer, r, alpha, dropout, base_layer.in_features, base_layer.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.r == 0 or self.merged:
            return out
        h = self.dropout(x)
        if not torch.is_autocast_enabled(h.device.type):
            h = h.to(self.lora_A.dtype)
        lora = (h @ self.lora_A.T) @ self.lora_B.T  # never materialize B @ A
        return out + (self.scaling * lora).to(out.dtype)


class LoRAConv2d(_LoRAMixin, nn.Module):
    def __init__(self, base_layer: nn.Conv2d, r: int, alpha: float, dropout: float = 0.0):
        """Low-rank update of the kernel (out, in // groups, kH, kW); works for grouped / depthwise convs."""
        super().__init__()
        kh, kw = base_layer.kernel_size
        in_dim = base_layer.in_channels // base_layer.groups * kh * kw
        _init_lora(self, base_layer, r, alpha, dropout, in_dim, base_layer.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.r == 0 or self.merged:
            return out
        h = self.dropout(x)
        delta = self.scaling * (self.lora_B @ self.lora_A).view(self.base_layer.weight.shape)
        if not torch.is_autocast_enabled(h.device.type):
            h = h.to(delta.dtype)
        # Same stride / padding / dilation / groups / padding_mode as the base conv, no bias on the LoRA path.
        lora = self.base_layer._conv_forward(h, delta, None)
        return out + lora.to(out.dtype)


def _matches(name: str, targets: List[str]) -> bool:
    return any(name == t or name.endswith("." + t) for t in targets)


def inject_lora(model: nn.Module, target_modules: List[str], r: int, alpha: float, dropout: float = 0.0) -> nn.Module:
    """Freezes all of `model`'s params, then wraps every matching nn.Linear / nn.Conv2d in place. Returns `model`."""
    for p in model.parameters():
        p.requires_grad_(False)
    to_wrap = [(name, m) for name, m in model.named_modules()
               if name and isinstance(m, (nn.Linear, nn.Conv2d)) and _matches(name, target_modules)]
    for name, module in to_wrap:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapper = LoRALinear if isinstance(module, nn.Linear) else LoRAConv2d
        setattr(parent, child, wrapper(module, r=r, alpha=alpha, dropout=dropout))
    return model


def _lora_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, (LoRALinear, LoRAConv2d))]


def merge_lora_weights(model: nn.Module) -> None:
    for m in _lora_layers(model):
        m.merge()


def unmerge_lora_weights(model: nn.Module) -> None:
    for m in _lora_layers(model):
        m.unmerge()


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Only the lora_A / lora_B tensors, keyed as in model.state_dict()."""
    return {k: v for k, v in model.state_dict().items() if k.rpartition(".")[2] in LORA_PARAM_NAMES}


@torch.no_grad()
def load_lora_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor], strict: bool = True) -> None:
    """Copies LoRA tensors into a model with the same LoRA config (dtype converted on copy)."""
    params = {k: p for k, p in model.named_parameters() if k.rpartition(".")[2] in LORA_PARAM_NAMES}
    if strict:
        missing = sorted(set(params) - set(state_dict))
        unexpected = sorted(set(state_dict) - set(params))
        if missing:
            raise KeyError(f"missing LoRA keys: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        if unexpected:
            raise RuntimeError(f"unexpected LoRA keys: {unexpected[:5]}{' ...' if len(unexpected) > 5 else ''}")
    for k, v in state_dict.items():
        if k not in params:
            continue
        p = params[k]
        if tuple(p.shape) != tuple(v.shape):
            raise RuntimeError(f"shape mismatch for {k}: model {tuple(p.shape)} vs state_dict {tuple(v.shape)}")
        p.copy_(v.to(device=p.device, dtype=p.dtype))
