"""Public tests for lora.py. The hidden tests check the same behaviour with other shapes, values and edge cases."""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from conftest import randomize_lora

from lora import (LoRAConv2d, LoRALinear, get_lora_state_dict, inject_lora, load_lora_state_dict, merge_lora_weights,
                  unmerge_lora_weights)

ATOL = dict(atol=1e-5, rtol=1e-5)


def delta(layer):
    """scaling * B @ A, reshaped to the base weight's shape."""
    return layer.scaling * (layer.lora_B @ layer.lora_A).view_as(layer.base_layer.weight)


# ---------------------------------------------------------------- LoRALinear

def test_lora_linear_init():
    torch.manual_seed(0)
    base = nn.Linear(12, 7)
    layer = LoRALinear(base, r=3, alpha=6)
    assert layer.base_layer is base
    assert tuple(layer.lora_A.shape) == (3, 12) and tuple(layer.lora_B.shape) == (7, 3)
    assert torch.all(layer.lora_B == 0), "lora_B must start at zero"
    assert layer.lora_A.abs().sum() > 0, "lora_A must start random, not zero"
    assert math.isclose(layer.scaling, 2.0) and layer.merged is False
    x = torch.randn(5, 12)
    torch.testing.assert_close(layer(x), base(x))  # ΔW = 0 at initialization


def test_lora_linear_forward_formula():
    torch.manual_seed(0)
    base = nn.Linear(12, 7)
    layer = LoRALinear(base, r=3, alpha=6)
    randomize_lora(layer)
    x = torch.randn(2, 4, 12)  # extra leading dimensions must work
    expected = x @ base.weight.T + base.bias + 2.0 * (x @ layer.lora_A.T @ layer.lora_B.T)
    torch.testing.assert_close(layer(x), expected, **ATOL)


def test_lora_linear_only_lora_trains():
    torch.manual_seed(0)
    base = nn.Linear(12, 7)
    layer = LoRALinear(base, r=3, alpha=6)
    randomize_lora(layer)
    assert {n for n, p in layer.named_parameters() if p.requires_grad} == {"lora_A", "lora_B"}
    layer(torch.randn(5, 12)).pow(2).sum().backward()
    assert base.weight.grad is None and base.bias.grad is None, "the base layer must be frozen"
    assert layer.lora_A.grad is not None and layer.lora_B.grad is not None


def test_lora_linear_merge_unmerge():
    torch.manual_seed(0)
    base = nn.Linear(12, 7)
    w0 = base.weight.detach().clone()
    layer = LoRALinear(base, r=4, alpha=8)
    randomize_lora(layer)
    x = torch.randn(5, 12)
    out = layer(x).detach()
    layer.merge()
    assert layer.merged is True
    torch.testing.assert_close(base.weight.detach(), w0 + delta(layer).detach(), **ATOL)  # in place
    torch.testing.assert_close(layer(x).detach(), out, **ATOL)
    layer.merge()  # a second merge does nothing
    torch.testing.assert_close(layer(x).detach(), out, **ATOL)
    layer.unmerge()
    assert layer.merged is False
    torch.testing.assert_close(base.weight.detach(), w0, **ATOL)
    torch.testing.assert_close(layer(x).detach(), out, **ATOL)


def test_lora_rank_zero_and_negative():
    base = nn.Linear(6, 4)
    layer = LoRALinear(base, r=0, alpha=1)
    assert not [p for p in layer.parameters() if p.requires_grad], "r = 0 must create no LoRA parameters"
    x = torch.randn(3, 6)
    torch.testing.assert_close(layer(x), base(x))
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(6, 4), r=-1, alpha=1)


# ---------------------------------------------------------------- LoRAConv2d

def test_lora_conv_shapes_and_forward():
    torch.manual_seed(0)
    base = nn.Conv2d(4, 6, kernel_size=3, padding=1)
    layer = LoRAConv2d(base, r=2, alpha=4)
    assert tuple(layer.lora_A.shape) == (2, 4 * 3 * 3) and tuple(layer.lora_B.shape) == (6, 2)
    x = torch.randn(2, 4, 9, 9)
    torch.testing.assert_close(layer(x), base(x))  # ΔW = 0 at initialization
    randomize_lora(layer)
    expected = F.conv2d(x, base.weight + delta(layer), base.bias, padding=1)
    torch.testing.assert_close(layer(x), expected, **ATOL)


def test_lora_conv_depthwise_merge():
    """ConvNeXt's conv_dw: a depthwise 7x7 convolution (groups = channels)."""
    torch.manual_seed(0)
    base = nn.Conv2d(8, 8, kernel_size=7, padding=3, groups=8)
    layer = LoRAConv2d(base, r=2, alpha=2)
    assert tuple(layer.lora_A.shape) == (2, 1 * 7 * 7) and tuple(layer.lora_B.shape) == (8, 2)
    randomize_lora(layer)
    x = torch.randn(2, 8, 10, 10)
    expected = F.conv2d(x, base.weight + delta(layer), base.bias, padding=3, groups=8)
    torch.testing.assert_close(layer(x), expected, **ATOL)
    layer.merge()
    torch.testing.assert_close(layer(x), expected, **ATOL)
    layer.unmerge()
    torch.testing.assert_close(layer(x), expected, **ATOL)


# ---------------------------------------------------------------- inject_lora and state dicts

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.q_proj_extra = nn.Linear(8, 8)
        self.proj = nn.Linear(8, 8)
        self.conv = nn.Conv2d(3, 3, 1)


def toy_model():
    torch.manual_seed(0)
    return nn.Sequential(Block(), Block())


def test_inject_lora_path_suffix_matching():
    model = toy_model()
    out = inject_lora(model, ["q_proj", "conv"], r=2, alpha=4)
    assert out is model
    for block in model:
        assert isinstance(block.q_proj, LoRALinear) and isinstance(block.conv, LoRAConv2d)
        assert type(block.q_proj_extra) is nn.Linear, '"q_proj" must not match "q_proj_extra"'
        assert type(block.proj) is nn.Linear, '"proj" must not match "q_proj"'
    trainable = {n.rpartition(".")[2] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}, f"inject_lora must freeze everything else: {trainable}"


def test_lora_state_dict_round_trip():
    model = inject_lora(toy_model(), ["q_proj", "conv"], r=2, alpha=4)
    randomize_lora(model, seed=1)
    sd = get_lora_state_dict(model)
    assert sd and all(k.rpartition(".")[2] in ("lora_A", "lora_B") for k in sd), f"only LoRA factors: {list(sd)}"
    fresh = inject_lora(toy_model(), ["q_proj", "conv"], r=2, alpha=4)
    load_lora_state_dict(fresh, sd)
    for k, v in get_lora_state_dict(fresh).items():
        torch.testing.assert_close(v, sd[k])
    with pytest.raises((KeyError, RuntimeError)):
        load_lora_state_dict(fresh, {k: v for k, v in list(sd.items())[1:]}, strict=True)


def test_merge_and_unmerge_whole_model():
    model = inject_lora(toy_model(), ["q_proj", "proj"], r=2, alpha=4)
    randomize_lora(model, seed=2)
    x = torch.randn(3, 8)
    out = model[1].q_proj(model[0].proj(x)).detach()
    merge_lora_weights(model)
    assert all(m.merged for m in model.modules() if isinstance(m, LoRALinear))
    torch.testing.assert_close(model[1].q_proj(model[0].proj(x)).detach(), out, **ATOL)
    unmerge_lora_weights(model)
    assert not any(m.merged for m in model.modules() if isinstance(m, LoRALinear))
    torch.testing.assert_close(model[1].q_proj(model[0].proj(x)).detach(), out, **ATOL)
