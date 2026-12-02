"""
Starter contract for the CNN + LLM vision-language model  ->  submit as `vlm.py`.

The unit tests use `CustomVLM` and `VLMDataCollator`; the performance stage calls `load_model` and `predict`.
Every name, signature and attribute below is tested.
"""

import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional

ALLOWED_VISION_BACKBONES = [
    "resnet50d",                 # timm weights: resnet50d.ra2_in1k   (BatchNorm)
    "convnext_small.fb_in22k",
    "convnext_base.fb_in22k",
]

ALLOWED_LLM_BACKBONES = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]

MAX_TRAINABLE_PARAMS = 10_000_000  # projector (+ LayerNorm) + pos_embed + all LoRA factors


class CustomVLM(nn.Module):
    def __init__(
        self,
        vision_backbone_name: str,
        llm_backbone_name: str,
        lora_config: Optional[Dict[str, Any]] = None,
        pretrained_backbone: bool = True,
        projector_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            lora_config: `model_config.json["lora_config"]`, or None for no LoRA. The vision entry may name a
                         `submodule` (e.g. "stages.3"); omitted or "" = the whole backbone.
            pretrained_backbone: False builds random backbones (the unit tests use this).
            projector_config: {"layernorm": bool, "hidden_dim": int}; default {"layernorm": True, "hidden_dim": D_llm}.

        Attributes (tested):
        - `self.vision = timm.create_model(name, pretrained=..., num_classes=0, global_pool="")`, so that
          `forward_features` returns `(B, C_vis, 7, 7)` at 224 px.
        - `self.llm` (`AutoModelForCausalLM`) and `self.tokenizer`.
        - `self.pos_embed`: `nn.Parameter` `(1, N_vis, C_vis)`.
        - `self.projector`: [LayerNorm(C_vis)] -> Linear(C_vis, H) -> GELU -> Linear(H, D_llm), D_llm = llm hidden size.
        - `self.image_processor`: PIL image -> FloatTensor `(3, 224, 224)`: resize the whole image (no crop), normalize
          with the backbone's mean / std. `predict` must preprocess the same way.

        Both backbones are frozen; `pos_embed` and `projector` train. With `lora_config`, call `inject_lora` on
        `self.llm` and on `self.vision.get_submodule(submodule)`. `self.vision` stays in eval mode at all times
        (override `train()`).
        """
        super().__init__()
        raise NotImplementedError("Implement CustomVLM.__init__")

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """`(B, 3, 224, 224)` -> `vision.forward_features` -> flatten to `(B, N_vis, C_vis)` -> `+ pos_embed` ->
        `projector` -> `(B, N_vis, D_llm)` in the LLM's dtype."""
        raise NotImplementedError("Implement CustomVLM.encode_images")

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Puts `encode_images(pixel_values)` before the text embeddings: `inputs_embeds (B, N_vis + L, D_llm)`. Prepends
        ones `(B, N_vis)` to `attention_mask` and, if given, `-100` `(B, N_vis)` to `labels (B, L)`.

        Returns {"logits": `(B, N_vis + L, vocab)`, "loss": scalar if `labels` is given, else None}.
        """
        raise NotImplementedError("Implement CustomVLM.forward")

    def get_projector_state_dict(self) -> Dict[str, torch.Tensor]:
        """Only `pos_embed` and the projector (keys "pos_embed" and "projector.*"), for `projector.safetensors`."""
        raise NotImplementedError("Implement CustomVLM.get_projector_state_dict")


class VLMDataCollator:
    def __init__(self, tokenizer: Any, image_processor: Any, max_length: int = 512, padding_side: str = "right"):
        """
        Examples are dicts with "image" (PIL), "question", "choices" (list), "hint" (may be "") and, for training,
        "answer" (index into choices). Never use "lecture" or "solution".

        - `image_processor`: e.g. `model.image_processor`; None = no "pixel_values" (text-only batches).
        - The prompt holds the hint (if any), the question and the choices labelled (A), (B), ...
        - The target is the correct option's TEXT (not its letter) + EOS.
        - `labels`: -100 everywhere except the target tokens and EOS.
        - Over `max_length` tokens: shorten the hint, never the question or the choices.
        """
        raise NotImplementedError("Implement VLMDataCollator.__init__")

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Returns "pixel_values" `(B, 3, 224, 224)`, "input_ids" and "attention_mask" `(B, L)`, and "labels" `(B, L)`
        when the examples carry "answer"."""
        raise NotImplementedError("Implement VLMDataCollator.__call__")


# ----------------------------------------------------------------------------------------------------------------
# Autograder entry points
# ----------------------------------------------------------------------------------------------------------------

def load_model(submission_dir: str, device: str = "cpu") -> CustomVLM:
    """
    Rebuilds your model from `model_config.json`, `projector.safetensors` and `lora_adapters.safetensors` in
    `submission_dir`: `CustomVLM(..., pretrained_backbone=True)` (the backbones load by name from the offline cache),
    then the projector and `load_lora_state_dict`, then `merge_lora_weights`. Returns it on `device` in eval mode.
    """
    raise NotImplementedError("Implement load_model")


@torch.inference_mode()
def predict(
    model: CustomVLM,
    images: List[Any],
    questions: List[str],
    choices: List[List[str]],
    hints: List[str],
) -> List[str]:
    """
    Up to 16 questions (RGB PIL images of any size; a hint may be ""), on CPU. Returns one letter per question
    ("A" = choices[0]): the option whose text + EOS has the highest mean log-probability given the image and prompt,
    averaged over exactly the tokens your collator labels when that option is the answer.

    Speed matters: the autograder answers 800 questions in 33 minutes on 4 CPU cores, and questions not reached
    count as wrong. A question's options share its image and prompt, so run those once and reuse their KV cache.
    """
    raise NotImplementedError("Implement predict")
