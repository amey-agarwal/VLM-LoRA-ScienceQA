"""
CNN (timm) + causal LLM (HF) vision-language model with LoRA, for ScienceQA multiple choice.

The unit tests use `CustomVLM` and `VLMDataCollator`; the performance stage calls `load_model` and `predict`.
"""

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from lora import inject_lora, load_lora_state_dict, merge_lora_weights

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
IMAGE_SIZE = 224
LETTERS = "ABCDEFGHIJ"


# ----------------------------------------------------------------------------------------------------------------
# Image preprocessing
# ----------------------------------------------------------------------------------------------------------------

class ImageProcessor:
    """PIL image -> (3, 224, 224) float tensor: RGB, resize the whole image (no crop), normalize. Picklable."""

    def __init__(self, mean, std, size: int = IMAGE_SIZE):
        self.size = size
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy((arr - self.mean) / self.std)


# ----------------------------------------------------------------------------------------------------------------
# Prompt construction (shared by the collator and predict so training and scoring see identical tokens)
# ----------------------------------------------------------------------------------------------------------------

def build_user_text(question: str, choices: List[str], hint: str) -> str:
    lines = []
    if hint and hint.strip():
        lines.append(f"Context: {hint.strip()}")
    lines.append(f"Question: {question}")
    lines.append("Options: " + " ".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices)))
    lines.append("Answer with the option's text.")
    return "\n".join(lines)


def _prompt_ids_from_text(tokenizer, text: str) -> List[int]:
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                 add_generation_prompt=True)
        return tokenizer(rendered, add_special_tokens=False)["input_ids"]
    return tokenizer(text + "\nAnswer: ", add_special_tokens=True)["input_ids"]


def encode_prompt(tokenizer, question: str, choices: List[str], hint: str, budget: int) -> List[int]:
    """Prompt token ids that fit in `budget` tokens, shortening only the hint."""
    hint = hint or ""
    ids = _prompt_ids_from_text(tokenizer, build_user_text(question, choices, hint))
    if len(ids) <= budget or not hint.strip():
        return ids
    hint_ids = tokenizer(hint.strip(), add_special_tokens=False)["input_ids"]
    keep = len(hint_ids)
    while len(ids) > budget and keep > 0:
        keep = max(0, keep - (len(ids) - budget))
        short_hint = tokenizer.decode(hint_ids[:keep]) if keep > 0 else ""
        ids = _prompt_ids_from_text(tokenizer, build_user_text(question, choices, short_hint))
    return ids


def encode_target(tokenizer, answer_text: str) -> List[int]:
    """The option's text + EOS: exactly the tokens that carry labels."""
    return tokenizer(str(answer_text).strip(), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]


# ----------------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------------

class CustomVLM(nn.Module):
    def __init__(
        self,
        vision_backbone_name: str,
        llm_backbone_name: str,
        lora_config: Optional[Dict[str, Any]] = None,
        pretrained_backbone: bool = True,
        projector_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.vision_backbone_name = vision_backbone_name
        self.llm_backbone_name = llm_backbone_name

        # Vision backbone (frozen, always eval).
        self.vision = timm.create_model(vision_backbone_name, pretrained=pretrained_backbone, num_classes=0,
                                        global_pool="")
        for p in self.vision.parameters():
            p.requires_grad_(False)
        c_vis = self.vision.num_features
        reduction = self.vision.feature_info[-1]["reduction"]
        n_vis = (IMAGE_SIZE // reduction) ** 2
        data_cfg = timm.data.resolve_data_config({}, model=self.vision)
        self.image_processor = ImageProcessor(data_cfg["mean"], data_cfg["std"])

        # LLM (frozen) + tokenizer.
        self.tokenizer = AutoTokenizer.from_pretrained(llm_backbone_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if pretrained_backbone:
            self.llm = AutoModelForCausalLM.from_pretrained(llm_backbone_name, dtype=torch.float32)
        else:
            self.llm = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(llm_backbone_name),
                                                        dtype=torch.float32)
        for p in self.llm.parameters():
            p.requires_grad_(False)
        d_llm = self.llm.config.hidden_size

        # Trainable connector.
        projector_config = projector_config or {}
        hidden = projector_config.get("hidden_dim") or d_llm
        self.pos_embed = nn.Parameter(torch.zeros(1, n_vis, c_vis))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layers = [nn.LayerNorm(c_vis)] if projector_config.get("layernorm", True) else []
        layers += [nn.Linear(c_vis, hidden), nn.GELU(), nn.Linear(hidden, d_llm)]
        self.projector = nn.Sequential(*layers)

        # LoRA.
        lora_config = lora_config or {}
        llm_cfg, vis_cfg = lora_config.get("llm"), lora_config.get("vision")
        if self._lora_on(llm_cfg):
            inject_lora(self.llm, llm_cfg["target_modules"], llm_cfg["r"], llm_cfg["alpha"],
                        llm_cfg.get("dropout", 0.0))
        if self._lora_on(vis_cfg):
            target = self.vision.get_submodule(vis_cfg.get("submodule") or "")
            inject_lora(target, vis_cfg["target_modules"], vis_cfg["r"], vis_cfg["alpha"],
                        vis_cfg.get("dropout", 0.0))

        self.vision.eval()

    @staticmethod
    def _lora_on(cfg: Optional[Dict[str, Any]]) -> bool:
        return bool(cfg) and cfg.get("enabled", True) and int(cfg.get("r", 0)) > 0

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision.eval()  # frozen BN / LayerNorm stats and no CNN-LoRA dropout surprises
        return self

    def project_features(self, feats: torch.Tensor) -> torch.Tensor:
        """`(B, C_vis, h, w)` backbone features -> `(B, N_vis, D_llm)` visual tokens in the LLM's dtype."""
        tokens = feats.flatten(2).transpose(1, 2).to(self.pos_embed.dtype) + self.pos_embed
        return self.projector(tokens).to(self.llm.get_input_embeddings().weight.dtype)

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vis_dtype = next(self.vision.parameters()).dtype
        feats = self.vision.forward_features(pixel_values.to(vis_dtype))
        return self.project_features(feats)

    def forward(
        self,
        pixel_values: Optional[torch.Tensor],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        image_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """`image_features` (cached backbone outputs) may replace `pixel_values`; neither = text-only."""
        embeds = self.llm.get_input_embeddings()(input_ids)
        if image_features is not None:
            visual = self.project_features(image_features)
        elif pixel_values is not None:
            visual = self.encode_images(pixel_values)
        else:
            visual = None
        if visual is not None:
            b, n = visual.shape[:2]
            embeds = torch.cat([visual.to(embeds.dtype), embeds], dim=1)
            attention_mask = torch.cat([attention_mask.new_ones(b, n), attention_mask], dim=1)
            if labels is not None:
                labels = torch.cat([labels.new_full((b, n), -100), labels], dim=1)
        logits = self.llm(inputs_embeds=embeds, attention_mask=attention_mask).logits
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return {"logits": logits, "loss": loss}

    def get_projector_state_dict(self) -> Dict[str, torch.Tensor]:
        sd = {"pos_embed": self.pos_embed.detach()}
        sd.update({f"projector.{k}": v for k, v in self.projector.state_dict().items()})
        return sd


# ----------------------------------------------------------------------------------------------------------------
# Collator
# ----------------------------------------------------------------------------------------------------------------

class VLMDataCollator:
    def __init__(self, tokenizer: Any, image_processor: Any, max_length: int = 512, padding_side: str = "right"):
        """Examples: "image", "question", "choices", "hint" and optional "answer"; no other key is read."""
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max_length
        self.padding_side = padding_side
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        has_labels = all(ex.get("answer") is not None for ex in batch)
        seqs, labs = [], []
        for ex in batch:
            choices = list(ex["choices"])
            target = encode_target(self.tokenizer, choices[ex["answer"]]) if has_labels else []
            prompt = encode_prompt(self.tokenizer, ex["question"], choices, ex.get("hint") or "",
                                   self.max_length - len(target))
            seqs.append(prompt + target)
            labs.append([-100] * len(prompt) + target)
        length = max(len(s) for s in seqs)
        ids = torch.full((len(batch), length), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), length), dtype=torch.long)
        labels = torch.full((len(batch), length), -100, dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            sl = slice(0, len(s)) if self.padding_side == "right" else slice(length - len(s), length)
            ids[i, sl] = torch.tensor(s)
            mask[i, sl] = 1
            labels[i, sl] = torch.tensor(l)
        out = {"input_ids": ids, "attention_mask": mask}
        if has_labels:
            out["labels"] = labels
        if self.image_processor is not None:
            out["pixel_values"] = torch.stack([self.image_processor(ex["image"]) for ex in batch])
        return out


# ----------------------------------------------------------------------------------------------------------------
# Autograder entry points
# ----------------------------------------------------------------------------------------------------------------

def load_model(submission_dir: str, device: str = "cpu") -> CustomVLM:
    from safetensors.torch import load_file

    with open(os.path.join(submission_dir, "model_config.json")) as f:
        cfg = json.load(f)
    model = CustomVLM(cfg["vision_backbone_name"], cfg["llm_backbone_name"], lora_config=cfg.get("lora_config"),
                      pretrained_backbone=True, projector_config=cfg.get("projector"))
    proj = load_file(os.path.join(submission_dir, "projector.safetensors"))
    with torch.no_grad():
        model.pos_embed.copy_(proj["pos_embed"].float())
    model.projector.load_state_dict({k[len("projector."):]: v.float() for k, v in proj.items()
                                     if k.startswith("projector.")}, strict=True)
    lora_path = os.path.join(submission_dir, "lora_adapters.safetensors")
    if os.path.exists(lora_path):
        load_lora_state_dict(model, load_file(lora_path), strict=True)
    merge_lora_weights(model)
    return model.float().to(device).eval()


def _expand_cache(cache, n: int):
    """Repeat a single-sequence KV cache n times along the batch dimension."""
    if n == 1:
        return cache
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(n)
        return cache
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            layer.keys = layer.keys.repeat_interleave(n, dim=0)
            layer.values = layer.values.repeat_interleave(n, dim=0)
        return cache
    return tuple((k.repeat_interleave(n, dim=0), v.repeat_interleave(n, dim=0)) for k, v in cache)


@torch.inference_mode()
def predict(
    model: CustomVLM,
    images: List[Any],
    questions: List[str],
    choices: List[List[str]],
    hints: List[str],
    max_length: int = 512,
) -> List[str]:
    """Per question: one prefix pass (image + prompt) with KV cache, then all options scored in one batch by the mean
    log-prob of option text + EOS (the collator's labelled tokens)."""
    model.eval()
    return [LETTERS[int(score_options(model, image, question, opts, hint, max_length).argmax())]
            for image, question, opts, hint in zip(images, questions, choices, hints)]


@torch.inference_mode()
def score_options(model: CustomVLM, image: Any, question: str, opts: List[str], hint: str,
                  max_length: int = 512) -> torch.Tensor:
    """Mean log-prob of each option's text + EOS given image + prompt; `image=None` = text only."""
    tok = model.tokenizer
    device = next(model.llm.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    embed = model.llm.get_input_embeddings()
    opts = list(opts)
    targets = [encode_target(tok, c) for c in opts]
    prompt = encode_prompt(tok, question, opts, hint or "", max_length - max(len(t) for t in targets))

    text = embed(torch.tensor([prompt], device=device))
    if image is not None:
        visual = model.encode_images(model.image_processor(image).unsqueeze(0).to(device))
        prefix = torch.cat([visual.to(text.dtype), text], dim=1)
    else:  # text-only baselines (Runs 0 / T)
        prefix = text
    p_len = prefix.shape[1]
    out = model.llm(inputs_embeds=prefix, attention_mask=torch.ones(1, p_len, dtype=torch.long, device=device),
                    use_cache=True, logits_to_keep=1)
    first_logp = F.log_softmax(out.logits[0, -1].float(), dim=-1)  # predicts each option's first token

    n, t_max = len(opts), max(len(t) for t in targets)
    tgt = torch.full((n, t_max), pad_id, dtype=torch.long, device=device)
    tmask = torch.zeros((n, t_max), dtype=torch.long, device=device)
    for i, t in enumerate(targets):
        tgt[i, :len(t)] = torch.tensor(t, device=device)
        tmask[i, :len(t)] = 1
    token_logp = torch.zeros((n, t_max), device=device)
    token_logp[:, 0] = first_logp[tgt[:, 0]]
    if t_max > 1:
        cache = _expand_cache(out.past_key_values, n)
        cont_ids, cont_mask = tgt[:, :-1], tmask[:, :-1]
        attn = torch.cat([torch.ones(n, p_len, dtype=torch.long, device=device), cont_mask], dim=1)
        logits = model.llm(input_ids=cont_ids, attention_mask=attn, past_key_values=cache,
                           use_cache=True).logits
        logp = F.log_softmax(logits.float(), dim=-1)
        token_logp[:, 1:] = logp.gather(-1, tgt[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (token_logp * tmask).sum(1) / tmask.sum(1)
