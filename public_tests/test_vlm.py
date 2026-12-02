"""Public tests for vlm.py on a random-weight convnext_small + SmolLM2-135M (CPU, no pretrained weights)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm import VLMDataCollator, predict

N_VIS, C_VIS, D_LLM = 49, 768, 576  # convnext_small at 224 px, SmolLM2-135M


def norm(text: str) -> str:
    return " ".join(text.split())


def collator(model, **kwargs):
    return VLMDataCollator(model.tokenizer, model.image_processor, max_length=512, padding_side="right", **kwargs)


def test_vlm_attributes_and_shapes(vlm, examples):
    for name in ("vision", "llm", "tokenizer", "image_processor", "pos_embed", "projector"):
        assert hasattr(vlm, name), f"CustomVLM needs the attribute `{name}`"
    assert isinstance(vlm.pos_embed, nn.Parameter) and tuple(vlm.pos_embed.shape) == (1, N_VIS, C_VIS)
    pixels = vlm.image_processor(examples[0]["image"])
    assert tuple(pixels.shape) == (3, 224, 224) and pixels.is_floating_point()
    with torch.no_grad():
        visual = vlm.encode_images(torch.randn(2, 3, 224, 224))
    assert tuple(visual.shape) == (2, N_VIS, D_LLM)


def test_vlm_trainable_parameters(vlm):
    names = {n for n, p in vlm.named_parameters() if p.requires_grad}
    lora = {n for n in names if n.rpartition(".")[2] in ("lora_A", "lora_B")}
    assert names == {"pos_embed"} | {n for n in names if n.startswith("projector.")} | lora, \
        f"only pos_embed, the projector and LoRA factors may train; also trainable: {sorted(names)[:5]}"
    assert any(n.startswith("vision.") for n in lora) and any(n.startswith("llm.") for n in lora)
    assert any(n.startswith("projector.") for n in names)


def test_vlm_vision_stays_in_eval_mode(vlm):
    try:
        vlm.train()
        assert vlm.llm.training, "model.train() should put the LLM (LoRA dropout) in training mode"
        assert not any(m.training for m in vlm.vision.modules()), "the vision backbone must stay in eval mode"
    finally:
        vlm.eval()


def test_collator_prompt_and_labels(vlm, examples):
    secret = "ZQXJ-SOLUTION-TEXT"
    batch = collator(vlm)([{**ex, "lecture": secret, "solution": secret} for ex in examples])
    b, length = batch["input_ids"].shape
    assert tuple(batch["pixel_values"].shape) == (b, 3, 224, 224) and b == len(examples)
    assert batch["attention_mask"].shape == batch["labels"].shape == (b, length)
    eos = vlm.tokenizer.eos_token_id
    for row, ex in enumerate(examples):
        ids = batch["input_ids"][row][batch["attention_mask"][row].bool()]
        text = norm(vlm.tokenizer.decode(ids))
        assert secret not in text, "never put `lecture` or `solution` in the prompt"
        assert norm(ex["question"]) in text and all(norm(c) in text for c in ex["choices"])
        if ex["hint"]:
            assert norm(ex["hint"]) in text, "the prompt must contain the hint when it is non-empty"
        target = batch["labels"][row][batch["labels"][row] != -100].tolist()
        assert target and target[-1] == eos, "the target must end with EOS"
        assert vlm.tokenizer.decode(target[:-1]).strip() == ex["choices"][ex["answer"]].strip(), \
            "only the correct option's text + EOS may carry labels (not its letter, not the prompt)"


def test_forward_logits_and_loss_masking(vlm, examples):
    batch = collator(vlm)(examples[:3])
    with torch.no_grad():
        out = vlm(**batch)
        no_labels = vlm(batch["pixel_values"], batch["input_ids"], batch["attention_mask"])
    logits = out["logits"]
    assert tuple(logits.shape[:2]) == (3, N_VIS + batch["input_ids"].shape[1]), "logits must be (B, 49 + L, V)"
    assert no_labels.get("loss") is None
    full = torch.cat([torch.full((3, N_VIS), -100), batch["labels"]], dim=1)  # the visual prefix is ignored
    expected = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), full[:, 1:].reshape(-1),
                               ignore_index=-100)
    torch.testing.assert_close(out["loss"].float(), expected, rtol=1e-4, atol=1e-4)


def test_projector_state_dict(vlm):
    sd = vlm.get_projector_state_dict()
    assert set(sd) == {"pos_embed"} | {f"projector.{k}" for k in vlm.projector.state_dict()}


def test_predict_returns_valid_letters(vlm, examples):
    preds = predict(vlm, [e["image"] for e in examples], [e["question"] for e in examples],
                    [e["choices"] for e in examples], [e["hint"] for e in examples])
    assert isinstance(preds, list) and len(preds) == len(examples)
    for p, e in zip(preds, examples):
        assert p in "ABCDE"[:len(e["choices"])], f"{p!r} is not a valid letter for {len(e['choices'])} choices"
