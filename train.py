"""
All training and evaluation for HW4 (plain PyTorch loop).

  python train.py cache    --vision convnext_small.fb_in22k --split {align,train,val}
  python train.py stage1   --vision ... --llm ... --out runs/stage1_<pair>
  python train.py stage2   --run-id 3 --vision ... --llm ... --stage1 runs/stage1_<pair> --r-cnn 0 --r-llm 8
  python train.py eval     --run-id S --ckpt runs/stage1_<pair>
  python train.py textonly --run-id T --llm ... --r-llm 8          (Run 0: --r-llm 0 --no-train)
  python train.py export   --ckpt runs/run_6 --out submission/

Data: ScienceQA `train` (training) and `validation` (evaluation) only, image questions only, and only the
image / question / choices / hint / answer columns.
"""

import argparse
import json
import math
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lora import get_lora_state_dict, load_lora_state_dict
from vlm import CustomVLM, VLMDataCollator, _prompt_ids_from_text, encode_target, predict

SQA_ID = "derek-thomas/ScienceQA"
SQA_FILES = {"train": "data/train-00000-of-00001-1028f23e353fbe3e.parquet",
             "val": "data/validation-00000-of-00001-6c7328ff6c84284c.parquet"}
SQA_EXPECTED = {"train": 6218, "val": 2097}
SQA_COLUMNS = ["image", "question", "choices", "hint", "answer"]
CNN_TARGETS = ["mlp.fc1", "mlp.fc2", "conv_dw"]
LLM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_DROPOUT = 0.05
DEFAULT_VISION = "convnext_small.fb_in22k"
DEFAULT_LLM = "HuggingFaceTB/SmolLM2-360M-Instruct"


# ----------------------------------------------------------------------------------------------------------------
# Utils
# ----------------------------------------------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_of() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def cache_dir() -> Path:
    d = Path(os.environ.get("CACHE_DIR", "cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def feat_path(vision: str, split: str) -> Path:
    return cache_dir() / f"{vision.replace('/', '_')}_{split}.pt"


def lora_config(r_cnn: int, r_llm: int) -> dict:
    return {"vision": {"enabled": r_cnn > 0, "r": r_cnn, "alpha": 2.0 * r_cnn, "dropout": LORA_DROPOUT,
                       "target_modules": CNN_TARGETS},
            "llm": {"enabled": r_llm > 0, "r": r_llm, "alpha": 2.0 * r_llm, "dropout": LORA_DROPOUT,
                    "target_modules": LLM_TARGETS}}


def model_config(vision: str, llm: str, r_cnn: int, r_llm: int, hidden: int) -> dict:
    return {"vision_backbone_name": vision, "llm_backbone_name": llm, "image_size": 224,
            "projector": {"layernorm": True, "hidden_dim": hidden}, "lora_config": lora_config(r_cnn, r_llm)}


def count_trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def is_map_question(q: str) -> bool:
    q = q.lower()
    return "highlighted" in q or "colony" in q


# ----------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------

def sqa_parquet(split: str) -> str:
    """Local path of this split's parquet (downloads it once; works offline afterwards)."""
    from huggingface_hub import hf_hub_download

    assert split in SQA_FILES, split
    return hf_hub_download(SQA_ID, SQA_FILES[split], repo_type="dataset")


def load_sqa(split: str, decode_images: bool = True):
    """ScienceQA `train` / `validation`, image questions only, allowed columns only. Reads the parquet directly with
    pyarrow (only SQA_COLUMNS), so no `datasets` cache is involved: identical online / offline and across jobs."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from datasets import Dataset
    from datasets import Image as HFImage

    table = pq.read_table(sqa_parquet(split), columns=SQA_COLUMNS)
    table = table.filter(pc.is_valid(table["image"]))
    ds = Dataset(table.replace_schema_metadata(None))
    assert len(ds) == SQA_EXPECTED[split], f"{split}: {len(ds)} image questions, expected {SQA_EXPECTED[split]}"
    ds = ds.cast_column("image", HFImage(decode=decode_images))
    return ds


def load_align(args):
    """LLaVA-CC3M in the LLaVA json format: [{"image": rel_path, "conversations": [{"from": "human", "value": ...},
    {"from": "gpt", "value": caption}]}, ...]. Returns a seeded random subset of `--align-n` (prompt, caption, path)."""
    with open(args.align_json) as f:
        rows = json.load(f)
    rng = random.Random(args.seed)
    rows = rng.sample(rows, min(args.align_n, len(rows)))
    out = []
    for r in rows:
        conv = r["conversations"]
        human = next(c["value"] for c in conv if c["from"] == "human")
        caption = next(c["value"] for c in conv if c["from"] == "gpt")
        prompt = human.replace("<image>", "").strip()
        out.append({"prompt": prompt, "caption": caption, "path": os.path.join(args.align_images, r["image"])})
    return out


class SQADataset(Dataset):
    """ScienceQA rows; with `feats`, the image is replaced by its cached backbone features."""

    def __init__(self, ds, feats=None, with_images=True):
        self.ds = ds if (with_images and feats is None) else ds.remove_columns("image")
        self.feats = feats

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        row = dict(self.ds[i])
        if self.feats is not None:
            row["feat"] = self.feats[i]
        return row


class FeatCollate:
    """VLMDataCollator plus stacked cached features as `image_features`."""

    def __init__(self, base: VLMDataCollator):
        self.base = base

    def __call__(self, batch):
        out = self.base(batch)
        if "feat" in batch[0]:
            out["image_features"] = torch.stack([b["feat"] for b in batch])
        return out


class AlignDataset(Dataset):
    def __init__(self, rows, feats):
        self.rows, self.feats = rows, feats

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {**self.rows[i], "feat": self.feats[i]}


class AlignCollate:
    """Stage 1: prompt = the human turn (no <image>), target = caption + EOS, with the same chat formatting."""

    def __init__(self, tokenizer, max_length=512):
        self.tok, self.max_length = tokenizer, max_length
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __call__(self, batch):
        seqs, labs = [], []
        for b in batch:
            prompt = _prompt_ids_from_text(self.tok, b["prompt"])
            target = encode_target(self.tok, b["caption"])[: self.max_length - len(prompt)]
            seqs.append(prompt + target)
            labs.append([-100] * len(prompt) + target)
        n = max(map(len, seqs))
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            ids[i, :len(s)], mask[i, :len(s)], labels[i, :len(s)] = torch.tensor(s), 1, torch.tensor(l)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels,
                "image_features": torch.stack([b["feat"] for b in batch])}


# ----------------------------------------------------------------------------------------------------------------
# Feature caching
# ----------------------------------------------------------------------------------------------------------------

@torch.inference_mode()
def cmd_cache(args):
    import timm
    from PIL import Image

    from vlm import ImageProcessor

    dev = device_of()
    vision = timm.create_model(args.vision, pretrained=True, num_classes=0, global_pool="").to(dev).eval()
    cfg = timm.data.resolve_data_config({}, model=vision)
    proc = ImageProcessor(cfg["mean"], cfg["std"])
    if args.split == "align":
        rows = load_align(args)
        load_img = lambda i: Image.open(rows[i]["path"])  # noqa: E731
        n = len(rows)
    else:
        ds = load_sqa(args.split)
        load_img = lambda i: ds[i]["image"]  # noqa: E731
        n = len(ds)

    class _Imgs(Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return proc(load_img(i))

    loader = DataLoader(_Imgs(), batch_size=64, num_workers=args.num_workers)
    feats = []
    for x in loader:
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            f = vision.forward_features(x.to(dev))
        feats.append(f.float().half().cpu())
        print(f"cached {sum(len(t) for t in feats)}/{n}", flush=True)
    out = feat_path(args.vision, args.split)
    torch.save(torch.cat(feats), out)
    print(f"saved {out}")


# ----------------------------------------------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------------------------------------------

def param_groups(model: CustomVLM, lr: float, cnn_lr: float):
    proj = [model.pos_embed] + list(model.projector.parameters())
    llm_lora = [p for n, p in model.llm.named_parameters() if p.requires_grad]
    cnn_lora = [p for n, p in model.vision.named_parameters() if p.requires_grad]
    groups = [{"name": "projector", "params": proj, "lr": lr},
              {"name": "llm_lora", "params": llm_lora, "lr": lr},
              {"name": "cnn_lora", "params": cnn_lora, "lr": cnn_lr}]
    return [g for g in groups if g["params"]]


def save_trainable(model: CustomVLM, out: Path, cfg: dict) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().contiguous().cpu() for k, v in model.get_projector_state_dict().items()},
              str(out / "projector.safetensors"))
    save_file({k: v.detach().float().contiguous().cpu() for k, v in get_lora_state_dict(model).items()},
              str(out / "lora_adapters.safetensors"))
    (out / "model_config.json").write_text(json.dumps(cfg, indent=2))


def load_trainable(model: CustomVLM, ckpt: Path, projector_only: bool = False) -> None:
    from safetensors.torch import load_file

    proj = load_file(str(ckpt / "projector.safetensors"))
    with torch.no_grad():
        model.pos_embed.copy_(proj["pos_embed"])
    model.projector.load_state_dict({k[len("projector."):]: v for k, v in proj.items() if k.startswith("projector.")})
    if not projector_only and (ckpt / "lora_adapters.safetensors").exists():
        load_lora_state_dict(model, load_file(str(ckpt / "lora_adapters.safetensors")), strict=True)


def autocast_ctx(dev: str):
    if dev != "cuda":
        return torch.autocast("cpu", enabled=False), None
    if torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")


def train_loop(model: CustomVLM, dataset, collate, args, out: Path, cfg: dict, lr: float, epochs: int):
    dev = device_of()
    model.to(dev).train()
    groups = param_groups(model, lr, args.cnn_lr)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(dataset) / (args.batch * args.accum))
    total = steps_per_epoch * epochs

    def lr_lambda(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - args.warmup) / max(1, total - args.warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    _, scaler = autocast_ctx(dev)
    out.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    log = open(Path("logs") / f"{out.name}.jsonl", "a")

    start_epoch, step = 0, 0
    ckpt_file = out / "ckpt.pt"
    if ckpt_file.exists():  # resume at an epoch boundary
        state = torch.load(ckpt_file, map_location=dev)
        model.load_state_dict(state["trainable"], strict=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch, step = state["epoch"], state["step"]
        print(f"resumed from epoch {start_epoch}, step {step}")

    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        gen = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, generator=gen, collate_fn=collate,
                            num_workers=args.num_workers, drop_last=False)
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for i, batch in enumerate(loader):
            batch = {k: v.to(dev) for k, v in batch.items()}
            ctx, _ = autocast_ctx(dev)
            with ctx:
                loss = model(batch.get("pixel_values"), batch["input_ids"], batch["attention_mask"],
                             batch["labels"], image_features=batch.get("image_features"))["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} micro-step {i}")
            (scaler.scale(loss / args.accum) if scaler else loss / args.accum).backward()
            running += loss.item() / args.accum
            if (i + 1) % args.accum == 0 or i + 1 == len(loader):
                if scaler:
                    scaler.unscale_(opt)
                norms = {g["name"]: float(torch.nn.utils.clip_grad_norm_(g["params"], args.max_grad_norm))
                         for g in groups}  # clip each group separately
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                rec = {"epoch": epoch, "step": step, "loss": running,
                       "lr": {g["name"]: g["lr"] for g in opt.param_groups}, "grad_norm": norms,
                       "elapsed_s": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                if step % 10 == 0:
                    log.flush()
                    print(json.dumps(rec), flush=True)
                running = 0.0
        trainable = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
        torch.save({"trainable": trainable, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch + 1, "step": step}, ckpt_file)
        save_trainable(model, out, cfg)
    log.close()
    return time.time() - t0


# ----------------------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------------------

def evaluate(model: CustomVLM, run_id: str, args, info: dict, text_only: bool = False, wall_time: float = 0.0):
    dev = device_of()
    model.to(dev).eval()
    ds = load_sqa("val")
    if args.max_val:
        ds = ds.select(range(args.max_val))
    preds_path = Path("results") / f"{run_id}_preds.jsonl"
    preds_path.parent.mkdir(exist_ok=True)
    correct = map_correct = map_n = 0
    t0 = time.time()
    with open(preds_path, "w") as f:
        for s in range(0, len(ds), 16):
            rows = ds[s:s + 16]
            images = [None] * len(rows["question"]) if text_only else rows["image"]
            letters = predict(model, images, rows["question"], rows["choices"], rows["hint"])
            for j, letter in enumerate(letters):
                gold = "ABCDEFGHIJ"[rows["answer"][j]]
                is_map = is_map_question(rows["question"][j])
                ok = letter == gold
                correct += ok
                map_n += is_map
                map_correct += ok and is_map
                f.write(json.dumps({"index": s + j, "pred": letter, "answer": gold, "is_map": is_map}) + "\n")
            print(f"eval {min(s + 16, len(ds))}/{len(ds)} acc {correct / min(s + 16, len(ds)):.4f}", flush=True)
    result = {"run_id": run_id, **info, "trainable_params": count_trainable(model),
              "val_acc": correct / len(ds), "map_acc": map_correct / map_n if map_n else None,
              "non_map_acc": (correct - map_correct) / (len(ds) - map_n) if len(ds) > map_n else None,
              "n_val": len(ds), "n_map": map_n, "train_wall_time_s": round(wall_time, 1),
              "eval_wall_time_s": round(time.time() - t0, 1), "settings": {k: v for k, v in vars(args).items()
                                                                           if k != "func"}}
    out = Path("results") / f"{run_id}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("run_id", "val_acc", "map_acc", "trainable_params")}))
    return result


# ----------------------------------------------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------------------------------------------

def build(args, r_cnn: int, r_llm: int) -> tuple:
    model = CustomVLM(args.vision, args.llm, lora_config=lora_config(r_cnn, r_llm), pretrained_backbone=True)
    hidden = model.projector[1].out_features
    n = count_trainable(model)
    assert n <= 10_000_000, f"{n:,} trainable params > 10M"
    print(f"trainable params: {n:,}")
    return model, model_config(args.vision, args.llm, r_cnn, r_llm, hidden)


def cmd_stage1(args):
    seed_everything(args.seed)
    model, cfg = build(args, 0, 0)
    feats = torch.load(feat_path(args.vision, "align"))
    rows = load_align(args)
    assert len(rows) == len(feats), "align feature cache does not match --align-json / --align-n / --seed"
    wall = train_loop(model, AlignDataset(rows, feats), AlignCollate(model.tokenizer), args, Path(args.out), cfg,
                      lr=args.lr, epochs=args.epochs)
    print(f"stage1 done in {wall:.0f} s")


def cmd_stage2(args):
    seed_everything(args.seed)
    model, cfg = build(args, args.r_cnn, args.r_llm)
    load_trainable(model, Path(args.stage1), projector_only=True)
    train = load_sqa("train", decode_images=args.r_cnn > 0)
    if args.max_train:
        train = train.select(range(args.max_train))
    if args.r_cnn == 0:  # frozen CNN: reuse cached features
        feats = torch.load(feat_path(args.vision, "train"))[: len(train)]
        dataset, collate = SQADataset(train, feats), FeatCollate(VLMDataCollator(model.tokenizer, None))
    else:
        dataset, collate = SQADataset(train), FeatCollate(VLMDataCollator(model.tokenizer, model.image_processor))
    out = Path(args.out or f"runs/run_{args.run_id}")
    wall = train_loop(model, dataset, collate, args, out, cfg, lr=args.lr, epochs=args.epochs)
    evaluate(model, str(args.run_id), args, {"vision": args.vision, "llm": args.llm, "r_cnn": args.r_cnn,
                                             "r_llm": args.r_llm}, wall_time=wall)


def cmd_eval(args):
    ckpt = Path(args.ckpt)
    cfg = json.loads((ckpt / "model_config.json").read_text())
    model = CustomVLM(cfg["vision_backbone_name"], cfg["llm_backbone_name"], lora_config=cfg["lora_config"],
                      pretrained_backbone=True, projector_config=cfg["projector"])
    load_trainable(model, ckpt)
    evaluate(model, str(args.run_id), args, {"vision": cfg["vision_backbone_name"], "llm": cfg["llm_backbone_name"],
                                             "ckpt": str(ckpt)})


def cmd_textonly(args):
    seed_everything(args.seed)
    model, cfg = build(args, 0, args.r_llm)
    wall = 0.0
    if not args.no_train:
        train = load_sqa("train", decode_images=False)
        if args.max_train:
            train = train.select(range(args.max_train))
        groups_ok = any(p.requires_grad for p in model.llm.parameters())
        assert groups_ok, "text-only training needs --r-llm > 0"
        model.pos_embed.requires_grad_(False)  # no image: only the LLM LoRA trains
        for p in model.projector.parameters():
            p.requires_grad_(False)
        wall = train_loop(model, SQADataset(train, with_images=False), VLMDataCollator(model.tokenizer, None),
                          args, Path(args.out or f"runs/run_{args.run_id}"), cfg, lr=args.lr, epochs=args.epochs)
    evaluate(model, str(args.run_id), args, {"llm": args.llm, "r_llm": args.r_llm, "text_only": True},
             text_only=True, wall_time=wall)


def cmd_export(args):
    from safetensors.torch import load_file, save_file

    ckpt, out = Path(args.ckpt), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name in ("projector.safetensors", "lora_adapters.safetensors"):
        sd = {k: v.half().contiguous() for k, v in load_file(str(ckpt / name)).items()}
        n += sum(v.numel() for v in sd.values())
        save_file(sd, str(out / name))
    assert n <= 10_000_000, f"{n:,} saved params > 10M"
    shutil.copy(ckpt / "model_config.json", out / "model_config.json")
    for f in ("lora.py", "vlm.py", "train.py", "README.md"):
        shutil.copy(f, out / f)
    zip_path = Path(args.zip)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file():
                z.write(f, arcname=f.name)  # flat
    mb = zip_path.stat().st_size / 1e6
    print(f"{n:,} params, wrote {out}/ and {zip_path} ({mb:.1f} MB)")
    assert mb < 30, "zip must be < 30 MB"


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, lr=3e-4, epochs=3, batch=2, accum=8):
        sp.add_argument("--vision", default=DEFAULT_VISION)
        sp.add_argument("--llm", default=DEFAULT_LLM)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--lr", type=float, default=lr)
        sp.add_argument("--cnn-lr", type=float, default=3e-5)
        sp.add_argument("--epochs", type=int, default=epochs)
        sp.add_argument("--batch", type=int, default=batch)
        sp.add_argument("--accum", type=int, default=accum)
        sp.add_argument("--warmup", type=int, default=30)
        sp.add_argument("--weight-decay", type=float, default=0.0)
        sp.add_argument("--max-grad-norm", type=float, default=1.0)
        sp.add_argument("--num-workers", type=int, default=4)
        sp.add_argument("--max-train", type=int, default=0, help="debug: limit training examples")
        sp.add_argument("--max-val", type=int, default=0, help="debug: limit validation examples")
        sp.add_argument("--out", default=None)

    def align(sp):
        sp.add_argument("--align-json", default=os.environ.get("ALIGN_JSON", "data/llava_cc3m/chat.json"))
        sp.add_argument("--align-images", default=os.environ.get("ALIGN_IMAGES", "data/llava_cc3m/images"))
        sp.add_argument("--align-n", type=int, default=25_000)

    sp = sub.add_parser("cache")
    sp.add_argument("--vision", default=DEFAULT_VISION)
    sp.add_argument("--split", choices=["align", "train", "val"], required=True)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--num-workers", type=int, default=4)
    align(sp)
    sp.set_defaults(func=cmd_cache)

    sp = sub.add_parser("stage1")
    common(sp, lr=1e-3, epochs=1, batch=16, accum=1)
    align(sp)
    sp.set_defaults(func=cmd_stage1)

    sp = sub.add_parser("stage2")
    common(sp)
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--stage1", required=True)
    sp.add_argument("--r-cnn", type=int, default=0)
    sp.add_argument("--r-llm", type=int, default=8)
    sp.set_defaults(func=cmd_stage2)

    sp = sub.add_parser("eval")
    common(sp)
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--ckpt", required=True)
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("textonly")
    common(sp)
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--r-llm", type=int, default=8)
    sp.add_argument("--no-train", action="store_true")
    sp.set_defaults(func=cmd_textonly)

    sp = sub.add_parser("export")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--out", default="submission")
    sp.add_argument("--zip", default="submission.zip")
    sp.set_defaults(func=cmd_export)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
