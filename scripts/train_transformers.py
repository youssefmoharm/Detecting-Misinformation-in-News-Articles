"""Fine-tune the RoBERTa baseline and the gated-fusion hybrid. Needs a GPU.

    python scripts/train_transformers.py --data data/WELFake_Dataset.csv --model both

Uses exactly the same cleaning and 70/15/15 split as train_classical.py, so all
three models are scored on the same test articles. On a free Kaggle T4 the full
run (both models, 2 epochs, 256 tokens) takes roughly 1.5 to 2 hours; pass
--train-limit 8000 for a ~25 minute run with slightly lower scores.

Writes results/{baseline,hybrid}.json and models/{baseline,hybrid}/.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from misinfo import data, features, hybrid, metrics  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ArticleDataset(Dataset):
    def __init__(self, df, tokenizer, feats: np.ndarray, max_len: int):
        self.enc = tokenizer(df["content"].tolist(), truncation=True, max_length=max_len)
        self.feats = feats.astype(np.float32)
        self.labels = df["label"].to_numpy()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i],
                "features": self.feats[i], "label": int(self.labels[i])}


def collate(pad_id: int):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, : len(b["input_ids"])] = torch.tensor(b["input_ids"])
            mask[i, : len(b["attention_mask"])] = 1
        return {"input_ids": ids, "attention_mask": mask,
                "features": torch.tensor(np.stack([b["features"] for b in batch])),
                "labels": torch.tensor([b["label"] for b in batch])}
    return fn


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, gates = [], []
    for b in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits, g = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                              b["features"].to(device), return_gate=True)
        probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
        if g is not None:
            gates.append(g.float().mean(-1).cpu().numpy())
    return np.concatenate(probs), (np.concatenate(gates) if gates else None)


def train_one(kind, args, splits, tokenizer, scaled, device):
    print(f"\n=== {kind} ===", flush=True)
    seed_everything(args.seed)
    model = hybrid.build(kind, args.backbone).to(device)
    pad = tokenizer.pad_token_id
    loaders = {
        name: DataLoader(ArticleDataset(getattr(splits, name), tokenizer, scaled[name], args.max_len),
                         batch_size=args.batch_size * (1 if name == "train" else 2),
                         shuffle=(name == "train"), collate_fn=collate(pad), num_workers=2)
        for name in ("train", "val", "test")
    }
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr},
                             {"params": head_params, "lr": args.head_lr}], weight_decay=0.01)
    steps = len(loaders["train"]) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for step, b in enumerate(loaders["train"], 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["features"].to(device))
                loss = loss_fn(logits.float(), b["labels"].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            n += 1
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(loaders['train'])} loss {total / n:.4f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        p, _ = predict(model, loaders["val"], device, amp)
        val = metrics.summarize(splits.val["label"], (p >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": round(total / max(n, 1), 4), "val_f1_macro": val["f1_macro"],
                        "val_accuracy": val["accuracy"]})
        print(f"  epoch {epoch}: train loss {total / max(n, 1):.4f} | val acc {val['accuracy']:.4f} "
              f"| val macro-F1 {val['f1_macro']:.4f}", flush=True)
        if val["f1_macro"] > best_f1:
            best_f1 = val["f1_macro"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    p, gates = predict(model, loaders["test"], device, amp)
    test = metrics.summarize(splits.test["label"], (p >= 0.5).astype(int))
    result = {
        "model": kind, "backbone": args.backbone, "max_len": args.max_len, "epochs": args.epochs,
        "train_size": len(splits.train), "test": test, "history": history,
        "train_minutes": round((time.time() - t0) / 60, 1),
        "device": torch.cuda.get_device_name(0) if amp else "cpu",
    }
    if gates is not None:
        result["mean_gate_text_share"] = round(float(gates.mean()), 4)
    print(json.dumps({"test": {k: test[k] for k in ("accuracy", "f1_macro")}}, indent=2), flush=True)

    hybrid.save(model, tokenizer, ROOT / "models" / kind, kind, args.backbone,
                scaled["mean"], scaled["scale"], args.max_len, metrics=result)
    np.save(ROOT / "results" / f"{kind}_test_probs.npy", p)
    (ROOT / "results" / f"{kind}.json").write_text(json.dumps(result, indent=2))
    del model
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "WELFake_Dataset.csv"))
    ap.add_argument("--model", choices=["baseline", "hybrid", "both"], default="both")
    ap.add_argument("--backbone", default=hybrid.DEFAULT_BACKBONE)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--train-limit", type=int, default=0, help="use only N training articles (0 = all)")
    ap.add_argument("--seed", type=int, default=data.SEED)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no GPU found. This will take many hours; use the Kaggle notebook instead.")

    df = data.load_welfake(args.data)
    splits = data.split(df, seed=args.seed)
    if args.train_limit:
        splits.train = splits.train.sample(min(args.train_limit, len(splits.train)), random_state=args.seed)
        splits.train = splits.train.reset_index(drop=True)
    print(f"train {len(splits.train)} | val {len(splits.val)} | test {len(splits.test)}")

    raw = {k: features.extract_matrix(getattr(splits, k)["content"]) for k in ("train", "val", "test")}
    mean, scale = raw["train"].mean(0), raw["train"].std(0)
    scale[scale == 0] = 1.0
    scaled = {k: (v - mean) / scale for k, v in raw.items()}
    scaled.update(mean=mean, scale=scale)

    (ROOT / "results").mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    kinds = ["baseline", "hybrid"] if args.model == "both" else [args.model]
    for kind in kinds:
        train_one(kind, args, splits, tokenizer, scaled, device)


if __name__ == "__main__":
    main()
