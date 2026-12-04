#!/usr/bin/env python
"""Train and evaluate the ViLT classifier (Assignment 3).

  A) frozen backbone   (FREEZE_BACKBONE: true)  - only the new head trains
  B) fine-tuned        (FREEZE_BACKBONE: false) - backbone and head train

Same data, processor, head, loss, optimiser type and early-stopping rule in both; only
the trainable parameters (and the learning rates that go with them) differ.

Experiment A never changes the backbone and uses no random augmentation, so each meme's
[CLS] vector is computed once and the head trains on those cached vectors. That gives the
same result as running the full model every epoch, in minutes instead of hours.

Usage: uv run vitl_train.py configs/vilt_frozen.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoConfig, ViltProcessor

from utils import DEVICE, set_seed
from vitl_data import get_vilt_dataloaders
from vitl_model import ViltHatefulMemeClassifier

CKPT = "dandelin/vilt-b32-mlm"


class CachedFeatures(Dataset):
    """[CLS] vectors of the frozen backbone + labels (experiment A)."""

    def __init__(self, x, labels):
        self.x, self.labels = x, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"x": self.x[i], "labels": self.labels[i]}


@torch.no_grad()
def extract_features(model, loader):
    """One pass of the frozen backbone: returns [N, 768] vectors, labels and ids."""
    model.eval()
    feats, labels, ids = [], [], []
    for batch in tqdm(loader, desc="Extracting [CLS]"):
        h = model.backbone(**batch["inputs"].to(DEVICE)).last_hidden_state[:, 0, :]
        feats.append(h.float().cpu())
        labels.append(batch["labels"])
        ids += batch["ids"]
    return torch.cat(feats), torch.cat(labels), ids


@torch.no_grad()
def predict(model, forward, loader, amp):
    """Hateful probability (sigmoid of the logit) for every item, in loader order."""
    model.eval()
    labels, scores = [], []
    for batch in loader:
        with amp():
            logits = forward(batch)
        scores.append(torch.sigmoid(logits.float()).cpu())
        labels.append(batch["labels"])
    return torch.cat(labels).numpy(), torch.cat(scores).numpy()


def fit(model, forward, groups, train_loader, dev_loader, cfg, use_amp):
    """Trains with BCE-with-logits, keeps the epoch with the best dev AUROC, restores it."""
    amp = lambda: torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp)
    trainable = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["WEIGHT_DECAY"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auroc, best_epoch, best_state, bad, history = -1.0, -1, None, 0, []
    for epoch in range(cfg["EPOCHS"]):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            labels = batch["labels"].to(DEVICE)
            with amp():
                logits = forward(batch)
            loss = loss_fn(logits.float(), labels)  # logits and labels both [batch]
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(labels)
            n += len(labels)

        dev_labels, dev_scores = predict(model, forward, dev_loader, amp)
        auroc = float(roc_auc_score(dev_labels, dev_scores))
        history.append({"epoch": epoch, "train_loss": total / n, "val_auroc": auroc})
        print(f"  epoch {epoch:3d}  train loss {total / n:.4f}  val AUROC {auroc:.4f}")

        if auroc > best_auroc:
            best_auroc, best_epoch, bad = auroc, epoch, 0
            best_state = {
                k: p.detach().cpu().clone()
                for k, p in model.named_parameters()
                if p.requires_grad
            }
        else:
            bad += 1
            if bad >= cfg["PATIENCE"]:
                print(f"  early stop (best epoch {best_epoch})")
                break

    with torch.no_grad():  # back to the best epoch
        for k, p in model.named_parameters():
            if k in best_state:
                p.copy_(best_state[k])
    return best_auroc, best_epoch, history, best_state


def main(config_path: str):
    with open(config_path) as f:
        cfg = json.load(f)
    out_dir = Path(cfg["OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    frozen = cfg["FREEZE_BACKBONE"]
    use_amp = bool(cfg.get("AMP", False)) and DEVICE.type == "cuda"
    max_length = AutoConfig.from_pretrained(CKPT).max_position_embeddings  # 40
    processor = ViltProcessor.from_pretrained(CKPT)
    print(f"device {DEVICE}, frozen backbone: {frozen}, AMP: {use_amp}, max_length {max_length}")

    cached, per_seed, trainable_params = None, [], None
    for i, seed in enumerate(cfg["SEEDS"]):
        print(f"\n=== Seed {seed} ({i + 1}/{len(cfg['SEEDS'])}) ===")
        set_seed(seed)
        model = ViltHatefulMemeClassifier(frozen, cfg["DROPOUT"]).to(DEVICE)
        loaders = get_vilt_dataloaders(
            cfg["DATA_DIR"], processor, max_length, cfg["BATCH_SIZE"], seed, cfg["NUM_WORKERS"]
        )
        head_params = list(model.head.parameters())

        if frozen:
            if cached is None:  # backbone and preprocessing never change: extract once
                cached = {s: extract_features(model, loaders[s]) for s in ("train", "dev")}
            gen = torch.Generator().manual_seed(seed)
            loaders = {
                s: DataLoader(
                    CachedFeatures(cached[s][0], cached[s][1]),
                    batch_size=cfg["BATCH_SIZE"],
                    shuffle=(s == "train"),
                    generator=gen if s == "train" else None,
                )
                for s in ("train", "dev")
            }
            forward = lambda b: model.head(b["x"].to(DEVICE)).squeeze(-1)
            groups = [{"params": head_params, "lr": cfg["LR_HEAD"]}]
        else:
            forward = lambda b: model(**b["inputs"].to(DEVICE))
            groups = [
                {"params": list(model.backbone.parameters()), "lr": cfg["LR_BACKBONE"]},
                {"params": head_params, "lr": cfg["LR_HEAD"]},
            ]

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"trainable parameters: {trainable_params:,}")
        auroc, best_epoch, history, best_state = fit(
            model, forward, groups, loaders["train"], loaders["dev"], cfg, use_amp
        )
        per_seed.append({"seed": seed, "val_auroc": auroc, "best_epoch": best_epoch})
        print(f"Seed {seed}: best val AUROC {auroc:.4f} (epoch {best_epoch})")

        if i == 0:  # history, dev scores and checkpoint for the first seed only
            pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
            amp = lambda: torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp)
            labels, scores = predict(model, forward, loaders["dev"], amp)
            ids = cached["dev"][2] if frozen else [r["id"] for r in loaders["dev"].dataset.rows]
            pd.DataFrame({"id": ids, "label": labels.astype(int), "score": scores}).to_csv(
                out_dir / "val_scores.csv", index=False
            )
            torch.save(
                {"epoch": best_epoch, "val_auroc": auroc, "config": cfg, "state": best_state},
                out_dir / "best_model.pt",
            )

    aurocs = [r["val_auroc"] for r in per_seed]
    print(f"\nVal AUROC over {len(aurocs)} seeds: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")
    print(f"Trainable parameters: {trainable_params:,}")
    summary = {
        "exp": cfg["EXP_NAME"],
        "model": CKPT,
        "modality": "multimodal",
        "backbone": "frozen" if frozen else "fine-tuned",
        "trainable_params": trainable_params,
        "seeds": cfg["SEEDS"],
        "per_seed": per_seed,
        "val_auroc_mean": float(np.mean(aurocs)),
        "val_auroc_std": float(np.std(aurocs)),  # population std, as in main.py
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ViLT hateful meme classification")
    parser.add_argument("config", help="Path to config file")
    main(parser.parse_args().config)
