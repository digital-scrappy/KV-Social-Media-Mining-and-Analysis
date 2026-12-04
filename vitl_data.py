"""Data pipeline for the ViLT experiments (Assignment 3).

Unlike dataloaders.py (which wraps cached embeddings), ViLT needs the raw image and the
raw caption, so the dataset reads data/<split>.jsonl and opens the image on demand.
The ViltProcessor is called once per batch in the collate function.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ViltMemeDataset(Dataset):
    """One meme per item: PIL image, caption, float label (-1.0 when the split has none)."""

    def __init__(self, data_dir: str, split: str):
        self.data_dir = Path(data_dir)
        with open(self.data_dir / f"{split}.jsonl", encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        return {
            "id": row["id"],
            "image": Image.open(self.data_dir / row["img"]).convert("RGB"),
            "text": row["text"],
            "label": float(row.get("label", -1)),
        }


class ViltCollator:
    """Builds the batch with the processor: padding to the longest caption in the batch,
    truncation at max_length tokens (special tokens included). Keeps all five tensors
    (input_ids, token_type_ids, attention_mask, pixel_values, pixel_mask).

    Returns {"inputs": ..., "labels": float [B], "ids": list}; the model is called as
    model(**batch["inputs"]).

    A class defined at module level (not a function defined inside a function), because
    DataLoader workers must pickle the collate function (needed on macOS and Windows).
    """

    def __init__(self, processor, max_length: int):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, items: list) -> dict:
        inputs = self.processor(
            images=[it["image"] for it in items],
            text=[it["text"] for it in items],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        return {
            "inputs": inputs,
            "labels": torch.tensor([it["label"] for it in items], dtype=torch.float32),
            "ids": [it["id"] for it in items],
        }


def make_collate_fn(processor, max_length: int):
    return ViltCollator(processor, max_length)


def get_vilt_dataloaders(
    data_dir: str,
    processor,
    max_length: int,
    batch_size: int,
    seed: int = 0,
    num_workers: int = 2,
    splits=("train", "dev"),
) -> dict:
    """Train is shuffled (seeded); every other split keeps the file order."""
    collate = make_collate_fn(processor, max_length)
    loaders = {}
    for split in splits:
        generator = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(
            ViltMemeDataset(data_dir, split),
            batch_size=batch_size,
            shuffle=(split == "train"),
            generator=generator if split == "train" else None,
            collate_fn=collate,
            num_workers=num_workers,
        )
    return loaders
