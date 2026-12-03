"""Share of captions that exceed ViLT's text limit (Assignment 3 asks to report it).

Counts tokens WITH special tokens ([CLS], [SEP]) and WITHOUT truncation, then compares to
max_position_embeddings (40), exactly the limit used in the collate function.

Usage: uv run vitl_truncation.py
"""
import json

import numpy as np
from transformers import AutoConfig, ViltProcessor

CKPT = "dandelin/vilt-b32-mlm"
max_length = AutoConfig.from_pretrained(CKPT).max_position_embeddings
tokenizer = ViltProcessor.from_pretrained(CKPT).tokenizer
print(f"max_length = {max_length}")

for split in ("train", "dev", "test"):
    texts = [json.loads(line)["text"] for line in open(f"data/{split}.jsonl", encoding="utf-8")]
    lengths = np.array([len(tokenizer(t)["input_ids"]) for t in texts])
    n_trunc = int((lengths > max_length).sum())
    print(
        f"{split:5} n={len(texts):5}  truncated: {n_trunc:4} ({100 * n_trunc / len(texts):.2f}%)  "
        f"mean len {lengths.mean():.1f}  p95 {np.percentile(lengths, 95):.0f}  max {lengths.max()}"
    )
