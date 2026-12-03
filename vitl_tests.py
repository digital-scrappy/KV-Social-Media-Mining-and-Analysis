'''
Verification tests so vitl_model.py is working correctly.
  1. Parameter counts. sum(p.numel() for p in model.parameters() if p.requires_grad) should be exactly 769 for A (768 weights + 1 bias). For B it should be the whole model, roughly 90 million. If A shows more than 769, something wasn't frozen.
  2. Output shape. Run the 4-meme batch from your exercise through the model. The output should have shape [4].
  3. Starting loss. With a random head and balanced-ish labels, the first loss should be near ln 2 ≈ 0.69. Far from that means something is off with the labels' dtype or shape.
  4. The freeze really works. Take one optimiser step on a batch. A backbone weight should be unchanged in A, and the head's weights should have changed.
'''

import json
import torch
from PIL import Image
from transformers import ViltProcessor
from vitl_model import ViltHatefulMemeClassifier

# 1. Parameter counts
model_a = ViltHatefulMemeClassifier(freeze_backbone=True)
model_b = ViltHatefulMemeClassifier(freeze_backbone=False)
print("Trainable parameters in model A (should be 769):", sum(p.numel() for p in model_a.parameters() if p.requires_grad))
print("Trainable parameters in model B (should be ~90 million):", sum(p.numel() for p in model_b.parameters() if p.requires_grad))

# 2. Output shape
rows = [json.loads(l) for l in open("data/train.jsonl")][:4]
imgs = [Image.open("data/" + r["img"]).convert("RGB") for r in rows]
texts = [r["text"] for r in rows]

proc = ViltProcessor.from_pretrained("dandelin/vilt-b32-mlm")
inputs = proc(images=imgs, text=texts, return_tensors="pt", padding=True)

out_a = model_a(**inputs)
print("Output shape from model A (should be [4]):", out_a.shape)

out_b = model_b(**inputs) 
print("Output shape from model B (should be [4]):", out_b.shape)

# 3. Starting loss
labels = torch.tensor([r["label"] for r in rows])
loss_a = torch.nn.functional.binary_cross_entropy_with_logits(out_a, labels.float())
print("Starting loss from model A (should be near 0.69):", loss_a.item())

loss_b = torch.nn.functional.binary_cross_entropy_with_logits(out_b, labels.float())
print("Starting loss from model B (should be near 0.69):", loss_b.item())

# 4. The freeze really works
optimizer_a = torch.optim.Adam(model_a.parameters(), lr=1e-3)
# Save a copy of the backbone weights before the step
backbone_weights_before = {name: param.clone() for name, param in model_a.backbone.named_parameters()}
optimizer_a.zero_grad()
loss_a.backward()
optimizer_a.step()

# Check if any backbone weights have changed
backbone_weights_after = {name: param for name, param in model_a.backbone.named_parameters()}
backbone_changed = any(not torch.equal(backbone_weights_before[name], backbone_weights_after[name]) for name in backbone_weights_before)
print("Backbone weights changed in model A (should be False):", backbone_changed)