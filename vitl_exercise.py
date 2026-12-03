'''
This script demonstrates the usage of the VILT model with a simple example.

Shows the sizes of the original images and the processed images, as well as the corresponding pixel masks.
'''

import json
from PIL import Image
from transformers import ViltProcessor

proc = ViltProcessor.from_pretrained("dandelin/vilt-b32-mlm")
rows = [json.loads(l) for l in open("data/train.jsonl")][:4]
imgs = [Image.open("data/" + r["img"]).convert("RGB") for r in rows]
texts = [r["text"] for r in rows]

out = proc(images=imgs, text=texts, return_tensors="pt",
           padding=True, truncation=True, max_length=40)
for k, v in out.items():
    print(k, tuple(v.shape))
print(proc.tokenizer.convert_ids_to_tokens(out["input_ids"][0]))

# Print the original image size and the size after processing
for i, img in enumerate(imgs):
    print(f"Image {i} original size: {img.size}, processed size: {out['pixel_values'][i].shape[1:]}")

# Now check the pixel mask for each image
for i, mask in enumerate(out['pixel_mask']):
  print(f"Corresponding pixel mask for image {i}: {mask}")