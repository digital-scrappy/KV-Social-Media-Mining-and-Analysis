import torch.nn as nn
from transformers import ViltModel

class ViltHatefulMemeClassifier(nn.Module):
    def __init__(self, freeze_backbone: bool, dropout: float = 0.1):
        super().__init__()
        self.backbone = ViltModel.from_pretrained(
            "dandelin/vilt-b32-mlm", add_pooling_layer=False
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.backbone.config.hidden_size, 1),
        )
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, **inputs):
        h = self.backbone(**inputs).last_hidden_state[:, 0, :]  # text [CLS], [B, 768]
        return self.head(h).squeeze(-1)                          # logits, [B]