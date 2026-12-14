"""In-memory dishes and a tiny volume net. For tests and for exercising the real loop without the dataset.

This is not the research model. Research runs use FastMultiViewVolumeNet via prepare_run.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from ..geometry import N_GEO


class TinyVolumeNet(nn.Module):
    """Same call signature as FastMultiViewVolumeNet, with a few thousand parameters."""

    def __init__(self, n_foods: int = 4, n_plates: int = 6, n_geo: int = N_GEO, img_size: int = 16,
                 in_chans: int = 5, dropout: float = 0.3, volume_scale_ml: float = 250.0):
        super().__init__()
        self.hparams = dict(n_foods=n_foods, n_plates=n_plates, n_geo=n_geo, backbone="tiny",
                            img_size=img_size, in_chans=in_chans, dropout=dropout,
                            volume_scale_ml=volume_scale_ml)
        flat = in_chans * img_size * img_size
        self.backbone = nn.Sequential(nn.Flatten(), nn.Linear(flat, 32), nn.ReLU(), nn.Dropout(dropout))
        self.geo_fc = nn.Linear(n_geo, 8)
        self.head = nn.Linear(32 + 8, 1)
        self.food_head = nn.Linear(32, n_foods)
        self.plate_head = nn.Linear(32, n_plates)
        self.volume_scale_ml = float(volume_scale_ml)

    def forward(self, images, geo, food_idx, plate_idx, view_mask):
        b, v = images.shape[:2]
        feat = self.backbone(images.float().reshape(b * v, -1))
        g = self.geo_fc(geo.float().reshape(b * v, -1))
        mask = view_mask.float().unsqueeze(-1)
        denom = mask.sum(1).clamp_min(1.0)
        feat_v = feat.view(b, v, -1)
        pooled = torch.cat([(feat_v * mask).sum(1) / denom, (g.view(b, v, -1) * mask).sum(1) / denom], dim=-1)
        volume = F.softplus(self.head(pooled).squeeze(-1)) * self.volume_scale_ml
        food_logits = (self.food_head(feat).view(b, v, -1) * mask).sum(1) / denom
        plate_logits = (self.plate_head(feat).view(b, v, -1) * mask).sum(1) / denom
        attn = mask.squeeze(-1)
        attn = attn / attn.sum(1, keepdim=True).clamp_min(1.0)
        return volume, attn, food_logits, plate_logits


class SyntheticDishDataset(Dataset):
    """Fixed random tensors. `consume_rng=True` draws Python and NumPy randomness on each read,
    the same way the real dataset samples views and flips, so resume tests cover those streams.
    """

    def __init__(self, n: int, *, img_size: int = 16, n_geo: int = N_GEO, seed: int = 0,
                 consume_rng: bool = False):
        g = torch.Generator().manual_seed(int(seed))
        self.images = torch.randint(0, 255, (n, 1, 5, img_size, img_size), generator=g)
        self.geo = torch.randn(n, 1, n_geo, generator=g)
        self.volume = torch.rand(n, generator=g) * 180 + 40
        self.food = torch.randint(0, 4, (n,), generator=g)
        self.plate = torch.randint(0, 6, (n,), generator=g)
        self.consume_rng = consume_rng
        self.dish_ids = [f"dish-{i:03d}" for i in range(n)]
        self.items = [(self.dish_ids[i], [i]) for i in range(n)]

    def __len__(self) -> int:
        return len(self.dish_ids)

    def __getitem__(self, idx: int) -> dict:
        img = self.images[idx].float()
        if self.consume_rng:
            img = img + float(random.random())
            img = img + float(np.random.random())
        return {
            "images": img,
            "geo": self.geo[idx],
            "food_idx": self.food[idx].view(1).long(),
            "plate_idx": self.plate[idx].view(1).long(),
            "view_mask": torch.ones(1, dtype=torch.float32),
            "volume_ml": self.volume[idx].float(),
            "food_target": self.food[idx].long(),
            "plate_target": self.plate[idx].long(),
            "n_views": torch.tensor(1),
            "dish_index": torch.tensor(idx),
        }


def tensor_preview(images: torch.Tensor, path: Path, label: str) -> None:
    """Save a nearest-neighbour blow-up of a synthetic crop. The label is drawn on the image."""
    view = images.detach().cpu().float()
    if view.ndim == 4:
        view = view[0]
    rgb = view[:3].permute(1, 2, 0).numpy()
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").resize((160, 160), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 140, 160, 160), fill=(20, 18, 16))
    draw.text((6, 144), label[:18], fill=(236, 224, 200))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
