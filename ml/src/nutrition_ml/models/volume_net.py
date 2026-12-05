"""FastMultiViewVolumeNet: K>=1 photos of one dish -> volume (mL).

Per view:  timm backbone on [R,G,B,food_mask,dish_mask] crop  +  geometric-feature MLP
           +  food / plate class embeddings  ->  view embedding
Fusion:    gated attention pooling over the valid views (Ilse et al. 2018)
Outputs:   volume_ml [B] (softplus, >= 0), view_attn [B,V], food_logits [B,F], plate_logits [B,P]
           (food/plate logits come from image features only -> fallback classifier)

Inputs are raw pixel values (0..255, float or uint8); normalisation and geometric-feature
standardisation live inside the model as buffers, so the exported ONNX graph is self-contained.
Pass class index n_foods / n_plates for "unknown".
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_NAMES = ("images", "geo", "food_idx", "plate_idx", "view_mask")
OUTPUT_NAMES = ("volume_ml", "view_attn", "food_logits", "plate_logits")


class GatedAttentionPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.w(torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))).squeeze(-1).float()  # [B,V]
        s = s + (mask.float() - 1.0) * 1e4          # padded views -> ~0 weight (ONNX-friendly)
        a = torch.softmax(s, dim=1)
        pooled = torch.sum(a.unsqueeze(-1) * x.float(), dim=1)
        return pooled, a


class FastMultiViewVolumeNet(nn.Module):
    def __init__(self, n_foods: int, n_plates: int, n_geo: int, backbone: str = "mobilenetv3_large_100",
                 pretrained: bool = False, embed_dim: int = 256, geo_hidden: int = 64,
                 class_embed_dim: int = 16, attn_hidden: int = 128, dropout: float = 0.2,
                 class_dropout: float = 0.15, volume_scale_ml: float = 250.0, in_chans: int = 5):
        super().__init__()
        self.hparams = dict(n_foods=n_foods, n_plates=n_plates, n_geo=n_geo, backbone=backbone,
                            embed_dim=embed_dim, geo_hidden=geo_hidden, class_embed_dim=class_embed_dim,
                            attn_hidden=attn_hidden, dropout=dropout, class_dropout=class_dropout,
                            volume_scale_ml=volume_scale_ml, in_chans=in_chans)
        self.n_foods, self.n_plates = n_foods, n_plates
        self.class_dropout = class_dropout
        self.volume_scale_ml = float(volume_scale_ml)

        mean = [m * 255.0 for m in IMAGENET_MEAN] + [127.5] * (in_chans - 3)
        std = [s * 255.0 for s in IMAGENET_STD] + [127.5] * (in_chans - 3)
        self.register_buffer("pix_mean", torch.tensor(mean).view(1, in_chans, 1, 1))
        self.register_buffer("pix_std", torch.tensor(std).view(1, in_chans, 1, 1))
        self.register_buffer("geo_mean", torch.zeros(n_geo))
        self.register_buffer("geo_std", torch.ones(n_geo))

        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=in_chans, num_classes=0)
        # pooled feature size (mobilenetv3 has an extra 1280-d head conv after num_features)
        feat_dim = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features
        self.geo_mlp = nn.Sequential(nn.Linear(n_geo, geo_hidden), nn.GELU(),
                                     nn.Linear(geo_hidden, geo_hidden), nn.GELU())
        self.food_emb = nn.Embedding(n_foods + 1, class_embed_dim)    # last index = unknown
        self.plate_emb = nn.Embedding(n_plates + 1, class_embed_dim)
        self.view_proj = nn.Sequential(nn.Linear(feat_dim + geo_hidden + 2 * class_embed_dim, embed_dim),
                                       nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout))
        self.pool = GatedAttentionPool(embed_dim, attn_hidden)
        self.head = nn.Sequential(nn.Linear(embed_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.food_head = nn.Linear(feat_dim, n_foods)
        self.plate_head = nn.Linear(feat_dim, n_plates)
        self.embed_dim = embed_dim

    @torch.no_grad()
    def set_geo_stats(self, mean, std) -> None:
        self.geo_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.geo_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3))

    def backbone_parameters(self):
        return self.backbone.parameters()

    def encode_views(self, images, geo, food_idx, plate_idx):
        """images [N,5,H,W] (0..255) -> view embedding [N,D], food logits [N,F], plate logits [N,P]."""
        x = (images.float() - self.pix_mean) / self.pix_std
        feat = self.backbone(x)
        g = self.geo_mlp((geo.float() - self.geo_mean) / self.geo_std)
        if self.training and self.class_dropout > 0:
            food_idx = torch.where(torch.rand(food_idx.shape, device=food_idx.device) < self.class_dropout,
                                   torch.full_like(food_idx, self.n_foods), food_idx)
            plate_idx = torch.where(torch.rand(plate_idx.shape, device=plate_idx.device) < self.class_dropout,
                                    torch.full_like(plate_idx, self.n_plates), plate_idx)
        z = torch.cat([feat, g.to(feat.dtype), self.food_emb(food_idx).to(feat.dtype),
                       self.plate_emb(plate_idx).to(feat.dtype)], dim=-1)
        return self.view_proj(z).float(), self.food_head(feat).float(), self.plate_head(feat).float()

    def forward(self, images, geo, food_idx, plate_idx, view_mask):
        B, V = images.shape[0], images.shape[1]
        flat = images.flatten(0, 1)
        g, f, p, m = geo.flatten(0, 1), food_idx.flatten(), plate_idx.flatten(), view_mask.flatten()
        if torch.onnx.is_in_onnx_export():
            emb, fl, pl = self.encode_views(flat, g, f, p)
        else:  # skip padded views (saves compute and keeps BatchNorm stats clean)
            valid = m > 0.5
            e_v, fl_v, pl_v = self.encode_views(flat[valid], g[valid], f[valid], p[valid])
            emb = e_v.new_zeros((B * V, e_v.shape[1]))
            fl = fl_v.new_zeros((B * V, fl_v.shape[1]))
            pl = pl_v.new_zeros((B * V, pl_v.shape[1]))
            emb[valid], fl[valid], pl[valid] = e_v, fl_v, pl_v
        mask = view_mask.float()
        pooled, attn = self.pool(emb.view(B, V, -1), mask)
        volume = F.softplus(self.head(pooled).squeeze(-1).float()) * self.volume_scale_ml
        denom = mask.sum(1, keepdim=True).clamp_min(1.0)
        food_logits = (fl.view(B, V, -1) * mask.unsqueeze(-1)).sum(1) / denom
        plate_logits = (pl.view(B, V, -1) * mask.unsqueeze(-1)).sum(1) / denom
        return volume, attn, food_logits, plate_logits


def build_model(cfg, classes, n_geo: int, pretrained: bool | None = None) -> FastMultiViewVolumeNet:
    v = cfg["volume"]
    return FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=n_geo, backbone=v["backbone"],
        pretrained=v.get("pretrained", True) if pretrained is None else pretrained,
        embed_dim=v["embed_dim"], geo_hidden=v["geo_hidden"], class_embed_dim=v["class_embed_dim"],
        attn_hidden=v.get("attn_hidden", 128), dropout=v["dropout"], class_dropout=v["class_dropout"],
        volume_scale_ml=v["volume_scale_ml"])


def model_from_checkpoint(ckpt: dict) -> FastMultiViewVolumeNet:
    model = FastMultiViewVolumeNet(pretrained=False, **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model"])
    return model
