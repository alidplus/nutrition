"""Adapt a 3-channel timm backbone to 5-channel Stage 2 crops.

timm's default `in_chans=5` adapter *repeats* RGB kernels and rescales them.
EXP-015 instead keeps the pretrained RGB weights unchanged and zero-initialises
the two mask channels (food, dish).
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

# Well-tested names that accept 384 and 512 without a fixed native size.
FLEXIBLE_BACKBONES: tuple[str, ...] = (
    "convnext_tiny.fb_in22k_ft_in1k_384",
    "convnext_tiny",
    "efficientnet_b3",
    "efficientnet_b0",
    "mobilenetv3_large_100",
)

# Native-size models: usable only at their trained resolution unless img_size is overridden.
FIXED_SIZE_BACKBONES: tuple[str, ...] = (
    "swin_tiny_patch4_window7_224",
    "eva02_tiny_patch14_224.mim_in22k",
    "vit_small_patch14_dinov2.lvd142m",
)

SUPPORTED_BACKBONES: tuple[str, ...] = FLEXIBLE_BACKBONES + FIXED_SIZE_BACKBONES


def find_input_conv(module: nn.Module) -> nn.Conv2d:
    """Return the first Conv2d whose input is the image (stem or patch embed)."""
    preferred = (
        "stem.0",
        "conv_stem",
        "patch_embed.proj",
        "conv1",
    )
    named = dict(module.named_modules())
    for name in preferred:
        layer = named.get(name)
        if isinstance(layer, nn.Conv2d):
            return layer
    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            return layer
    raise ValueError("backbone has no Conv2d input layer to adapt")


def _create_timm(name: str, *, pretrained: bool, in_chans: int, img_size: int | None) -> nn.Module:
    kwargs = dict(pretrained=pretrained, in_chans=in_chans, num_classes=0)
    if img_size is not None and name in FIXED_SIZE_BACKBONES:
        kwargs["img_size"] = int(img_size)
    try:
        return timm.create_model(name, **kwargs)
    except TypeError:
        kwargs.pop("img_size", None)
        return timm.create_model(name, **kwargs)


def create_5ch_backbone(
    name: str,
    *,
    pretrained: bool = True,
    in_chans: int = 5,
    img_size: int | None = None,
) -> nn.Module:
    """Create a timm backbone with `in_chans` inputs and zero-init extra channels."""
    if in_chans < 3:
        raise ValueError(f"in_chans must be >= 3, got {in_chans}")
    rgb = _create_timm(name, pretrained=pretrained, in_chans=3, img_size=img_size)
    if in_chans == 3:
        return rgb
    model = _create_timm(name, pretrained=False, in_chans=in_chans, img_size=img_size)
    rgb_state = rgb.state_dict()
    dst = model.state_dict()
    rgb_conv = find_input_conv(rgb)
    stem_keys = {
        key for key, tensor in rgb_state.items()
        if tensor.data_ptr() == rgb_conv.weight.data_ptr()
        or (rgb_conv.bias is not None and tensor.data_ptr() == rgb_conv.bias.data_ptr())
    }
    copied = 0
    skipped = []
    for key, tensor in rgb_state.items():
        if key in stem_keys:
            continue
        if key in dst and dst[key].shape == tensor.shape:
            dst[key] = tensor
            copied += 1
        else:
            skipped.append(key)
    model.load_state_dict(dst, strict=False)
    with torch.no_grad():
        dst_conv = find_input_conv(model)
        rgb_conv = find_input_conv(rgb)
        if dst_conv.weight.shape[1] != in_chans:
            raise RuntimeError(f"{name} stem in_chans {dst_conv.weight.shape[1]} != {in_chans}")
        dst_conv.weight.zero_()
        dst_conv.weight[:, :3].copy_(rgb_conv.weight)
        if dst_conv.bias is not None and rgb_conv.bias is not None:
            dst_conv.bias.copy_(rgb_conv.bias)
    model._adapt_copied_tensors = copied  # type: ignore[attr-defined]
    model._adapt_skipped = tuple(skipped)  # type: ignore[attr-defined]
    return model


def stem_channel_stats(module: nn.Module) -> dict:
    conv = find_input_conv(module)
    weight = conv.weight.detach()
    extra = weight[:, 3:] if weight.shape[1] > 3 else weight.new_zeros(weight.shape[0], 0, *weight.shape[2:])
    rgb = weight[:, :3]
    return {
        "in_chans": int(weight.shape[1]),
        "rgb_abs_sum": float(rgb.abs().sum()),
        "extra_abs_sum": float(extra.abs().sum()) if extra.numel() else 0.0,
        "extra_is_zero": bool(extra.numel() == 0 or torch.count_nonzero(extra) == 0),
    }


def list_supported_backbones() -> list[str]:
    return list(SUPPORTED_BACKBONES)


def backbone_supports_size(name: str, img_size: int) -> bool:
    if name in FLEXIBLE_BACKBONES:
        return True
    if name == "swin_tiny_patch4_window7_224":
        return int(img_size) == 224
    if name == "eva02_tiny_patch14_224.mim_in22k":
        return int(img_size) % 16 == 0 or int(img_size) == 224
    if name == "vit_small_patch14_dinov2.lvd142m":
        return int(img_size) % 14 == 0
    return True


def assert_backbone_size(name: str, img_size: int) -> None:
    if not backbone_supports_size(name, img_size):
        raise ValueError(
            f"backbone {name!r} does not accept crop size {img_size}. "
            f"Use a flexible backbone such as {FLEXIBLE_BACKBONES[0]!r} for 384/512."
        )


def enable_grad_checkpointing(module: nn.Module) -> bool:
    setter = getattr(module, "set_grad_checkpointing", None)
    if setter is None:
        return False
    setter(True)
    return True
