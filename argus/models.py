# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Constructors of the released Argus policies (``hubconf.py``'s entry points)."""

from __future__ import annotations

from argus.hub import load_backbone, load_state
from argus.model import ArgusPolicy

#: The camera rigs each released policy was aligned on: "pai" (AlpaSim's PAI track, the five PhysicalAI-AV f-theta
#: cameras) and "nuplan" (the nuPlan rig's front, back, left and right cameras: AlpaSim's nuPlan track, and HUGSIM,
#: whose cameras stand in for them).
RIGS = ("pai", "nuplan")

#: Where each of a rig's tensors goes in ``ArgusPolicy``. A release file keeps them per rig (its ``"tracks"`` entry),
#: under the training code's names; every other tensor is shared (its ``"state_dict"``).
RIG_TENSORS = {
    "tower.rays.patch_codes": "patch_codes",
    "tower.rays.camera_codes": "camera_codes",
    "adapter.tokens.base.weight": "slots.weight",
    "adapter.tokens.base.bias": "slots.bias",
    "adapter.tokens.pos": "pos",
}

#: A release checkpoint's format: its tensors but those of the DINOv2 backbone the alignment left untouched (all of
#: DINOv2's: the loader takes them from timm's DINOv2 file, the position embedding resized as timm resizes it).
FORMAT = "argus-v2"


def stock_name(key: str) -> str:
    """The name in timm's DINOv2 weights of ``ArgusPolicy`` tensor ``key`` (under ``tower.backbone.``): the LoRA
    wrappers keep the weight they adapt as ``qkv.qkv`` (attention) and ``base`` (projection, MLP)."""
    return key.removeprefix("tower.backbone.").replace(".qkv.qkv.", ".qkv.").replace(".base.", ".")


def stock_tensor(stock: dict, key: str, backbone):
    """``ArgusPolicy`` tensor ``key`` (under ``tower.backbone.``) from timm's DINOv2 weights ``stock``. The position
    embedding is DINOv2's 37 x 37 grid resized to ``backbone``'s (48 x 82), as timm does when it loads pretrained
    weights at another image size (``checkpoint_filter_fn``: bicubic, antialiased)."""
    name = stock_name(key)
    if name != "pos_embed":
        return stock[name]
    from timm.layers import resample_abs_pos_embed

    prefix = 0 if getattr(backbone, "no_embed_class", False) else backbone.num_prefix_tokens
    return resample_abs_pos_embed(
        stock[name], new_size=backbone.patch_embed.grid_size, num_prefix_tokens=prefix, interpolation="bicubic",
        antialias=True,
    )


def load_policy(model: str, weights: str | None = None, device="cpu", flow_steps=None) -> ArgusPolicy:
    """The released policy ``model``, for both camera rigs, in eval mode on ``device``.

    ``weights``: a local checkpoint file (else the release's, downloaded and cached). Its DINOv2 backbone weights
    are timm's, downloaded and cached too (``argus.hub.BACKBONES``). ``flow_steps``: the trajectory head's Euler steps
    (default: the checkpoint's, 10, as in the paper)."""
    ckpt = load_state(weights or model)
    if ckpt.get("format") != FORMAT:
        raise ValueError(f"{weights or model}: not an Argus release checkpoint")
    c = ckpt["config"]
    config = dict(
        cameras={rig: c["cameras"][rig] for rig in RIGS},
        tower_model=c["tower_model"],
        lora_rank=c["lora_rank"],
        plan_dt=c["plan_dt"],
        flow_steps=c["flow_steps"] if flow_steps is None else flow_steps,
        release=c,
    )
    policy = ArgusPolicy(config)
    state = dict(ckpt["state_dict"])
    for rig in RIGS:
        state.update({f"rigs.{rig}.{RIG_TENSORS[k]}": v for k, v in ckpt["tracks"][rig].items()})
    # the backbone tensors the checkpoint leaves out are DINOv2's own
    stock = load_backbone(c["tower_model"])
    for key in policy.state_dict():
        if key.startswith("tower.backbone.") and key not in state:
            state[key] = stock_tensor(stock, key, policy.tower.backbone)
    policy.load_state_dict(state, strict=True)
    return policy.eval().to(device)


def argus_dinov2_vits14(*, weights: str | None = None, **kwargs) -> ArgusPolicy:
    """Argus with a DINOv2 ViT-S/14 (reg4) image backbone."""
    return load_policy("argus_dinov2_vits14", weights, **kwargs)


def argus_dinov2_vitb14(*, weights: str | None = None, **kwargs) -> ArgusPolicy:
    """Argus+ : Argus with a DINOv2 ViT-B/14 (reg4) image backbone."""
    return load_policy("argus_dinov2_vitb14", weights, **kwargs)
