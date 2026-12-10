# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""The Argus camera policy: a DINOv2 image encoder aligned to Argus-Raster's frozen driving head and its trajectory head.

    images (B, V, 3, 672, 1148) uint8, the rig's cameras in ``ArgusPolicy.cameras[rig]`` order
      -> DINOv2-reg4 ViT (+ LoRA, 16 scene tokens per camera, camera ray codes) -> neck      (B, V, 16, 256)
      -> adapter A (per-slot linear + token mixer)                                           (B, V, 16, 128)
      -> scene pooler P (32 latents)                                                         (B, 32, 128)
    ego (B, 10), conditioning (B, 27) -> one token each; stage-2 tokens [ego, conditioning, latents]  (B, 34, 128)
      -> read-out transformer (frozen, GTrXL blocks, 8 [ACT] + 8 [VAL] tokens)              act, val (B, 1024)
      -> action head (12 jerk actions), value head
      -> flow-matching trajectory head, conditioned on the argmax action                    plan (B, 10, 3)

The plan is 10 poses (x, y, yaw) of the ego's bounding-box centre, 0.3 s apart (0.3 ... 3.0 s), in the frame of the
box centre at the decision time (x forward, y left, yaw counter-clockwise), in metres and radians.

One policy drives from either camera rig it was aligned on ("pai": the five PhysicalAI-AV cameras of AlpaSim's PAI
track; "nuplan": the nuPlan rig's front, back, left and right cameras), named at each call. Only a few camera-indexed
tensors are a rig's own (``Rig``); every other weight is shared.

Everything runs in float32, as the evaluations of the paper did. The module and parameter names follow the training
code's, so the released checkpoint is its tensors renamed, not converted.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

#: The image size the policy reads (W x H): 1148 / 14 = 82 and 672 / 14 = 48 patches.
IMAGE_W, IMAGE_H = 1148, 672
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
#: The four nuPlan cameras whose own scene-token row the tower keeps (DrivoR's order); any other camera starts from
#: their mean.
SCENE_TOKEN_CAMERAS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")
RAY_CODE_CHANNELS = 128
SCENE_RAY_HIDDEN = 256
GTRXL_GATE_BIAS = 2.0
#: The 12 actions: longitudinal jerk JERK_LONG[a // 3] and lateral jerk JERK_LAT[a % 3], in m/s^3.
JERK_LONG = (-15.0, -4.0, 0.0, 4.0)
JERK_LAT = (-4.0, 0.0, 4.0)


# --------------------------------------------------------------------------------------------------------------------
# Image tower: timm DINOv2-reg4 with LoRA, scene tokens and camera ray codes
# --------------------------------------------------------------------------------------------------------------------


class LoRAQkv(nn.Module):
    """Rank-r updates of the query and value thirds of a timm block's fused ``qkv``, folded into its weight (no
    scaling factor)."""

    def __init__(self, qkv: nn.Linear, rank: int):
        super().__init__()
        d = qkv.in_features
        self.qkv = qkv
        self.linear_a_q = nn.Linear(d, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, d, bias=False)
        self.linear_a_v = nn.Linear(d, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, d, bias=False)

    def forward(self, x):
        d = self.qkv.in_features
        w = self.qkv.weight.clone()
        w[:d] += self.linear_b_q.weight @ self.linear_a_q.weight
        w[-d:] += self.linear_b_v.weight @ self.linear_a_v.weight
        return F.linear(x, w, self.qkv.bias)


class LoRALinear(nn.Module):
    """``base(x) + lora_b(lora_a(x))`` (no scaling factor)."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(x))


class CameraRays(nn.Module):
    """The projections of the cameras' ray codes (``Rig.patch_codes``, ``Rig.camera_codes``): one shift per patch
    token, and one per scene token."""

    def __init__(self, scene_tokens: int, dim: int):
        super().__init__()
        self.patch = nn.Linear(RAY_CODE_CHANNELS, dim)
        self.scene_tokens = scene_tokens
        self.scene = nn.Sequential(
            nn.Linear(RAY_CODE_CHANNELS, SCENE_RAY_HIDDEN), nn.GELU(), nn.Linear(SCENE_RAY_HIDDEN, scene_tokens * dim)
        )

    def patch_shift(self, patch_codes):
        return self.patch(patch_codes)  # (cams, patches, dim)

    def scene_shift(self, camera_codes):
        return self.scene(camera_codes).unflatten(-1, (self.scene_tokens, -1))  # (cams, scene tokens, dim)


class Tower(nn.Module):
    """The image backbone B: a DINOv2-reg4 ViT that reads 16 learned scene tokens per camera in front of its own
    tokens, and returns them through a linear neck: ``(B, V, 16, 256)``."""

    def __init__(self, model_name: str, lora_rank: int = 32, scene_tokens: int = 16, embed_dim: int = 256):
        super().__init__()
        import timm

        self.backbone = timm.create_model(model_name, pretrained=False, img_size=(IMAGE_H, IMAGE_W), num_classes=0)
        m = self.backbone
        if getattr(m, "dynamic_img_size", False):
            raise ValueError(f"{model_name}: expected a fixed image size")
        dim = m.embed_dim
        for block in m.blocks:
            block.attn.qkv = LoRAQkv(block.attn.qkv, lora_rank)
            block.attn.proj = LoRALinear(block.attn.proj, lora_rank)
            block.mlp.fc1 = LoRALinear(block.mlp.fc1, lora_rank)
            block.mlp.fc2 = LoRALinear(block.mlp.fc2, lora_rank)
        self.num_prefix_tokens = m.num_prefix_tokens  # cls + 4 registers
        self.num_scene_tokens = scene_tokens
        self.scene_tokens = nn.Parameter(torch.zeros(len(SCENE_TOKEN_CAMERAS), scene_tokens, dim))
        self.neck = nn.Linear(dim, embed_dim)
        patch = m.patch_embed.patch_size[0]
        self.num_patches = (IMAGE_H // patch) * (IMAGE_W // patch)
        self.rays = CameraRays(scene_tokens, dim)
        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images, rig: Rig):
        """``images`` ``(B, V, 3, 672, 1148)``, uint8 or float in [0, 1]: ``rig``'s cameras, in its order."""
        b, v = images.shape[:2]
        if v != len(rig.cameras) or tuple(images.shape[-2:]) != (IMAGE_H, IMAGE_W):
            raise ValueError(
                f"expected (B, {len(rig.cameras)}, 3, {IMAGE_H}, {IMAGE_W}) for cameras {rig.cameras}, "
                f"got {tuple(images.shape)}"
            )
        x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        x = x.reshape(b * v, *x.shape[2:])
        x = (x - self.pixel_mean) / self.pixel_std
        m, k, n = self.backbone, self.num_scene_tokens, self.num_prefix_tokens
        y = m._pos_embed(m.patch_embed(x))  # [cls, reg x4, patches], the position code on the patches only
        patches = y[:, n:].unflatten(0, (b, v)) + self.rays.patch_shift(rig.patch_codes).to(y.dtype)
        y = torch.cat([y[:, :n], patches.flatten(0, 1)], dim=1)
        index = rig.camera_index
        scene = self.scene_tokens.index_select(0, index.clamp_min(0))
        scene = torch.where((index >= 0)[:, None, None], scene, self.scene_tokens.mean(0, keepdim=True))
        scene = scene + self.rays.scene_shift(rig.camera_codes)
        scene = scene.unsqueeze(0).expand(b, -1, -1, -1).reshape(b * v, k, -1)
        y = torch.cat([scene.to(y.dtype), y], dim=1)
        y = m.norm_pre(m.patch_drop(y))
        y = m.norm(m.blocks(y))
        return self.neck(y[:, :k]).reshape(b, v, k, -1)


# --------------------------------------------------------------------------------------------------------------------
# Adapter A and scene pooler P
# --------------------------------------------------------------------------------------------------------------------


class SlotLinear(nn.Module):
    """One linear map per (camera, token) slot: ``(B, V, T, in) -> (B, V, T, out)``."""

    def __init__(self, cams, tokens, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cams, tokens, d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(cams, tokens, d_out))

    def forward(self, x):
        return torch.einsum("bvti,vtoi->bvto", x, self.weight) + self.bias


class Rig(nn.Module):
    """A camera rig's own tensors, all camera-indexed: its cameras' ray codes (fixed buffers, from the nominal
    calibration the policy was aligned with), and adapter A's per-slot map and token positions."""

    def __init__(self, cameras, patches: int, scene_tokens: int = 16, d_in: int = 256, d_out: int = 128, width: int = 256):
        super().__init__()
        self.cameras = list(cameras)
        cams = len(self.cameras)
        self.register_buffer("patch_codes", torch.zeros(cams, patches, RAY_CODE_CHANNELS))
        self.register_buffer("camera_codes", torch.zeros(cams, RAY_CODE_CHANNELS))
        self.slots = SlotLinear(cams, scene_tokens, d_in, d_out)
        self.pos = nn.Parameter(torch.zeros(1, cams * scene_tokens, width))
        # the scene-token row each camera starts from (-1: their mean)
        index = [SCENE_TOKEN_CAMERAS.index(c) if c in SCENE_TOKEN_CAMERAS else -1 for c in self.cameras]
        self.register_buffer("camera_index", torch.tensor(index, dtype=torch.long), persistent=False)


class TokenMixerAdapter(nn.Module):
    """The rig's per-slot map (``Rig.slots``) plus a transformer over all ``V x 16`` tokens (at ``Rig.pos``)."""

    def __init__(self, d_in=256, d_out=128, width=256, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, d_out)

    def forward(self, x, rig: Rig):
        b, v, t, _ = x.shape
        h = self.blocks(self.inp(x.flatten(1, 2)) + rig.pos)
        return rig.slots(x) + self.out(self.norm(h)).view(b, v, t, -1)


class GRUGate(nn.Module):
    """GTrXL's gated residual ``(1 - z) x + z h`` of the stream ``x`` and the branch ``y``."""

    def __init__(self, channels):
        super().__init__()
        self.w = nn.Linear(channels, 3 * channels, bias=False)
        self.u_rz = nn.Linear(channels, 2 * channels, bias=False)
        self.u_g = nn.Linear(channels, channels, bias=False)
        self.bias = nn.Parameter(torch.full((channels,), GTRXL_GATE_BIAS))

    def forward(self, x, y):
        c = x.shape[-1]
        u = torch.cat([self.u_rz.weight, self.u_rz.weight.new_zeros(c, c)], dim=0)
        wr, wz, wg = F.linear(torch.cat([y, x], dim=-1), torch.cat([self.w.weight, u], dim=1)).chunk(3, dim=-1)
        r = torch.sigmoid(wr)
        z = torch.sigmoid(wz - self.bias.to(wz.dtype))
        h = torch.tanh(wg + self.u_g(r * x))
        return (1 - z) * x + z * h


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = GRUGate(channels)

    def forward(self, x, branch):
        return self.gate(x, F.relu(branch))


def _mlp(channels, ratio=4):
    hidden = int(channels * ratio)
    return nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Dropout(0.0), nn.Linear(hidden, channels), nn.Dropout(0.0))


def _heads(x, h):
    """``(B, L, h d) -> (B, h, L, d)``."""
    return x.unflatten(-1, (h, -1)).transpose(1, 2)


def _merge(x):
    """``(B, h, L, d) -> (B, L, h d)``."""
    return x.transpose(1, 2).flatten(2)


class CrossBlock(nn.Module):
    """Pre-LN cross-attention block with GTrXL residuals: queries ``x`` read the context ``ctx``."""

    def __init__(self, channels, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.ln_q = nn.LayerNorm(channels)
        self.ln_kv = nn.LayerNorm(channels)
        self.q_proj = nn.Linear(channels, channels)
        self.kv_proj = nn.Linear(channels, 2 * channels)
        self.out_proj = nn.Linear(channels, channels)
        self.ln2 = nn.LayerNorm(channels)
        self.mlp = _mlp(channels)
        self.res_attn = Residual(channels)
        self.res_mlp = Residual(channels)

    def forward(self, x, ctx):
        h = self.num_heads
        q = _heads(self.q_proj(self.ln_q(x)), h)
        k, v = (_heads(z, h) for z in self.kv_proj(self.ln_kv(ctx)).chunk(2, dim=-1))
        x = self.res_attn(x, self.out_proj(_merge(F.scaled_dot_product_attention(q, k, v))))
        return self.res_mlp(x, self.mlp(self.ln2(x)))


class ScenePooler(nn.Module):
    """32 learned latents read the camera tokens (and one learned null token)."""

    def __init__(self, channels=128, num_latents=32, num_heads=4, num_layers=1):
        super().__init__()
        self.latents = nn.Parameter(torch.zeros(1, num_latents, channels))
        self.null = nn.Parameter(torch.zeros(1, 1, channels))
        self.blocks = nn.ModuleList(CrossBlock(channels, num_heads) for _ in range(num_layers))

    def forward(self, ctx):
        ctx = torch.cat([self.null.expand(ctx.shape[0], -1, -1).to(ctx.dtype), ctx], dim=1)
        x = self.latents.expand(ctx.shape[0], -1, -1).to(ctx.dtype)
        for block in self.blocks:
            x = block(x, ctx)
        return x


class LatentAdapter(nn.Module):
    """Adapter A then pooler P: the tower's ``(B, V, 16, 256)`` -> the head's scene latents ``(B, 32, 128)``."""

    def __init__(self):
        super().__init__()
        self.tokens = TokenMixerAdapter()
        self.pooler = ScenePooler()

    def forward(self, readout, rig: Rig):
        return self.pooler(self.tokens(readout.float(), rig).flatten(1, 2))


# --------------------------------------------------------------------------------------------------------------------
# The frozen driving head H
# --------------------------------------------------------------------------------------------------------------------


class VectorEncoder(nn.Module):
    """A fixed-size feature vector (ego state, conditioning) -> one 128-wide token."""

    def __init__(self, in_features, size=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_features, size), nn.LayerNorm(size), nn.GELU(), nn.Dropout(0.0), nn.Linear(size, size))

    def forward(self, x):
        return self.mlp(x)[:, None]


class ReadoutBlock(nn.Module):
    """Self-attention over the scene tokens; read-out tokens attend to the scene and to themselves only."""

    def __init__(self, channels, num_heads, num_readout):
        super().__init__()
        self.num_heads = num_heads
        self.num_readout = num_readout
        self.ln1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out_proj = nn.Linear(channels, channels)
        self.ln2 = nn.LayerNorm(channels)
        self.mlp = _mlp(channels)
        self.res_attn = Residual(channels)
        self.res_mlp = Residual(channels)

    def scene_only(self, x):
        """The read-outs sit this block out: only the scene rows are updated."""
        r, h = self.num_readout, self.num_heads
        q, k, v = (_heads(z, h) for z in self.qkv(self.ln1(x[:, r:])).chunk(3, dim=-1))
        attn = _merge(F.scaled_dot_product_attention(q, k, v))
        scene = self.res_attn(x[:, r:], self.out_proj(attn))
        scene = self.res_mlp(scene, self.mlp(self.ln2(scene)))
        return torch.cat([x[:, :r], scene], dim=1)

    def readouts_only(self, x):
        """The read-out rows of the block's output, ``(B, R, C)``."""
        r, h, c = self.num_readout, self.num_heads, x.shape[-1]
        normed = self.ln1(x)
        q_r, k_r, v_r = (_heads(z, h) for z in self.qkv(normed[:, :r]).chunk(3, dim=-1))
        k_s, v_s = (_heads(z, h) for z in F.linear(normed[:, r:], self.qkv.weight[c:], self.qkv.bias[c:]).chunk(2, dim=-1))
        scale = q_r.shape[-1] ** -0.5
        scene_scores = (q_r @ k_s.transpose(-2, -1)) * scale
        self_scores = (q_r * k_r).sum(-1, keepdim=True) * scale
        weights = torch.cat([scene_scores, self_scores], dim=-1).softmax(dim=-1)
        readout = _merge(weights[..., :-1] @ v_s + weights[..., -1:] * v_r)
        y = self.res_attn(x[:, :r], self.out_proj(readout))
        return self.res_mlp(y, self.mlp(self.ln2(y)))


class ReadoutTransformer(nn.Module):
    """4 blocks over the 34 stage-2 tokens, read by 8 [ACT] and 8 [VAL] tokens in the last block: ``(B, 2048)``."""

    def __init__(self, channels=128, num_heads=4, num_layers=4, readout_tokens=8, readout_layers=1):
        super().__init__()
        self.num_readout = 2 * readout_tokens
        self.readout_start = num_layers - readout_layers
        self.readout = nn.Parameter(torch.zeros(1, self.num_readout, channels))
        self.blocks = nn.ModuleList(ReadoutBlock(channels, num_heads, self.num_readout) for _ in range(num_layers))
        self.ln_out = nn.LayerNorm(channels)
        if self.readout_start != num_layers - 1:
            raise NotImplementedError("the released head reads out in its last block only")

    def forward(self, tokens):
        x = torch.cat([self.readout.expand(tokens.shape[0], -1, -1).to(tokens.dtype), tokens], dim=1)
        for block in self.blocks[:-1]:
            x = block.scene_only(x)
        return self.ln_out(self.blocks[-1].readouts_only(x)).flatten(1)


# --------------------------------------------------------------------------------------------------------------------
# Flow-matching trajectory head
# --------------------------------------------------------------------------------------------------------------------


def flow_time_embedding(time, channels):
    # The sinusoidal timestep embedding, as in OpenAI's GLIDE (timestep_embedding, MIT); written here, not copied.
    half = channels // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=time.device, dtype=torch.float32) / half)
    angles = 1000.0 * time.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def _modulate(x, shift, scale):
    # The adaLN modulation formula of the DiT paper (Peebles & Xie, 2023); no code from the DiT repository.
    return x * (1.0 + scale) + shift


class FlowBlock(nn.Module):
    """adaLN-Zero block: self-attention over the waypoints, cross-attention to the scene, MLP."""

    def __init__(self, width, num_heads, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.norm_self = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.self_out = nn.Linear(width, width)
        self.norm_cross = nn.LayerNorm(width, elementwise_affine=False)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.cross_out = nn.Linear(width, width)
        self.norm_mlp = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(width, width * mlp_ratio), nn.GELU(), nn.Linear(width * mlp_ratio, width))
        self.modulation = nn.Linear(width, 9 * width)

    def scene_keys(self, memory):
        keys, values = self.key_value(memory).chunk(2, dim=-1)
        return _heads(keys, self.num_heads), _heads(values, self.num_heads)

    def forward(self, x, condition, keys, values):
        h = self.num_heads
        sh_s, sc_s, g_s, sh_c, sc_c, g_c, sh_m, sc_m, g_m = self.modulation(condition)[:, None].chunk(9, dim=-1)
        u = _modulate(self.norm_self(x), sh_s, sc_s)
        q, k, v = (_heads(z, h) for z in self.qkv(u).chunk(3, dim=-1))
        x = x + g_s * self.self_out(_merge(F.scaled_dot_product_attention(q, k, v)))
        u = _modulate(self.norm_cross(x), sh_c, sc_c)
        x = x + g_c * self.cross_out(_merge(F.scaled_dot_product_attention(_heads(self.query(u), h), keys, values)))
        u = _modulate(self.norm_mlp(x), sh_m, sc_m)
        return x + g_m * self.mlp(u)


class FlowPlanHead(nn.Module):
    """Rectified-flow denoiser over the plan's 10 normalised increments ``(dx, dy, cos dyaw - 1, sin dyaw)``,
    conditioned on the [ACT] read-out, the stage-2 tokens and the chosen action."""

    def __init__(self, num_poses=10, latent_dim=1024, context_dim=128, width=128, num_layers=4, num_heads=4, num_actions=12):
        super().__init__()
        self.num_poses = num_poses
        self.width = width
        self.plan_in = nn.Linear(4, width)
        self.position = nn.Parameter(torch.zeros(num_poses, width))
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.latent_condition = nn.Linear(latent_dim, width)
        self.latent_token = nn.Linear(latent_dim, width)
        self.context_proj = nn.ModuleList([nn.Linear(context_dim, width)])
        self.memory_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(FlowBlock(width, num_heads) for _ in range(num_layers))
        self.final_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_modulation = nn.Linear(width, 2 * width)
        self.plan_out = nn.Linear(width, 4)
        self.action_condition = nn.Parameter(torch.zeros(num_actions + 1, width))  # the last row: no action

    def sample(self, latent, context, action, steps, noise=None):
        memory = self.memory_norm(torch.cat([self.latent_token(latent)[:, None], self.context_proj[0](context)], dim=1))
        keys_values = [block.scene_keys(memory) for block in self.blocks]
        condition0 = self.latent_condition(latent) + self.action_condition[action]
        plan = latent.new_zeros(latent.shape[0], self.num_poses, 4) if noise is None else noise
        dt = 1.0 / steps
        for step in range(steps):
            time = torch.full((plan.shape[0],), step * dt, device=plan.device, dtype=plan.dtype)
            condition = F.silu(condition0 + self.time_mlp(flow_time_embedding(time, self.width)))
            x = self.plan_in(plan) + self.position
            for block, (keys, values) in zip(self.blocks, keys_values):
                x = block(x, condition, keys, values)
            shift, scale = self.final_modulation(condition)[:, None].chunk(2, dim=-1)
            plan = plan + dt * self.plan_out(_modulate(self.final_norm(x), shift, scale))
        return plan


def decode_increments(increments, increment_scale):
    """``(B, K, 3)`` poses (x, y, yaw) in the frame of the ego at t from the normalised increments ``(B, K, 4)``."""
    raw = increments * increment_scale.to(increments)
    positions = torch.cumsum(raw[..., :2], dim=-2)
    heading = torch.cumsum(torch.atan2(raw[..., 3], 1.0 + raw[..., 2]), dim=-1)
    return torch.cat([positions, heading.unsqueeze(-1)], dim=-1)


# --------------------------------------------------------------------------------------------------------------------
# The policy
# --------------------------------------------------------------------------------------------------------------------


class ArgusPolicy(nn.Module):
    """Argus, for each camera rig it was aligned on (``config["cameras"]``: rig name -> its cameras). See the module
    docstring.

    ``forward(images, ego, conditioning, rig)`` returns a dict:
      - ``logits`` ``(B, 12)`` over the jerk actions, ``value`` ``(B,)``;
      - ``plan`` ``(B, 10, 3)``: box-centre poses (x, y, yaw) at ``plan_dt``, 2 x ``plan_dt``, ... in the ego's
        box-centre frame at t (metres, radians);
      - ``action`` ``(B,)``, the argmax action the plan is conditioned on.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        self.plan_dt = float(config["plan_dt"])
        self.flow_steps = int(config["flow_steps"])
        self.tower = Tower(config["tower_model"], lora_rank=int(config["lora_rank"]))
        self.rigs = nn.ModuleDict({name: Rig(cams, self.tower.num_patches) for name, cams in config["cameras"].items()})
        #: Each rig's cameras, in the order ``images`` holds them.
        self.cameras = {name: rig.cameras for name, rig in self.rigs.items()}
        self.adapter = LatentAdapter()
        self.encoders = nn.ModuleDict({"ego": VectorEncoder(10), "conditioning": VectorEncoder(27)})
        self.transformer = ReadoutTransformer()
        self.actor_head = nn.Linear(1024, len(JERK_LONG) * len(JERK_LAT))
        self.critic_head = nn.Linear(1024, 1)
        self.trajectory_head = FlowPlanHead()
        self.register_buffer("increment_scale", torch.ones(4))

    @property
    def device(self):
        return self.increment_scale.device

    def rig(self, name: str) -> Rig:
        if name not in self.rigs:
            raise ValueError(f"rig must be one of {tuple(self.rigs)}, got {name!r}")
        return self.rigs[name]

    def scene_latents(self, images, rig: str):
        """``(B, 32, 128)``: the scene latents the head reads, from the photos of ``rig``'s cameras."""
        r = self.rig(rig)
        return self.adapter(self.tower(images, r), r)

    @torch.no_grad()
    def forward(self, images, ego, conditioning, rig: str, flow_steps=None):
        latents = self.scene_latents(images, rig)
        tokens = torch.cat([self.encoders["ego"](ego.float()), self.encoders["conditioning"](conditioning.float()), latents], dim=1)
        out = self.transformer(tokens)
        act, val = out[:, :1024], out[:, 1024:]
        logits = self.actor_head(act)
        value = self.critic_head(val)[:, 0]
        action = logits.argmax(-1)
        steps = self.flow_steps if flow_steps is None else int(flow_steps)
        increments = self.trajectory_head.sample(act, tokens, action, steps)
        plan = decode_increments(increments, self.increment_scale)
        return {"logits": logits, "value": value, "action": action, "plan": plan}
