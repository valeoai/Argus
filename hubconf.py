# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""torch.hub entry points of the released Argus camera policies.

    import torch
    policy = torch.hub.load("valeoai/Argus", "argus_dinov2_vitb14")             # Argus+ (DINOv2 ViT-B/14)
    policy = torch.hub.load("valeoai/Argus", "argus_dinov2_vits14")             # Argus (DINOv2 ViT-S/14)
    policy = torch.hub.load("valeoai/Argus", "argus_dinov2_vitb14", weights="/path/argus_dinov2_vitb14.pth")

The weights are downloaded from the GitHub release on first use (``argus/hub.py``; a checkpoint over GitHub's 2 GiB
asset limit is reassembled from its parts), with the DINOv2 weights they start from (timm's, from the Hugging Face
hub), and checked against their SHA-256.
"""

from argus.models import argus_dinov2_vitb14  # noqa: F401
from argus.models import argus_dinov2_vits14  # noqa: F401

dependencies = ["torch", "timm", "safetensors"]
