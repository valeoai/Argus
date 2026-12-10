# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Download and cache the released Argus weights (GitHub release assets) and the DINOv2 backbones they start from.

A release checkpoint holds what the alignment trained (the LoRA adapters, scene tokens, adapter and heads) and not the
DINOv2 weights, which it left untouched: those are DINOv2's own (timm's ``*_reg4_dinov2.lvd142m`` files), downloaded
from the Hugging Face hub at a pinned revision (``BACKBONES``), and their position embedding resized to the policy's
image size by the loader as timm resizes it (``argus.models.stock_tensor``).

A GitHub release asset is capped at 2 GiB, so a checkpoint larger than that is published as consecutive
parts (``<name>.part_aa``, ``<name>.part_ab``, ...) that are concatenated back after download, as
``split -b`` wrote them. Every file is checked against the SHA-256 recorded in ``WEIGHTS`` or ``BACKBONES``.

The files land in torch hub's cache (``$TORCH_HOME/hub/checkpoints``, or ``ARGUS_CACHE``), so a model is
downloaded once. Compute nodes without internet: download on a login node first (``python -m argus.hub
download``: the checkpoints and their backbones), or pass ``weights=<local file>`` to the model constructor (its
backbone must then be in the cache too).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass

import torch

RELEASE_URL = "https://github.com/valeoai/Argus/releases/download/{tag}/{name}"
HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/model.safetensors"


@dataclass(frozen=True)
class Asset:
    """One downloaded file: its name in the cache, its URL (by default the release asset ``tag``/``name``), its
    SHA-256, and, when it was split to fit GitHub's 2 GiB asset limit, the number of parts (``part_aa``,
    ``part_ab``, ...)."""

    name: str
    tag: str
    sha256: str
    parts: int = 1
    url: str | None = None

    def urls(self) -> list[str]:
        if self.url is not None:
            return [self.url]
        if self.parts == 1:
            return [RELEASE_URL.format(tag=self.tag, name=self.name)]
        return [RELEASE_URL.format(tag=self.tag, name=f"{self.name}.part_{s}") for s in part_suffixes(self.parts)]


#: The released checkpoints, by model name. Filled by ``tools/make_release.py`` (its output is pasted here).
WEIGHTS: dict[str, Asset] = {
    "argus_dinov2_vits14": Asset(
        "argus_dinov2_vits14.pth", "v1.0.0", "b9bc256dd57ca749a8ab374751d2c227de72180a5f0dc314cbd6cf028e40e79f"
    ),
    "argus_dinov2_vitb14": Asset(
        "argus_dinov2_vitb14.pth", "v1.0.0", "81553e07b58f8f40791c51191c2300a8bfc092fe20fc2b18365a7801538a30b8"
    ),
}


def _hf(model: str, revision: str, sha: str) -> Asset:
    return Asset(f"{model}.safetensors", "", sha, url=HF_URL.format(repo=f"timm/{model}", revision=revision))


#: The DINOv2 weights each checkpoint starts from, by timm model name (a checkpoint's ``config["tower_model"]``): timm's
#: Hugging Face files, at the revision the policies were trained from (same SHA-256).
BACKBONES: dict[str, Asset] = {
    "vit_small_patch14_reg4_dinov2.lvd142m": _hf(
        "vit_small_patch14_reg4_dinov2.lvd142m",
        "c04b5193082a8d5b0c4856c7937384a48136c5de",
        "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d",
    ),
    "vit_base_patch14_reg4_dinov2.lvd142m": _hf(
        "vit_base_patch14_reg4_dinov2.lvd142m",
        "3b06466a5548c52b8b98822e1390987695fcbf82",
        "c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006",
    ),
}

#: The backbone of each released model (to download both at once).
MODEL_BACKBONE = {
    "argus_dinov2_vits14": "vit_small_patch14_reg4_dinov2.lvd142m",
    "argus_dinov2_vitb14": "vit_base_patch14_reg4_dinov2.lvd142m",
}


def part_suffixes(n: int) -> list[str]:
    """``split``'s default suffixes for ``n`` parts: ``aa``, ``ab``, ..., ``az``, ``ba``, ..."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    if n > len(letters) ** 2:
        raise ValueError(f"{n} parts: more than split's two-letter suffixes")
    return [letters[i // 26] + letters[i % 26] for i in range(n)]


def cache_dir() -> str:
    root = os.environ.get("ARGUS_CACHE") or os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(root, exist_ok=True)
    return root


def sha256(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dst: str, progress: bool) -> None:
    # torch.hub's downloader writes to a temporary file first and moves it in place, so an interrupted download
    # never leaves a truncated file under the final name.
    torch.hub.download_url_to_file(url, dst, progress=progress)


def fetch_asset(asset: Asset, progress: bool = True) -> str:
    """The local path of ``asset``, downloaded (and reassembled from its parts) on first use."""
    path = os.path.join(cache_dir(), asset.name)
    if os.path.isfile(path):
        if asset.sha256 == "TBD" or sha256(path) == asset.sha256:
            return path
        print(f"argus: {path} does not match its SHA-256, downloading it again", file=sys.stderr)
        os.remove(path)
    with tempfile.TemporaryDirectory(dir=cache_dir()) as tmp:
        local = []
        for i, url in enumerate(asset.urls()):
            dst = os.path.join(tmp, f"{asset.name}.{i}")
            _download(url, dst, progress)
            local.append(dst)
        joined = os.path.join(tmp, asset.name)
        with open(joined, "wb") as out:
            for part in local:
                with open(part, "rb") as f:
                    shutil.copyfileobj(f, out, length=1 << 24)
                os.remove(part)
        if asset.sha256 != "TBD":
            got = sha256(joined)
            if got != asset.sha256:
                raise RuntimeError(f"{asset.name}: SHA-256 {got}, expected {asset.sha256}")
        os.replace(joined, path)
    return path


def fetch(model: str, progress: bool = True) -> str:
    """The local path of released model ``model``'s checkpoint, downloaded on first use."""
    if model not in WEIGHTS:
        raise ValueError(f"unknown model {model!r}; released: {', '.join(sorted(WEIGHTS))}")
    return fetch_asset(WEIGHTS[model], progress)


def load_state(model_or_path: str, progress: bool = True) -> dict:
    """The released checkpoint dict (``{"config": ..., "state_dict": ...}``) of a model name or a local file."""
    path = model_or_path if os.path.isfile(model_or_path) else fetch(model_or_path, progress)
    return torch.load(path, map_location="cpu", weights_only=True)


def load_backbone(tower_model: str, progress: bool = True) -> dict:
    """The DINOv2 weights (timm's names) a checkpoint with ``config["tower_model"] == tower_model`` starts from."""
    if tower_model not in BACKBONES:
        raise ValueError(f"no DINOv2 weights known for {tower_model!r}; known: {', '.join(sorted(BACKBONES))}")
    from safetensors.torch import load_file

    return load_file(fetch_asset(BACKBONES[tower_model], progress))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Download the released Argus weights and their DINOv2 backbones.")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download models (default: all) and their backbones; print their paths")
    d.add_argument("models", nargs="*", default=sorted(WEIGHTS))
    sub.add_parser("list", help="list the released models")
    args = p.parse_args(argv)
    if args.cmd == "list":
        for name, a in sorted(WEIGHTS.items()):
            print(f"{name}\t{a.tag}/{a.name}\t{a.parts} part(s)\tbackbone {MODEL_BACKBONE[name]}")
        return
    for m in args.models:
        print(fetch(m))
        print(fetch_asset(BACKBONES[MODEL_BACKBONE[m]]))


if __name__ == "__main__":
    main()
