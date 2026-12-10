# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the release plumbing and the drivers' geometry (no weights, no simulator): `pytest tests/`."""

import hashlib
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "alpasim"), os.path.join(ROOT, "hugsim")]

from argus import hub  # noqa: E402
from argus.inputs import conditioning_features, ego_features, route_goals  # noqa: E402

CFG = dict(obs_norm_speed_mps=60.0, max_veh_width=5.0, max_veh_len=10.0, steering_max=0.667, max_goal_position=200.0,
           max_goal_z=12.0, conditioning=[0.0] * 18)


def test_chunked_release_is_joined_and_checked(tmp_path, monkeypatch):
    """A checkpoint split by tools/make_release.py is fetched part by part, joined, and checked against its SHA-256."""
    src = tmp_path / "argus_test.pth"
    src.write_bytes(os.urandom(5_000_000))
    out = tmp_path / "release"
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_release.py"), str(src), "--tag", "vX",
                    "--out", str(out), "--part-bytes", "2000000"], check=True, capture_output=True)
    parts = sorted(p.name for p in out.iterdir() if ".part_" in p.name)
    assert parts == ["argus_test.pth.part_aa", "argus_test.pth.part_ab", "argus_test.pth.part_ac"]
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    monkeypatch.setattr(hub, "RELEASE_URL", "file://" + str(out) + "/{name}")
    monkeypatch.setenv("ARGUS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setitem(hub.WEIGHTS, "argus_test", hub.Asset("argus_test.pth", "vX", digest, parts=3))
    path = hub.fetch("argus_test", progress=False)
    assert open(path, "rb").read() == src.read_bytes()
    monkeypatch.setitem(hub.WEIGHTS, "argus_test", hub.Asset("argus_test.pth", "vX", "0" * 64, parts=3))
    os.remove(path)
    with pytest.raises(RuntimeError, match="SHA-256"):
        hub.fetch("argus_test", progress=False)


def test_route_goals_along_a_straight_route():
    route = np.stack([np.linspace(-20, 200, 221), np.full(221, 1.0)], axis=1)
    goals = route_goals(route)
    np.testing.assert_allclose(goals[:, 0], [40.0, 60.0, 80.0], atol=1e-9)
    np.testing.assert_allclose(goals[:, 1], 1.0)


def test_route_goals_start_ahead_and_end():
    """A route starting 40 m ahead is reached from the ego; goals past its end sit on its end."""
    route = np.array([[40.0, 0.0], [70.0, 0.0]])
    goals = route_goals(route)
    np.testing.assert_allclose(goals[:, 0], [40.0, 60.0, 70.0])
    assert np.allclose(route_goals(np.zeros((0, 2)))[:, 0], [40.0, 60.0, 80.0])


def test_feature_blocks():
    ego = ego_features(CFG, speed=12.0, width=2.0, length=5.0, steer=0.1, a_long=-3.0, a_lat=8.0, speed_limit=40.0)
    np.testing.assert_allclose(ego, [0.2, 0.4, 0.5, 0.1 / 0.667, -0.2, 1.0, 40 / 60, 1, 0, 0], rtol=1e-6)
    cond = conditioning_features(CFG, [[40, 0, 0], [60, 2, 0], [80, 4, 1.2]])
    assert cond.shape == (27,) and cond.dtype == np.float32
    np.testing.assert_allclose(cond[18:], [0.2, 0, 0, 0.3, 0.01, 0, 0.4, 0.02, 0.1], rtol=1e-6)


def test_tractrix_straight_and_turn():
    from argus_alpasim.geometry import rear_axle_plan

    straight = np.stack([np.arange(1, 11) * 3.0, np.zeros(10), np.zeros(10)], axis=1)
    np.testing.assert_allclose(rear_axle_plan(straight, 1.5), straight, atol=1e-12)
    # a centre path on a circle: the rear axle trails inside it, the heading follows the path
    r, off = 20.0, 1.5
    a = np.linspace(0.05, 0.5, 10)
    centre = np.stack([r * np.sin(a), r * (1 - np.cos(a)), a], axis=1)
    rear = rear_axle_plan(centre, off)
    assert np.all(np.diff(rear[:, 2]) > 0) and abs(rear[-1, 2] - 0.5) < 0.1


def test_sample_plan_rotates_into_local():
    from argus_alpasim.geometry import sample_plan

    plan = np.stack([np.arange(1, 11) * 3.0, np.zeros(10), np.zeros(10)], axis=1)
    t, x, y, yaw = sample_plan(np.array([10.0, 5.0]), math.pi / 2, plan, 0.3)
    assert len(t) == 31 and t[-1] == pytest.approx(3.0)
    np.testing.assert_allclose(x, 10.0, atol=1e-9)
    np.testing.assert_allclose(y[-1], 5.0 + 30.0)


def test_hugsim_resample():
    from argus_hugsim import resample_plan

    plan = np.stack([np.arange(1, 11) * 0.3 * 10.0, np.zeros(10)], axis=1)  # 10 m/s straight
    out = resample_plan(plan, 0.3)
    np.testing.assert_allclose(out, np.stack([np.zeros(6), np.arange(1, 7) * 5.0], axis=1), atol=1e-6)


def test_one_policy_drives_both_rigs(tmp_path, monkeypatch):
    """A release file (the shared tensors but DINOv2's own, and each rig's under the training code's names) loads into
    one policy, with the DINOv2 weights from their own file, and the rig is named at each call."""
    pytest.importorskip("timm")
    import torch
    from safetensors.torch import save_file

    from argus.model import IMAGE_H, IMAGE_W, ArgusPolicy
    from timm.layers import resample_abs_pos_embed

    from argus.models import FORMAT, RIG_TENSORS, RIGS, load_policy, stock_name

    cameras = {"pai": ["camera_front_wide_120fov", "a", "b", "c", "d"], "nuplan": ["CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0"]}
    release = dict(cameras=cameras, tower_model="vit_small_patch14_reg4_dinov2", lora_rank=4, plan_dt=0.3, flow_steps=2)
    torch.manual_seed(0)
    src = ArgusPolicy(dict(release, release=release)).eval()
    with torch.no_grad():
        for p in src.parameters():
            p.normal_(0, 0.02)
        for r in src.rigs.values():
            r.patch_codes.normal_()
            r.camera_codes.normal_()
        # DINOv2's position embedding is a 37 x 37 grid, which the policy's holds resized to its 48 x 82
        grid = torch.randn(1, 37 * 37, src.tower.backbone.embed_dim)
        src.tower.backbone.pos_embed.copy_(resample_abs_pos_embed(grid, new_size=(48, 82), num_prefix_tokens=0))
    state = src.state_dict()
    # the backbone's own tensors (all but LoRA's; the position embedding at DINOv2's grid) go to a DINOv2 file
    stock = {stock_name(k): v.contiguous() for k, v in state.items()
             if k.startswith("tower.backbone.") and ".lora_" not in k and ".linear_" not in k}
    stock["pos_embed"] = grid
    save_file(stock, tmp_path / "dinov2.safetensors")
    asset = hub.Asset("dinov2.safetensors", "", hub.sha256(tmp_path / "dinov2.safetensors"),
                      url="file://" + str(tmp_path / "dinov2.safetensors"))
    monkeypatch.setitem(hub.BACKBONES, release["tower_model"], asset)
    monkeypatch.setenv("ARGUS_CACHE", str(tmp_path / "cache"))
    shared = {k: v for k, v in state.items() if not k.startswith("rigs.")
              and not (k.startswith("tower.backbone.") and stock_name(k) in stock)}
    tracks = {r: {k: state[f"rigs.{r}.{name}"] for k, name in RIG_TENSORS.items()} for r in RIGS}
    torch.save({"format": FORMAT, "config": release, "state_dict": shared, "tracks": tracks}, tmp_path / "a.pth")
    policy = load_policy("x", weights=str(tmp_path / "a.pth"))
    assert all(torch.equal(v, state[k]) for k, v in policy.state_dict().items())
    assert policy.cameras == cameras
    ego, cond = torch.rand(1, 10), torch.rand(1, 27)
    for rig, cams in cameras.items():
        images = torch.randint(0, 256, (1, len(cams), 3, IMAGE_H, IMAGE_W), dtype=torch.uint8)
        a, b = src(images, ego, cond, rig), policy(images, ego, cond, rig)
        assert torch.equal(a["plan"], b["plan"]) and torch.equal(a["logits"], b["logits"])
        with pytest.raises(ValueError, match="expected"):  # the other rig's number of cameras
            policy(images, ego, cond, "nuplan" if rig == "pai" else "pai")
    with pytest.raises(ValueError, match="rig must be one of"):
        policy(images, ego, cond, "nuscenes")
