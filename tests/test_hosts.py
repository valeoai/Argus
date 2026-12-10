# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the Odyssey and NavSafe-∞ adapters (no weights, no simulator: their modules stubbed): `pytest tests/`."""

import importlib
import math
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "odyssey"), os.path.join(ROOT, "navsafe")]

from argus.geometry import CommandTurn, command_route, rear_axle_plan, to_frame  # noqa: E402

CFG = dict(name="test", tower_model="vit", image_resize="stretch", obs_norm_speed_mps=60.0, max_veh_width=5.0,
           max_veh_len=10.0, steering_max=0.667, max_goal_position=200.0, max_goal_z=12.0, conditioning=[0.0] * 18)
NUPLAN = ["CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0"]


class FakePolicy:
    """The released policy's interface, planning 10 m/s straight ahead; it records what it was given."""

    plan_dt, flow_steps = 0.3, 10
    cameras = {"nuplan": NUPLAN}
    config = {"release": CFG}

    def __init__(self, plan=None):
        import torch

        self.device = torch.device("cpu")
        self.plan = plan
        self.calls = []

    def __call__(self, images, ego, conditioning, rig):
        import torch

        self.calls.append(dict(images=images, ego=ego, conditioning=conditioning, rig=rig))
        plan = self.plan if self.plan is not None else np.stack(
            [np.arange(1, 11) * 3.0, np.zeros(10), np.zeros(10)], axis=1)
        return {"plan": torch.tensor(plan)[None], "action": torch.tensor([4])}


def stub(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


# -- geometry --------------------------------------------------------------------------------------------------------


def test_command_route_straight_and_turns():
    straight = command_route((0.0, 0.0), 0.0, (4.0, 0.0), None)
    np.testing.assert_allclose(straight[:, 1], 0.0, atol=1e-9)
    assert straight[-1, 0] == pytest.approx(400.0)
    # no waypoint, or one behind the ego: straight ahead along the heading
    np.testing.assert_allclose(command_route((1.0, 2.0), math.pi / 2, None, None)[-1], (1.0, 402.0))
    np.testing.assert_allclose(command_route((0.0, 0.0), 0.0, (-5.0, 0.0), None)[-1], (400.0, 0.0))
    # a left turn: a quarter circle of 15 m from the waypoint (in 1 m chords), then north
    left = command_route((0.0, 0.0), 0.0, (4.0, 0.0), (1, math.pi / 2))
    np.testing.assert_allclose(left[-1, 0], 4.0 + 15.0, atol=1.0)
    d = np.diff(left[-3:], axis=0)
    np.testing.assert_allclose(np.arctan2(d[:, 1], d[:, 0]), math.pi / 2, atol=1e-6)
    right = command_route((0.0, 0.0), 0.0, (4.0, 0.0), (-1, -math.pi / 2))
    np.testing.assert_allclose(right[:, 1], -left[:, 1], atol=1e-9)


def test_command_turn_is_kept_while_named():
    turn = CommandTurn()
    assert turn("straight", 0.3) is None
    first = turn("left", 0.3)
    assert first == (1, pytest.approx(0.3 + math.pi / 2))
    assert turn("left", 1.0) == first  # kept, its end from the heading it began at
    assert turn("right", 1.0)[0] == -1
    assert turn(None, 1.0) is None


def test_to_frame():
    np.testing.assert_allclose(to_frame((1.0, 1.0, math.pi / 2), [[1.0, 3.0], [0.0, 1.0]]), [[2.0, 0.0], [0.0, 1.0]],
                               atol=1e-12)


# -- Odyssey ---------------------------------------------------------------------------------------------------------


@pytest.fixture
def odyssey(monkeypatch):
    class NavsimPlanner:
        PLAN_DT = 0.5

        def _build_features(self, agent_input, scene_list):
            return {}

    stub(monkeypatch, "odyssey_bridge")
    stub(monkeypatch, "odyssey_bridge.planners")
    stub(monkeypatch, "odyssey_bridge.planners.base", NavsimPlanner=NavsimPlanner)
    monkeypatch.delitem(sys.modules, "argus_odyssey", raising=False)
    return importlib.import_module("argus_odyssey")


def test_odyssey_goals_and_motion(odyssey):
    route = np.zeros((120, 5))
    route[:, 0] = np.arange(120.0)  # the SD route straight ahead from the rear axle, 1 m apart
    mask = np.ones(120)
    goals = odyssey.route_goals_odyssey(route, mask, 1.461)
    np.testing.assert_allclose(goals, [[40.0, 0, 0], [60.0, 0, 0], [80.0, 0, 0]], atol=1e-9)
    mask[2:] = 0  # a masked route: two points, carried back, and the goals past its end sit on it
    np.testing.assert_allclose(odyssey.route_goals_odyssey(route, mask, 1.461)[:, 0], 1.0 - 1.461)
    assert odyssey.ego_motion((10.0, 0.0), (1.0, 2.0)) == (10.0, 1.0, 2.0, 0.2)
    assert odyssey.ego_motion((0.2, 0.0), (1.0, 2.0)) == (0.2, 1.0, 0.0, 0.0)


def test_odyssey_forward(odyssey):
    import torch

    planner = odyssey.ArgusPlanner()
    r, theta = 20.0, np.linspace(0.05, 0.5, 10)
    policy = FakePolicy(plan=np.stack([r * np.sin(theta), r * (1 - np.cos(theta)), theta], axis=1))
    planner.agent = types.SimpleNamespace(policy=policy)
    planner.cfg, planner.speed_limit, planner.box, planner.steps = CFG, 40.0, (5.176, 2.297, 1.461), 0
    cams = types.SimpleNamespace(**{c.lower(): types.SimpleNamespace(image=np.full((1080, 1920, 3), i, np.uint8))
                                    for i, c in enumerate(NUPLAN)})
    status = types.SimpleNamespace(ego_velocity=np.array([10.0, 0.0]), ego_acceleration=np.array([0.5, 1.0]))
    planner._agent_input = types.SimpleNamespace(cameras=[cams], ego_statuses=[status])
    route = torch.zeros(1, 120, 5)
    route[0, :, 0] = torch.arange(120.0)
    out = planner._forward({"route_centerline": route, "route_centerline_mask": torch.ones(1, 120)})
    call = policy.calls[0]
    assert call["rig"] == "nuplan" and tuple(call["images"].shape) == (1, 4, 3, 672, 1148)
    assert [int(call["images"][0, i, 0, 0, 0]) for i in range(4)] == [0, 1, 2, 3]  # CAM_F0, B0, L0, R0 in order
    np.testing.assert_allclose(call["ego"][0, 0].item(), 10.0 / 60.0, rtol=1e-6)
    np.testing.assert_allclose(call["conditioning"][0, 18:].numpy(), [0.2, 0, 0, 0.3, 0, 0, 0.4, 0, 0], atol=1e-6)
    # the box-centre plan as rear-axle poses in the rear-axle frame
    np.testing.assert_allclose(out["trajectory"][0], rear_axle_plan(policy.plan, 1.461))


# -- NavSafe-∞ -------------------------------------------------------------------------------------------------------


@pytest.fixture
def navsafe(monkeypatch):
    class SensorPolicy:
        def __init__(self, checkpoint_path, config_path=None, **kwargs):
            self.checkpoint_path, self.config_path, self.model, self.device = checkpoint_path, config_path, None, "cuda"

    stub(monkeypatch, "navsafe")
    stub(monkeypatch, "navsafe.policy", SensorPolicy=SensorPolicy)
    stub(monkeypatch, "navsafe.policy.sensor")
    stub(monkeypatch, "navsafe.policy.sensor.utils")
    stub(monkeypatch, "navsafe.policy.sensor.utils.frames", crop_to_navsim_aspect=lambda x: x,
         renderer_bgr_to_rgb=lambda x: x[..., ::-1])
    stub(monkeypatch, "navsafe.utils")
    stub(monkeypatch, "navsafe.utils.camera_utils", NAVSIM_CAM_CONFIGS={c: {"fov": 63.7} for c in NUPLAN + ["CAM_L1"]})
    monkeypatch.delitem(sys.modules, "argus_navsafe", raising=False)
    module = importlib.import_module("argus_navsafe")
    adapter = module.ArgusSensorPolicy("argus_dinov2_vitb14.pth")
    adapter.model, adapter.cfg, adapter.speed_limit = FakePolicy(), CFG, 40.0
    return module, adapter


def ego_state(command=2, waypoint=(14.0, 10.0), heading=math.pi / 2):
    c, s = math.cos(heading), math.sin(heading)
    return {"position": np.array([10.0, 10.0, 0.0]), "heading": heading, "velocity": np.array([8 * c, 8 * s, 0.0]),
            "acceleration": np.array([c, s, 0.0]), "angular_velocity": np.array([0.0, 0.0, 0.1]),
            "waypoint": None if waypoint is None else np.array(waypoint, np.float32), "command": command}


def test_navsafe_call(navsafe):
    module, adapter = navsafe
    assert sorted(adapter.get_camera_configs()) == sorted(NUPLAN)
    assert adapter.get_waypoint_dt() == 0.3 and adapter.get_trajectory_time_horizon() == pytest.approx(3.0)
    images = {c: np.full((1080, 1920, 3), (i, 0, 0), np.uint8) for i, c in enumerate(NUPLAN)}  # BGR: blue = i
    # heading north, the waypoint 4 m ahead and 4 m to the right of the ego's box centre: the route bends right
    x = adapter.prepare_input(images, ego_state(waypoint=(14.0, 14.0)), {}, 8)
    assert x["images"].shape == (4, 3, 672, 1148) and list(x["images"][:, 2, 0, 0]) == [0, 1, 2, 3]
    np.testing.assert_allclose(x["ego"][:2], [8.0 / 60.0, 2.297 / 5.0], rtol=1e-6)
    assert x["ego"][4] == pytest.approx(1.0 / 4.0)  # forward acceleration, in the ego's frame
    assert np.all(x["goals"][:, 1] < 0)
    out = adapter.parse_output(adapter.run_inference(x), ego_state())
    np.testing.assert_allclose(out["trajectory"], np.stack([np.zeros(10), np.arange(1, 11) * 3.0], axis=1))


def test_navsafe_turn_and_reset(navsafe):
    module, adapter = navsafe
    images = {c: np.zeros((1080, 1920, 3), np.uint8) for c in NUPLAN}
    straight = adapter.prepare_input(images, ego_state(command=2, waypoint=(10.0, 14.0)), {}, 0)["goals"]
    np.testing.assert_allclose(straight[:, :2], [[40, 0], [60, 0], [80, 0]], atol=1e-6)
    left = adapter.prepare_input(images, ego_state(command=0, waypoint=(10.0, 14.0)), {}, 5)["goals"]
    assert np.all(left[:, 1] > 10.0)  # turned left: 15 m radius from the waypoint 4 m ahead
    assert adapter.turn.turn is not None
    adapter.prepare_input(images, ego_state(command=3, waypoint=None), {}, 0)  # frame 0 again: a new scenario
    adapter.turn.turn = (1, 0.0)
    adapter.prepare_input(images, ego_state(command=0, waypoint=None), {}, 0)
    assert adapter.turn.turn == (1, pytest.approx(math.pi / 2 + math.pi / 2 - 2 * math.pi))  # begun anew
