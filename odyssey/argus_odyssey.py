# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Argus as an Odyssey planner (https://github.com/SNU-ADR/Odyssey, docs/porting.md, "When an adapter is needed").

Odyssey's planner worker loads this class (``model.adapter`` of ``odyssey/argus.yaml``) in its planner interpreter and
calls it every 0.1 s tick, with what Odyssey gives every navsim agent; the policy reads:

- nuPlan's four cameras ``CAM_F0, CAM_B0, CAM_L0, CAM_R0`` at the tick (Odyssey's renders, 1920 x 1080, undistorted
  pinhole, after its Fixer), each stretched to 1148 x 672;
- the ego's speed and acceleration from navsim's ego status (rear-axle frame; the lateral acceleration is Odyssey's
  injected ``v_x * omega``), the yaw rate ``a_y / v_x`` (0 below 0.5 m/s) for its steering estimate, nuPlan's Pacifica
  as its box, and a speed limit of 40 m/s;
- three goals 40, 60 and 80 m ahead along Odyssey's SD route (``route_centerline``: 120 m ahead, 1 m apart, carried
  20 m back along its first segment so the ego projects onto it), as on AlpaSim.

No map and no other road user: the policy reads only the photos, its ego block and the goals. Its plan (10 box-centre
poses, 0.3 s apart) becomes rear-axle poses in the rear-axle frame (navsim's, Odyssey's action), which Odyssey
resamples to 0.1 s and tracks with its own controller. The driving command is not read (``driving_command: false``).

Environment: ``ARGUS_FLOW_STEPS`` (default 10), ``ARGUS_SPEED_LIMIT`` (default 40). The weights are the agent config's
``model.checkpoint``: a release checkpoint file (``python -m argus.hub download`` puts both in torch hub's cache).
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Dict, List

import numpy as np

from odyssey_bridge.planners.base import NavsimPlanner

#: The rig the policy drives Odyssey with: nuPlan's, whose cameras Odyssey renders.
RIG = "nuplan"
#: The goals' distances along the route (m), as on AlpaSim.
GOAL_OFFSETS = (40.0, 60.0, 80.0)
#: The SD route carried this far back along its first segment (m), so the ego projects onto it.
ROUTE_BEHIND_M = 20.0
#: The speed (m/s) below which the lateral acceleration says nothing of the yaw rate.
MIN_YAW_SPEED = 0.5


def route_goals_odyssey(route_centerline, route_mask, offset):
    """The three goals ``(3, 3)`` (x, y, dz) in the box-centre frame, from Odyssey's SD route ``(P, 5)`` (x, y, dx, dy,
    heading in the rear-axle frame) and its mask ``(P,)``; the box centre is ``offset`` metres ahead of the rear axle."""
    from argus.inputs import route_goals

    pts = np.asarray(route_centerline, np.float64).reshape(-1, 5)[:, :2][np.asarray(route_mask).reshape(-1) > 0.5]
    if len(pts) >= 2:
        d = pts[1] - pts[0]
        n = float(np.hypot(*d))
        if n > 1e-6:
            pts = np.vstack([pts[0] - ROUTE_BEHIND_M * d / n, pts])
    return route_goals(pts - np.array([offset, 0.0]), GOAL_OFFSETS)


def ego_motion(velocity, acceleration, min_yaw_speed=MIN_YAW_SPEED):
    """``(speed, a_long, a_lat, yaw_rate)`` from navsim's ego velocity and acceleration (ego frame)."""
    vx, ax, ay = float(velocity[0]), float(acceleration[0]), float(acceleration[1])
    rate = ay / vx if vx > min_yaw_speed else 0.0
    return vx, ax, vx * rate, rate


class ArgusPlanner(NavsimPlanner):
    """Argus as Odyssey's planner (see the module's docstring)."""

    TAG = "argus"
    #: The policy's plan step (s): ``output.plan_dt`` of the agent config.
    PLAN_DT = 0.3
    #: The cameras the policy reads (``camera_times_s`` of the agent config: each at 0.0).
    CAMERAS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")

    def _build_agent(self) -> None:
        """The released policy, from ``model.checkpoint``, as the module navsim's worker expects (``eval``, ``to``,
        ``get_sensor_config``, ``get_feature_builders``, ``_config``); no Hydra."""
        import torch
        from navsim.common.dataclasses import SensorConfig

        from argus.geometry import PACIFICA_LENGTH, PACIFICA_REAR_AXLE_TO_CENTER, PACIFICA_WIDTH
        from argus.models import load_policy

        if self.navigation.get("sd_route") != "features" or self.navigation.get("driving_command", True):
            raise SystemExit(f"[{self.TAG}] the agent config must declare navigation: "
                             "{driving_command: false, sd_route: features}")
        policy = load_policy(os.path.basename(self.ckpt_path), self.ckpt_path, device="cpu",
                             flow_steps=int(os.environ.get("ARGUS_FLOW_STEPS", "10")))
        if abs(policy.plan_dt - self.PLAN_DT) > 1e-9:
            raise SystemExit(f"[{self.TAG}] the checkpoint plans every {policy.plan_dt} s, not {self.PLAN_DT} s")
        if list(policy.cameras[RIG]) != list(self.CAMERAS):
            raise SystemExit(f"[{self.TAG}] the checkpoint's {RIG} cameras are {policy.cameras[RIG]}")
        newest = self.history_frames - 1
        declared = {name.upper(): idx for name, idx in (self.cameras or {}).items() if idx}
        if sorted(declared) != sorted(self.CAMERAS) or any(idx != [newest] for idx in declared.values()):
            raise SystemExit(f"[{self.TAG}] the agent config must declare camera_times_s "
                             f"{{{', '.join(c + ': [0.0]' for c in self.CAMERAS)}}}, not {declared}")
        sensors = SensorConfig(lidar_pc=False, **{name: [newest] if name.upper() in self.CAMERAS else False
                                                  for name in ("cam_f0", "cam_l0", "cam_r0", "cam_l1", "cam_r1",
                                                               "cam_l2", "cam_r2", "cam_b0")})

        class Agent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.policy = policy
                # what Odyssey asks of a navsim agent's config: the command dropped, the SD route read
                self._config = SimpleNamespace(drop_driving_command=True, use_sdroute=True)

            def get_sensor_config(self):
                return sensors

            def get_feature_builders(self):
                return []

        self.agent = Agent()
        self.cfg = policy.config["release"]
        self.speed_limit = float(os.environ.get("ARGUS_SPEED_LIMIT", "40"))
        self.box = (PACIFICA_LENGTH, PACIFICA_WIDTH, PACIFICA_REAR_AXLE_TO_CENTER)
        self._agent_input = None
        self.steps = 0
        print(f"[{self.TAG}] {self.cfg['name']} ({self.cfg['tower_model']}), {policy.flow_steps} flow steps, "
              f"cameras {list(self.CAMERAS)}, speed limit {self.speed_limit} m/s", flush=True)

    def _build_features(self, agent_input, scene_list: List[dict]) -> Dict:
        self._agent_input = agent_input
        return super()._build_features(agent_input, scene_list)  # the SD route (route_centerline, its mask)

    def _forward(self, features: Dict) -> Dict:
        import torch

        from argus.geometry import rear_axle_plan
        from argus.inputs import conditioning_features, ego_features, prepare_image, steer_from_yaw_rate

        policy = self.agent.policy
        frame = self._agent_input.cameras[-1]
        images = np.stack([prepare_image(np.asarray(getattr(frame, c.lower()).image, np.uint8), self.cfg["image_resize"])
                           for c in self.CAMERAS])
        status = self._agent_input.ego_statuses[-1]
        speed, a_long, a_lat, rate = ego_motion(status.ego_velocity, status.ego_acceleration)
        length, width, offset = self.box
        ego = ego_features(self.cfg, speed=speed, width=width, length=length,
                           steer=steer_from_yaw_rate(speed, rate, length), a_long=a_long, a_lat=a_lat,
                           speed_limit=self.speed_limit)
        goals = route_goals_odyssey(features["route_centerline"][0].detach().cpu().numpy(),
                                    features["route_centerline_mask"][0].detach().cpu().numpy(), offset)
        cond = conditioning_features(self.cfg, goals)
        dev = policy.device
        out = policy(torch.from_numpy(images)[None].to(dev), torch.from_numpy(ego)[None].to(dev),
                     torch.from_numpy(cond)[None].to(dev), RIG)
        centre = out["plan"][0].double().cpu().numpy()
        if not np.isfinite(centre).all():
            raise FloatingPointError("non-finite plan")
        plan = rear_axle_plan(centre, offset)
        if self.steps % 50 == 0:
            print(f"[{self.TAG}] tick {self.steps} v={speed:.2f} action {int(out['action'][0])} "
                  f"goals {np.round(goals[:, :2], 1).tolist()} plan_end {np.round(plan[-1], 2).tolist()}", flush=True)
        self.steps += 1
        return {"trajectory": plan[None]}
