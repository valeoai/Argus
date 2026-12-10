# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Argus as a NavSafe-∞ policy (https://github.com/VAIL-UCLA/NavSafe-infty, docs/models.md, "Adding a model").

NavSafe's evaluator finds it as ``--model-type argus`` through the ``navsafe.policies`` entry point of
``argus_navsafe-0.dist-info`` (this directory on its PYTHONPATH: navsafe/README.md). At each replan (frames 0 and 5 of
the warm-up, then every 0.5 s from the hand-off) it gets what NavSafe gives every policy, and the policy reads:

- nuPlan's four cameras ``CAM_F0, CAM_B0, CAM_L0, CAM_R0`` (NavSafe's renders, RGB, cropped to navsim's aspect as
  NavSafe's own adapters crop them), each stretched to 1148 x 672;
- the ego's speed, longitudinal acceleration and yaw rate (the evaluator's velocity and acceleration rotated into the
  ego's frame, its angular velocity's z), nuPlan's Pacifica as its box, and a speed limit of 40 m/s;
- three goals 40, 60 and 80 m ahead along a route built from NavSafe's next waypoint and driving command, since NavSafe
  gives a policy no route (:func:`argus.geometry.command_route`): to the waypoint, then straight on, or at a left or
  right command an arc of 15 m radius until 90 degrees from the heading the command began at.

No map and no other road user. Its plan (10 box-centre poses, 0.3 s apart; NavSafe's ego pose is its box centre)
goes back as ``[lateral, forward]`` waypoints every 0.3 s over 3 s, which NavSafe executes as it executes any sensor
policy's plan (paced, its path followed by its LQR).

``--checkpoint``: a release checkpoint file (``argus_dinov2_vitb14.pth``, Argus+, or ``argus_dinov2_vits14.pth``), or
one of those model names to take it from the cache (``python -m argus.hub download`` fills it). Environment:
``ARGUS_FLOW_STEPS`` (default 10), ``ARGUS_SPEED_LIMIT`` (default 40).
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict

import numpy as np
from navsafe.policy import SensorPolicy
from navsafe.policy.sensor.utils.frames import crop_to_navsim_aspect, renderer_bgr_to_rgb
from navsafe.utils.camera_utils import NAVSIM_CAM_CONFIGS

from argus.geometry import CommandTurn, PACIFICA_LENGTH, PACIFICA_WIDTH, command_route, to_frame

#: The rig the policy drives NavSafe with: nuPlan's, whose cameras NavSafe renders.
RIG = "nuplan"
#: The goals' distances along the route (m), as on AlpaSim.
GOAL_OFFSETS = (40.0, 60.0, 80.0)
#: NavSafe's route commands (its evaluator's ``ego_state["command"]``: 0 left, 1 right, 2 straight, 3 lane follow, -1
#: none) as :class:`argus.geometry.CommandTurn` takes them.
COMMANDS = {0: "left", 1: "right", 2: "straight"}


def yaw_rate(ego_state):
    """The ego's yaw rate (rad/s, to the left): the evaluator's angular velocity's z (a scalar taken as it is), 0 when
    there is none."""
    w = ego_state.get("angular_velocity")
    if w is None:
        return 0.0
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    return float(w[2] if len(w) >= 3 else w[-1])


def ego_frame(vector, heading):
    """A world-frame vector's first two components in the ego's frame (x forward, y left)."""
    c, s = math.cos(heading), math.sin(heading)
    v = np.asarray(vector, dtype=np.float64).reshape(-1)[:2]
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


class ArgusSensorPolicy(SensorPolicy):
    """Argus as NavSafe's ``argus`` policy (see the module's docstring)."""

    CAMERAS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")

    def __init__(self, checkpoint_path: str, config_path: str | None = None, **kwargs: Any):
        super().__init__(checkpoint_path, config_path=config_path, **kwargs)
        self.turn = CommandTurn()
        self._last_frame = None
        self.calls = 0

    def load_model(self) -> None:
        import torch

        from argus.models import load_policy

        path = str(self.checkpoint_path)
        weights = path if os.path.isfile(path) else None
        name = os.path.splitext(os.path.basename(path))[0]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_policy(name, weights, device=self.device,
                                 flow_steps=int(os.environ.get("ARGUS_FLOW_STEPS", "10")))
        if list(self.model.cameras[RIG]) != list(self.CAMERAS):
            raise ValueError(f"the checkpoint's {RIG} cameras are {self.model.cameras[RIG]}, not {list(self.CAMERAS)}")
        self.cfg = self.model.config["release"]
        self.speed_limit = float(os.environ.get("ARGUS_SPEED_LIMIT", "40"))
        print(f"[argus] {self.cfg['name']} ({self.cfg['tower_model']}), {self.model.flow_steps} flow steps, "
              f"cameras {list(self.CAMERAS)}, speed limit {self.speed_limit} m/s", flush=True)

    def get_camera_configs(self) -> Dict[str, Dict[str, float]]:
        return {c: dict(NAVSIM_CAM_CONFIGS[c]) for c in self.CAMERAS}

    def get_waypoint_dt(self) -> float:
        return float(self.model.plan_dt)

    def get_trajectory_time_horizon(self) -> float:
        return float(self.model.plan_dt) * 10

    def goals(self, ego_state: Dict[str, Any]) -> np.ndarray:
        """The three goals ``(3, 3)`` in the ego's box-centre frame, on :func:`command_route`'s route."""
        centre = np.asarray(ego_state["position"], dtype=np.float64)[:2]
        heading = float(ego_state["heading"])
        waypoint = ego_state.get("waypoint")
        waypoint = None if waypoint is None else np.asarray(waypoint, np.float64).reshape(-1)[:2]
        turn = self.turn(COMMANDS.get(int(ego_state.get("command", -1))), heading)
        route = command_route(centre, heading, waypoint, turn)
        from argus.inputs import route_goals

        return route_goals(to_frame((centre[0], centre[1], heading), route), GOAL_OFFSETS)

    def prepare_input(self, images: Dict[str, np.ndarray], ego_state: Dict[str, Any], scenario_data: Dict[str, Any],
                      frame_id: int) -> Dict[str, Any]:
        from argus.inputs import conditioning_features, ego_features, prepare_image, steer_from_yaw_rate

        if self._last_frame is None or int(frame_id) <= self._last_frame:  # a new scenario (or a retry of one)
            self.turn.reset()
        self._last_frame = int(frame_id)
        missing = [c for c in self.CAMERAS if c not in images]
        if missing:
            raise KeyError(f"NavSafe rendered no {missing} (it rendered {sorted(images)})")
        photos = np.stack([prepare_image(crop_to_navsim_aspect(renderer_bgr_to_rgb(images[c])), self.cfg["image_resize"])
                           for c in self.CAMERAS])
        heading = float(ego_state["heading"])
        speed = float(ego_frame(ego_state["velocity"], heading)[0])
        acceleration = ego_state.get("acceleration")
        a_long = float(ego_frame(acceleration, heading)[0]) if acceleration is not None else 0.0
        rate = yaw_rate(ego_state)
        ego = ego_features(self.cfg, speed=speed, width=PACIFICA_WIDTH, length=PACIFICA_LENGTH,
                           steer=steer_from_yaw_rate(speed, rate, PACIFICA_LENGTH), a_long=a_long, a_lat=speed * rate,
                           speed_limit=self.speed_limit)
        goals = self.goals(ego_state)
        return {"images": photos, "ego": ego, "conditioning": conditioning_features(self.cfg, goals),
                "frame": int(frame_id), "speed": speed, "goals": goals}

    def run_inference(self, model_input: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        dev = self.model.device
        with torch.no_grad():
            out = self.model(torch.from_numpy(model_input["images"])[None].to(dev),
                             torch.from_numpy(model_input["ego"])[None].to(dev),
                             torch.from_numpy(model_input["conditioning"])[None].to(dev), RIG)
        plan = out["plan"][0].double().cpu().numpy()
        if self.calls % 20 == 0:
            print(f"[argus] frame {model_input['frame']} v={model_input['speed']:.2f} action {int(out['action'][0])} "
                  f"goals {np.round(model_input['goals'][:, :2], 1).tolist()} plan_end {np.round(plan[-1], 2).tolist()}",
                  flush=True)
        self.calls += 1
        return {"plan": plan}

    def parse_output(self, model_output: Dict[str, Any], ego_state: Dict[str, Any]) -> Dict[str, np.ndarray]:
        plan = np.asarray(model_output["plan"], dtype=np.float64)
        return {"trajectory": np.column_stack([plan[:, 1], plan[:, 0]])}  # [lateral (left), forward], as NavSafe's
