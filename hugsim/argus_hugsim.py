# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Argus as a HUGSIM_garage agent (https://github.com/valeoai/HUGSIM_garage, agents/README.md, "Writing an agent").

closed_loop.py runs it in its vector observation mode with ``--obs_photos CAM_FRONT CAM_BACK CAM_FRONT_LEFT
CAM_FRONT_RIGHT`` (the paper's protocol; see hugsim/README.md). At every simulator step the policy reads:

- the four nuPlan cameras it was aligned on, filled from HUGSIM's: ``CAM_F0 <- CAM_FRONT``, ``CAM_B0 <- CAM_BACK``
  (black on Waymo and KITTI-360, as HUGSIM renders it), ``CAM_L0 <- CAM_FRONT_LEFT``, ``CAM_R0 <- CAM_FRONT_RIGHT``,
  each stretched from 800 x 450 to 1148 x 672;
- the ego's speed, acceleration and steering from ``info``, its box, and a speed limit of 40 m/s;
- the three goals of HUGSIM's scene export (``info["scene_export"]["route"]``: 40, 80 and 120 m ahead along the
  recorded drive, in the ego frame).

Its plan (10 box-centre poses, 0.3 s apart) is resampled to HUGSIM's 6 waypoints 0.5 s apart, ``(right, forward)``,
which HUGSIM's iLQR tracks and its HD-Score scores.

    python argus_hugsim.py <episode_dir>      (from hugsim/argus.sh, closed_loop.py's launcher)

Environment: ``ARGUS_MODEL`` (default ``argus_dinov2_vitb14``), ``ARGUS_WEIGHTS`` (a local checkpoint, else the
release's from the cache), ``ARGUS_FLOW_STEPS`` (default 10), ``ARGUS_SPEED_LIMIT`` (default 40).
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

from argus.inputs import conditioning_features, ego_features, prepare_image
from argus.models import load_policy

#: The rig the policy drives HUGSIM with, and the HUGSIM camera each of its cameras is filled from.
RIG = "nuplan"
HUGSIM_CAMERAS = {"CAM_F0": "CAM_FRONT", "CAM_B0": "CAM_BACK", "CAM_L0": "CAM_FRONT_LEFT", "CAM_R0": "CAM_FRONT_RIGHT"}
#: HUGSIM's plan: 6 waypoints 0.5 s apart.
PLAN_TIMESTEP, PLAN_NUM_WAYPOINTS = 0.5, 6
#: HUGSIM's bicycle model (configs/sim/kinematic*.yaml: Lr + Lf).
HUGSIM_WHEELBASE = 2.7


def resample_plan(poses, pose_dt, plan_dt=PLAN_TIMESTEP, num_waypoints=PLAN_NUM_WAYPOINTS):
    """``(num_waypoints, 2)`` float32 (right, forward) from poses ``(K, 2+)`` (x forward, y left), pose k at
    ``(k + 1) * pose_dt``: linear from the ego at 0 s through the poses, sampled every ``plan_dt``, continued at the
    last segment's velocity past the plan's end."""
    poses = np.asarray(poses, dtype=np.float64)
    t = np.arange(1, poses.shape[0] + 1) * float(pose_dt)
    knots_t = np.r_[0.0, t]
    knots = np.vstack([np.zeros((1, 2)), poses[:, :2]])
    velocity = (knots[-1] - knots[-2]) / float(pose_dt)
    t_out = np.arange(1, int(num_waypoints) + 1) * float(plan_dt)
    inside = t_out <= t[-1] + 1e-9
    out = np.empty((t_out.shape[0], 2))
    out[inside, 0] = np.interp(t_out[inside], knots_t, knots[:, 0])
    out[inside, 1] = np.interp(t_out[inside], knots_t, knots[:, 1])
    out[~inside] = knots[-1] + np.outer(t_out[~inside] - t[-1], velocity)
    return np.stack([-out[:, 1], out[:, 0]], axis=1).astype(np.float32)


class ArgusAgent:
    def __init__(self):
        self.policy = load_policy(
            os.environ.get("ARGUS_MODEL", "argus_dinov2_vitb14"),
            os.environ.get("ARGUS_WEIGHTS") or None,
            device="cuda" if torch.cuda.is_available() else "cpu",
            flow_steps=int(os.environ.get("ARGUS_FLOW_STEPS", "10")),
        )
        self.cfg = self.policy.config["release"]
        self.cameras = self.policy.cameras[RIG]
        self.speed_limit = float(os.environ.get("ARGUS_SPEED_LIMIT", "40"))
        print(f"[argus] {self.cfg['name']} ({self.cfg['tower_model']}), {self.policy.flow_steps} flow steps, "
              f"cameras {[HUGSIM_CAMERAS[c] + '->' + c for c in self.cameras]}", flush=True)
        self.steps = 0

    def step(self, obs, info):
        if "scene_export" not in info:
            raise RuntimeError("Argus reads HUGSIM's scene export: run closed_loop.py with --obs_mode vector")
        rgb = obs.get("rgb") if isinstance(obs, dict) else None
        missing = [HUGSIM_CAMERAS[c] for c in self.cameras if rgb is None or HUGSIM_CAMERAS[c] not in rgb]
        if missing:
            raise RuntimeError(f"no photo of {missing}: run closed_loop.py with --obs_photos {' '.join(missing)}")
        images = np.stack([prepare_image(np.asarray(rgb[HUGSIM_CAMERAS[c]], dtype=np.uint8), self.cfg["image_resize"])
                           for c in self.cameras])
        speed = float(info["ego_velo"])
        steer = -float(info["ego_steer"])  # HUGSIM's positive steer turns right; the policy's turns left
        box = info["ego_box"]
        ego = ego_features(self.cfg, speed=speed, width=float(box[3]), length=float(box[4]), steer=steer,
                           a_long=float(info["accelerate"]), a_lat=speed * speed * math.tan(steer) / HUGSIM_WHEELBASE,
                           speed_limit=self.speed_limit)
        route = np.asarray(info["scene_export"]["route"], dtype=np.float64).reshape(-1, 3)
        if route.shape[0] != 3:
            raise RuntimeError(f"the scene export has {route.shape[0]} goals; the policy reads 3")
        cond = conditioning_features(self.cfg, route)
        dev = self.policy.device
        out = self.policy(torch.from_numpy(images)[None].to(dev), torch.from_numpy(ego)[None].to(dev),
                          torch.from_numpy(cond)[None].to(dev), RIG)
        plan = out["plan"][0, :, :2].double().cpu().numpy()
        if not np.isfinite(plan).all():
            raise FloatingPointError("non-finite plan")
        reply = resample_plan(plan, self.policy.plan_dt)
        if self.steps % 20 == 0:
            print(f"[argus] step {self.steps} v={speed:.2f} action {int(out['action'][0])} "
                  f"plan_end (r,f)={reply[-1].round(2).tolist()}", flush=True)
        self.steps += 1
        return reply


def main():
    from agents.client import serve  # HUGSIM_garage's FIFO protocol (its root on PYTHONPATH: hugsim/argus.sh)

    episode_dir = sys.argv[1]
    agent = ArgusAgent()
    serve(episode_dir, agent.step, name="argus")


if __name__ == "__main__":
    main()
