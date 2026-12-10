# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""What Argus reads besides its photos: the ego block (10 floats) and the conditioning block (27 floats).

Ego block, in the frame of the ego's bounding-box centre (x forward, y left):

    0  speed / 60                     4  longitudinal acceleration / 15 if braking, / 4 otherwise
    1  vehicle width / 5              5  lateral acceleration / 4, clipped to [-1, 1]
    2  vehicle length / 10            6  speed limit / 60 (the evaluations of the paper give 40 m/s everywhere)
    3  front-wheel steering / 0.667   7-9  agent type one-hot, (1, 0, 0) for a car

Conditioning block: the 18 constant "evaluation conditioning" floats of the release (the reward coefficients and the
speed cap the policy was trained to follow, at their evaluation values), then three goals (x / 200, y / 200,
dz / 12) along the route, 40, 60 and 80 m ahead of the ego on AlpaSim, Odyssey and NavSafe-∞ (40, 80 and 120 m on
HUGSIM, as the paper's runs).
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from argus.model import IMAGE_H, IMAGE_W, JERK_LAT, JERK_LONG

VEHICLE_ONE_HOT = (1.0, 0.0, 0.0)
#: The wheelbase the policy's vehicle model takes for a car of length L.
WHEELBASE_LENGTH_RATIO = 0.6
#: Its steering bound (rad).
MAX_STEER = 0.55


def ego_features(cfg, *, speed, width, length, steer, a_long, a_lat, speed_limit=40.0):
    """The 10-float ego block (see the module docstring); ``cfg`` is the release config (``policy.config["release"]``)."""
    v = cfg["obs_norm_speed_mps"]
    return np.array(
        [
            speed / v,
            width / cfg["max_veh_width"],
            length / cfg["max_veh_len"],
            steer / cfg["steering_max"],
            a_long / (-JERK_LONG[0]) if a_long < 0 else a_long / JERK_LONG[3],
            float(np.clip(a_lat / JERK_LAT[2], -1.0, 1.0)),
            speed_limit / v,
            *VEHICLE_ONE_HOT,
        ],
        dtype=np.float32,
    )


def steer_from_yaw_rate(speed, yaw_rate, length):
    """The front-wheel angle of a kinematic bicycle of wheelbase ``0.6 * length`` turning at ``yaw_rate`` (rad), as the
    AlpaSim evaluation estimated it: ``atan(a_lat * wheelbase / max(|v|, 1)^2)`` with ``a_lat = v * yaw_rate``."""
    a_lat = speed * yaw_rate
    wheelbase = WHEELBASE_LENGTH_RATIO * length
    return float(np.clip(math.atan(a_lat * wheelbase / max(abs(speed), 1.0) ** 2), -MAX_STEER, MAX_STEER))


def conditioning_features(cfg, goals):
    """The 27-float conditioning block: the release's 18 constants and ``goals`` ``(3, 3)`` (x, y, dz) in metres, in
    the ego's box-centre frame."""
    goals = np.asarray(goals, dtype=np.float64).reshape(3, 3)
    g = np.stack(
        [goals[:, 0] / cfg["max_goal_position"], goals[:, 1] / cfg["max_goal_position"], goals[:, 2] / cfg["max_goal_z"]],
        axis=1,
    )
    return np.concatenate([np.asarray(cfg["conditioning"], dtype=np.float32), g.reshape(-1).astype(np.float32)])


def route_goals(route, offsets=(40.0, 60.0, 80.0), route_z=None):
    """Goals ``(len(offsets), 3)`` at ``offsets`` metres along ``route`` past the ego's projection on it.

    ``route`` ``(N, 2)``: the route in the ego's box-centre frame (x forward, y left). Points closer than 0.5 m are
    merged; a route that starts more than 1 m ahead is joined to the ego first. A goal past the route's end sits on its
    end. ``route_z`` ``(N,)``: the route's height above the ego (zero when not given). Without a route the goals lie
    straight ahead."""
    offsets = np.asarray(offsets, dtype=np.float64)
    out = np.zeros((len(offsets), 3))
    route = np.asarray(route, dtype=np.float64).reshape(-1, 2)
    z = np.zeros(len(route)) if route_z is None else np.asarray(route_z, dtype=np.float64).reshape(-1)
    if len(route) < 2:
        out[:, 0] = offsets
        return out
    keep = [0]
    for i in range(1, len(route)):
        if np.hypot(*(route[i] - route[keep[-1]])) > 0.5:
            keep.append(i)
    route, z = route[keep], z[keep]
    if route[0, 0] > 0.0 and np.hypot(*route[0]) > 1.0:
        route, z = np.vstack([np.zeros(2), route]), np.concatenate([[0.0], z])
    if len(route) < 2:
        out[:, 0] = offsets
        return out
    seg = np.diff(route, axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    len2 = np.maximum((seg**2).sum(1), 1e-12)
    t = np.clip(((-route[:-1]) * seg).sum(1) / len2, 0.0, 1.0)
    d = np.linalg.norm(route[:-1] + t[:, None] * seg, axis=1)
    k = int(np.argmin(d))
    s = arc[k] + t[k] * (arc[k + 1] - arc[k])
    target = np.minimum(s + offsets, arc[-1])
    out[:, 0] = np.interp(target, arc, route[:, 0])
    out[:, 1] = np.interp(target, arc, route[:, 1])
    out[:, 2] = np.interp(target, arc, z)
    return out


def prepare_image(image, resize="stretch"):
    """One camera image (``PIL.Image``, a path, JPEG/PNG bytes, or an ``(H, W, 3)`` uint8 RGB array) as the policy reads
    it: RGB, brought to 1148 x 672 with Pillow's default filter (``stretch``, the whole image, as every released policy
    was aligned), ``(3, 672, 1148)`` uint8."""
    import io

    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    elif isinstance(image, str):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    if resize == "stretch":
        image = image.resize((IMAGE_W, IMAGE_H))
    elif resize == "crop":
        w, h = image.size
        cw, ch = (w, w * IMAGE_H / IMAGE_W) if w * IMAGE_H <= h * IMAGE_W else (h * IMAGE_W / IMAGE_H, h)
        left, top = (w - cw) / 2, (h - ch) / 2
        image = image.resize((IMAGE_W, IMAGE_H), box=(left, top, left + cw, top + ch))
    else:
        raise ValueError(f"resize must be stretch or crop, got {resize!r}")
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8).transpose(2, 0, 1))


def jerk_action(index):
    """``(longitudinal, lateral)`` jerk in m/s^3 of action ``index`` (0..11)."""
    return JERK_LONG[index // 3], JERK_LAT[index % 3]
