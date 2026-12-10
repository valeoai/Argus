# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""The driver's geometry, without gRPC: the route memory, the policy's inputs at a call, and its plan as AlpaSim poses.

Frames: AlpaSim's ``local`` world frame; the ego's rig frame (origin at the rear axle, x forward, y left), in which the
runtime sends its route and the ego's velocity and acceleration; and the policy's frame, the ego's bounding-box centre
(the rig frame moved ``offset`` metres forward along x), in which it reads its goals and plans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from argus.geometry import rear_axle_plan, to_frame  # noqa: F401 (the driver's, shared with the other drivers)

#: The route kept behind the ego, and how far from the previous route a new one may start to be joined to it.
KEEP_BEHIND_M = 30.0
ROUTE_JOIN_M = 5.0
#: AlpaSim's nuPlan ego (a Chrysler Pacifica) when the session gives no box: length, width, rear axle to box centre.
DEFAULT_LENGTH, DEFAULT_WIDTH, DEFAULT_OFFSET = 5.176, 2.297, 1.461


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def join_route(previous, new):
    """``previous`` up to where ``new`` starts on it, then ``new`` (the runtime sends the route from ~40 m ahead, so the
    stretch it no longer sends is kept); ``new`` alone when it starts more than 5 m from ``previous``."""
    if previous is None or len(previous) < 2 or len(new) == 0:
        return new
    seg = np.diff(previous, axis=0)
    t = np.clip(((new[0] - previous[:-1]) * seg).sum(1) / np.maximum((seg**2).sum(1), 1e-12), 0.0, 1.0)
    d = np.linalg.norm(previous[:-1] + t[:, None] * seg - new[0], axis=1)
    i = int(np.argmin(d))
    return new if d[i] > ROUTE_JOIN_M else np.concatenate([previous[: i + 1], new])


def trim_behind(route, xy):
    """The route from 30 m behind the ego's nearest point on."""
    if len(route) < 3:
        return route
    i = int(np.argmin(np.linalg.norm(route - xy, axis=1)))
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))])
    first = int(np.searchsorted(arc, arc[i] - KEEP_BEHIND_M))
    return route[max(0, min(first, i - 1)) :]


class RouteMemory:
    """A session's route in the local frame: each route the runtime sends joined to the one before, trimmed behind."""

    def __init__(self):
        self.route = None
        self.time_us = None

    def update(self, route_rig, route_time_us, route_pose):
        """``route_rig`` ``(N, 2)`` in the rig frame of the ego at ``route_time_us``, whose local pose is ``route_pose``
        ``(x, y, yaw)`` (None when that pose is not kept: the route is then dropped). Returns the route."""
        if route_time_us is None or route_time_us == self.time_us:
            return self.route
        self.time_us = route_time_us
        rig = np.asarray(route_rig, dtype=np.float64).reshape(-1, 2)
        rig = rig[np.isfinite(rig).all(axis=1)]
        if not len(rig) or route_pose is None:
            return self.route
        x, y, yaw = route_pose
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.stack([x + c * rig[:, 0] - s * rig[:, 1], y + s * rig[:, 0] + c * rig[:, 1]], axis=1)
        self.route = trim_behind(join_route(self.route, local), np.array([x, y]))
        return self.route


@dataclass
class EgoState:
    """The ego at a call, as the policy reads it."""

    speed: float  # m/s, forward
    a_long: float  # m/s^2
    a_lat: float  # m/s^2, left
    steer: float  # rad, front wheel, left


def ego_state(velocity_x, acceleration_x, yaw_rate, speed_fd, length):
    """The policy's ego state from the runtime's dynamic state (rig frame) at the call: the speed (the poses' own speed
    when the reported one is implausible, as can happen right after the warm-up), the longitudinal acceleration, the
    lateral one ``v * yaw_rate``, and the front-wheel angle of a bicycle of wheelbase ``0.6 * length``."""
    from argus.inputs import steer_from_yaw_rate

    v = float(velocity_x)
    if speed_fd is not None and (v < -0.5 or abs(v - speed_fd) > 3.0):
        v = max(float(speed_fd), 0.0)
    rate = float(yaw_rate)
    return EgoState(speed=v, a_long=float(acceleration_x), a_lat=v * rate, steer=steer_from_yaw_rate(v, rate, length))


def sample_plan(anchor_xy, anchor_yaw, plan, plan_dt, hz=10.0):
    """``(times_s, x, y, yaw)``: the plan ``(K, 3)`` (rig frame of the anchor), with the anchor first at t = 0, in the
    local frame, sampled every ``1 / hz`` s up to its end (x, y and the unwrapped yaw interpolated linearly)."""
    plan = np.asarray(plan, dtype=np.float64)
    c, s = math.cos(anchor_yaw), math.sin(anchor_yaw)
    xy = np.vstack([anchor_xy, np.asarray(anchor_xy) + plan[:, :2] @ np.array([[c, s], [-s, c]])])
    yaws = np.concatenate([[anchor_yaw], anchor_yaw + plan[:, 2]])
    times = np.arange(len(plan) + 1) * plan_dt
    t = np.arange(0, int(math.floor(times[-1] * hz + 1e-9)) + 1) / hz
    return t, np.interp(t, times, xy[:, 0]), np.interp(t, times, xy[:, 1]), np.interp(t, times, np.unwrap(yaws))
