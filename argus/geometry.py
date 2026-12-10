# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Frames and routes the simulator drivers share.

The policy reads its goals and plans in the frame of the ego's bounding-box centre (x forward, y left). Simulators that
place the ego at its rear axle (AlpaSim, Odyssey) need the plan moved there (:func:`rear_axle_plan`); a simulator that
gives no route (NavSafe-∞) needs one built from what it gives (:func:`command_route`).
"""

from __future__ import annotations

import math

import numpy as np

#: nuPlan's ego, a Chrysler Pacifica (navsim's ``get_pacifica_parameters``): length, width (m), and its box centre's
#: distance ahead of the rear axle (m).
PACIFICA_LENGTH, PACIFICA_WIDTH, PACIFICA_REAR_AXLE_TO_CENTER = 5.176, 2.297, 1.461

#: :func:`command_route`'s turn: an arc of this radius (m) through this angle from the heading the turn began at, and the
#: route's length and point spacing (m).
TURN_RADIUS_M, TURN_ANGLE = 15.0, math.pi / 2
COMMAND_ROUTE_LENGTH_M, COMMAND_ROUTE_STEP_M = 400.0, 1.0


def wrap(angle):
    """``angle`` in [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def to_frame(origin, points):
    """``points`` ``(N, 2)`` in the frame ``origin`` ``(x, y, yaw)`` (all in one world frame)."""
    x, y, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(points, dtype=np.float64).reshape(-1, 2) - np.array([x, y])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def rear_axle_plan(centre_plan, offset):
    """``(K, 3)`` rear-axle poses (x, y, yaw) in the rear-axle frame at the call, from the policy's box-centre plan
    ``(K, 3)`` in the box-centre frame at the call.

    The car's heading is the tractrix of the centre path: with the centre ``offset`` ahead of the rear axle on the car's
    axis, ``heading' = (centre' . normal) / offset`` (integrated in sub-steps of at most a tenth of ``offset``), and the
    rear axle sits ``offset`` behind the centre. The plan's own yaw is not used."""
    centre = np.vstack([np.zeros(2), np.asarray(centre_plan, dtype=np.float64)[:, :2]])
    out = np.zeros((len(centre) - 1, 3))
    psi = 0.0
    for k in range(1, len(centre)):
        step = centre[k] - centre[k - 1]
        n_sub = max(1, int(math.ceil(np.linalg.norm(step) / (0.1 * offset))))
        for _ in range(n_sub):
            psi += float(step[0] * -math.sin(psi) + step[1] * math.cos(psi)) / (n_sub * offset)
        out[k - 1] = (centre[k, 0] - offset * math.cos(psi) + offset, centre[k, 1] - offset * math.sin(psi),
                      math.atan2(math.sin(psi), math.cos(psi)))
    return out


def command_route(ego_xy, heading, waypoint, turn, length=COMMAND_ROUTE_LENGTH_M, radius=TURN_RADIUS_M,
                  step=COMMAND_ROUTE_STEP_M):
    """A route ``(K, 2)`` from ``ego_xy``, built from a next waypoint and a driving command alone (NavSafe-∞'s inputs).

    It goes to ``waypoint`` (straight ahead along ``heading`` when there is none, or when it is behind the ego), then
    on along the ego -> waypoint direction. ``turn``: None (straight on), or ``(sign, end_heading)`` for a turn the
    command names (+1 left, -1 right): an arc of ``radius`` from the waypoint until ``end_heading``, then straight.
    ``length`` metres in all, a point every ``step`` metres. Every input is in one world frame."""
    ego_xy = np.asarray(ego_xy, np.float64)
    ahead = None if waypoint is None else np.asarray(waypoint, np.float64) - ego_xy
    if ahead is None or np.hypot(*ahead) < 0.5 or ahead @ np.array([math.cos(heading), math.sin(heading)]) <= 0.0:
        theta, start, points = float(heading), ego_xy, [ego_xy]
    else:
        start = np.asarray(waypoint, np.float64)
        theta = math.atan2(ahead[1], ahead[0])
        points = [ego_xy, start]
    done = float(np.hypot(*(start - ego_xy)))
    p = start.copy()
    left = wrap(turn[1] - theta) * turn[0] if turn is not None else 0.0  # the turn still to make (rad), >= 0 while on
    while done < length:
        if turn is not None and left > 1e-6:
            dtheta = min(step / radius, left)
            theta += turn[0] * dtheta
            left -= dtheta
        p = p + step * np.array([math.cos(theta), math.sin(theta)])
        points.append(p)
        done += step
    return np.asarray(points, np.float64)


class CommandTurn:
    """The turn :func:`command_route` draws, kept across calls: begun at the first left or right command (to end
    ``TURN_ANGLE`` from the heading then), kept while the command names it, dropped at straight or an unknown command."""

    def __init__(self):
        self.turn = None

    def reset(self):
        self.turn = None

    def __call__(self, command, heading):
        """``command``: "left", "right", or anything else (straight, unknown). Returns ``(sign, end_heading)`` or None."""
        sign = {"left": 1, "right": -1}.get(command)
        if sign is None:
            self.turn = None
        elif self.turn is None or self.turn[0] != sign:
            self.turn = (sign, wrap(heading + sign * TURN_ANGLE))
        return self.turn
