# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Argus as an AlpaSim driver (AlpaSim's ``egodriver.EgodriverService`` over gRPC), for Alpasim_garage.

At every ``drive`` call (AlpaSim calls it every 0.1 s on the PAI track and every 0.5 s on the nuPlan track, the
force-GT warm-up included) the policy decides from:

- the cameras of the track's rig at the call time: the five PAI f-theta cameras (all but the tele) on PAI, ``CAM_F0, CAM_B0,
  CAM_L0, CAM_R0`` on nuPlan, each stretched to 1148 x 672;
- the ego's speed, accelerations and steering estimate from the runtime's dynamic state, and its box;
- three goals 40, 60 and 80 m ahead along AlpaSim's route (kept across calls), and a speed limit of 40 m/s.

Its 10-pose box-centre plan (3 s) becomes rear-axle poses in the local frame, sampled at 10 Hz from the call's pose,
which AlpaSim's controller tracks. Run under the linear MPC (``controller=default``), as the paper's numbers are.

Environment: ``ALPASIM_DRIVER_HOST`` / ``ALPASIM_DRIVER_PORT``; ``ARGUS_MODEL`` (``argus_dinov2_vitb14`` or
``argus_dinov2_vits14``); ``ARGUS_WEIGHTS`` (a local checkpoint; else the release's, which must already be in the cache
on an offline node: ``python -m argus.hub download``); ``ARGUS_FLOW_STEPS`` (default 10); ``ARGUS_SPEED_LIMIT``
(default 40); ``ARGUS_DEVICE`` (default cuda); ``ARGUS_LOG`` (a JSON-lines file of every decision, optional).
"""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import grpc
import numpy as np
import torch
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2, egodriver_pb2, egodriver_pb2_grpc

from argus.inputs import conditioning_features, ego_features, prepare_image, route_goals
from argus.models import load_policy

from .geometry import (
    DEFAULT_LENGTH,
    DEFAULT_OFFSET,
    DEFAULT_WIDTH,
    RouteMemory,
    ego_state,
    rear_axle_plan,
    sample_plan,
    to_frame,
    yaw_from_quat,
)

LOGGER = logging.getLogger("argus_alpasim")
GOAL_OFFSETS = (40.0, 60.0, 80.0)
NUPLAN_CAMERAS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")


@dataclass
class Session:
    rig: str
    cameras: tuple
    length: float = DEFAULT_LENGTH
    width: float = DEFAULT_WIDTH
    offset: float = DEFAULT_OFFSET
    jpegs: dict = field(default_factory=dict)  # camera -> OrderedDict(t_us -> bytes)
    poses: list = field(default_factory=list)
    dynamics: dict = field(default_factory=dict)  # t_us -> (vx, ax, yaw rate)
    route_rig: np.ndarray | None = None
    route_time_us: int | None = None
    route: RouteMemory = field(default_factory=RouteMemory)
    counters: dict = field(default_factory=lambda: {"decisions": 0, "fallback": 0, "errors": 0})

    def add_jpeg(self, camera, t_us, data):
        cache = self.jpegs.setdefault(camera, OrderedDict())
        cache[int(t_us)] = data
        for t in sorted(cache)[:-4]:
            del cache[t]

    def add_egomotion(self, poses, states):
        by_t = {int(p.timestamp_us): p for p in self.poses}
        by_t.update({int(p.timestamp_us): p for p in poses})
        self.poses = [by_t[t] for t in sorted(by_t)[-32:]]
        for p, s in zip(poses, states):
            self.dynamics[int(p.timestamp_us)] = (
                float(s.linear_velocity.x), float(s.linear_acceleration.x), float(s.angular_velocity.z))
        for t in sorted(self.dynamics)[:-32]:
            del self.dynamics[t]

    def photos_at(self, t_us):
        """The adapter's cameras at the latest common time at or before ``t_us``."""
        eligible = {c: [t for t in self.jpegs.get(c, ()) if t <= t_us] for c in self.cameras}
        missing = [c for c, ts in eligible.items() if not ts]
        if missing:
            raise LookupError(f"no image yet from {missing}")
        common = set(eligible[self.cameras[0]]).intersection(*(eligible[c] for c in self.cameras[1:]))
        if common:
            t = max(common)
            return t, [self.jpegs[c][t] for c in self.cameras]
        latest = {c: max(ts) for c, ts in eligible.items()}
        if max(latest.values()) - min(latest.values()) > 1_000:
            raise LookupError("camera timestamps differ by more than 1 ms")
        return max(latest.values()), [self.jpegs[c][latest[c]] for c in self.cameras]


def _pose_xyyaw(p):
    return p.pose.vec.x, p.pose.vec.y, yaw_from_quat(p.pose.quat)


def _quat(yaw):
    return common_pb2.Quat(w=math.cos(yaw / 2), x=0.0, y=0.0, z=math.sin(yaw / 2))


class ArgusDriver(egodriver_pb2_grpc.EgodriverServiceServicer):
    def __init__(self):
        self.model = os.environ.get("ARGUS_MODEL", "argus_dinov2_vitb14")
        self.weights = os.environ.get("ARGUS_WEIGHTS") or None
        self.flow_steps = int(os.environ.get("ARGUS_FLOW_STEPS", "10"))
        self.speed_limit = float(os.environ.get("ARGUS_SPEED_LIMIT", "40"))
        self.device = os.environ.get("ARGUS_DEVICE", "cuda")
        self.policy = None
        self.sessions = {}
        self.lock = threading.RLock()
        self.infer_lock = threading.Lock()
        self.ready = threading.Event()
        self.load_error = None
        path = os.environ.get("ARGUS_LOG")
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.log = open(path, "a") if path else None

    # -- the policy (both camera rigs), loaded at start ---------------------------------------------------------------

    def load(self):
        try:
            self.policy = load_policy(self.model, self.weights, device=self.device, flow_steps=self.flow_steps)
            LOGGER.info("loaded %s (%s), %d flow steps, cameras %s", self.model, self.weights or "release",
                        self.flow_steps, self.policy.cameras)
        except BaseException as exc:  # reported by get_version
            self.load_error = exc
            LOGGER.exception("Argus failed to load")
        finally:
            self.ready.set()

    def get_version(self, request, context):
        if not self.ready.wait(30.0) or self.load_error is not None or self.policy is None:
            context.abort(grpc.StatusCode.UNAVAILABLE, f"Argus not ready: {self.load_error}")
        return common_pb2.VersionId(version_id=f"argus:{self.model}", git_hash=os.environ.get("ARGUS_GIT_HASH", "local"),
                                    grpc_api_version=API_VERSION_MESSAGE)

    # -- sessions -----------------------------------------------------------------------------------------------------

    def _session(self, uuid, context):
        with self.lock:
            s = self.sessions.get(uuid)
        if s is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"unknown session {uuid}")
        return s

    def start_session(self, request, context):
        vehicle = request.rollout_spec.vehicle
        available = {c.logical_id for c in vehicle.available_cameras}
        cameras = self.policy.cameras
        rig = next((r for r in ("pai", "nuplan") if set(cameras[r]) <= available), None)
        if rig is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION,
                          f"the session's cameras {sorted(available)} hold neither rig the policy reads "
                          f"({cameras})")
        s = Session(rig=rig, cameras=tuple(cameras[rig]))
        if vehicle.HasField("bounding_box") and vehicle.bounding_box.size_x > 1.0:
            off = vehicle.rig_to_bounding_box.vec.x if vehicle.HasField("rig_to_bounding_box") else float("nan")
            if math.isfinite(off):
                s.length, s.width, s.offset = float(vehicle.bounding_box.size_x), float(vehicle.bounding_box.size_y), float(off)
        with self.lock:
            self.sessions[request.session_uuid] = s
        LOGGER.info("session %s: rig %s, ego %.2f x %.2f m, box centre %.3f m ahead of the rear axle",
                    request.session_uuid, rig, s.length, s.width, s.offset)
        return common_pb2.SessionRequestStatus()

    def close_session(self, request, context):
        with self.lock:
            s = self.sessions.pop(request.session_uuid, None)
        if s is not None:
            LOGGER.info("session %s closed: %s", request.session_uuid, s.counters)
        return common_pb2.Empty()

    def submit_image_observation(self, request, context):
        s = self._session(request.session_uuid, context)
        image = request.camera_image
        if image.logical_id in s.cameras:
            with self.lock:
                s.add_jpeg(image.logical_id, image.frame_end_us, bytes(image.image_bytes))
        return common_pb2.Empty()

    def submit_egomotion_observation(self, request, context):
        s = self._session(request.session_uuid, context)
        poses, states = list(request.trajectory.poses), list(request.dynamic_states)
        if states and len(states) != len(poses):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "dynamic_states must match poses 1:1")
        with self.lock:
            s.add_egomotion(poses, states)
        return common_pb2.Empty()

    def submit_route(self, request, context):
        s = self._session(request.session_uuid, context)
        xy = np.array([[w.x, w.y] for w in request.route.waypoints], np.float64).reshape(-1, 2)
        with self.lock:
            s.route_rig, s.route_time_us = xy, int(request.route.timestamp_us)
        return common_pb2.Empty()

    def submit_recording_ground_truth(self, request, context):
        return common_pb2.Empty()

    # -- a decision ---------------------------------------------------------------------------------------------------

    def drive(self, request, context):
        s = self._session(request.session_uuid, context)
        now, query = int(request.time_now_us), int(request.time_query_us)
        with self.lock:
            eligible = [p for p in s.poses if p.timestamp_us <= now]
            if not eligible:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "no ego pose at or before the call")
            pose = eligible[-1]
            x, y, yaw = _pose_xyyaw(pose)
            speed_fd = None
            if len(eligible) >= 2:
                p0 = eligible[-2]
                dt = (pose.timestamp_us - p0.timestamp_us) / 1e6
                if dt > 1e-3:
                    vx, vy = (x - p0.pose.vec.x) / dt, (y - p0.pose.vec.y) / dt
                    speed_fd = math.cos(yaw) * vx + math.sin(yaw) * vy
            dyn = s.dynamics.get(int(pose.timestamp_us))
            route_pose = next((_pose_xyyaw(p) for p in reversed(s.poses) if int(p.timestamp_us) == s.route_time_us), None)
            route = s.route.update(s.route_rig, s.route_time_us, route_pose)
            try:
                photo_t, jpegs = s.photos_at(now)
            except LookupError as exc:
                photo_t, jpegs = None, exc
        plan = None
        record = {"session": request.session_uuid, "t_us": now}
        try:
            if photo_t is None:
                raise jpegs
            if dyn is None:  # no dynamic state (not expected): the poses' own speed, no acceleration or turn
                dyn = (speed_fd if speed_fd is not None else 0.0, 0.0, 0.0)
            ego = ego_state(dyn[0], dyn[1], dyn[2], speed_fd, s.length)
            origin = (x + s.offset * math.cos(yaw), y + s.offset * math.sin(yaw), yaw)  # the box centre
            goals = route_goals(to_frame(origin, route) if route is not None and len(route) >= 2 else np.zeros((0, 2)),
                                GOAL_OFFSETS)
            policy = self.policy
            cfg = policy.config["release"]
            ego_vec = ego_features(cfg, speed=ego.speed, width=s.width, length=s.length, steer=ego.steer,
                                   a_long=ego.a_long, a_lat=ego.a_lat, speed_limit=self.speed_limit)
            cond_vec = conditioning_features(cfg, goals)
            images = np.stack([prepare_image(j, cfg["image_resize"]) for j in jpegs])
            t0 = time.perf_counter()
            with self.infer_lock:
                out = policy(torch.from_numpy(images)[None].to(policy.device),
                             torch.from_numpy(ego_vec)[None].to(policy.device),
                             torch.from_numpy(cond_vec)[None].to(policy.device), s.rig)
            centre = out["plan"][0].double().cpu().numpy()
            if not np.isfinite(centre).all():
                raise FloatingPointError("non-finite plan")
            plan = rear_axle_plan(centre, s.offset)
            record.update(photo_t_us=photo_t, rig=s.rig, action=int(out["action"][0]),
                          value=float(out["value"][0]), ms=round(1e3 * (time.perf_counter() - t0), 1),
                          speed=round(ego.speed, 3), goals=np.round(goals, 2).tolist(),
                          plan_end=np.round(centre[-1], 3).tolist())
            s.counters["decisions"] += 1
        except Exception as exc:  # the straight plan below; counted, logged
            s.counters["errors"] += 1
            record["error"] = repr(exc)
            LOGGER.warning("session %s t=%d: no decision (%s): straight plan", request.session_uuid, now, exc)
        if plan is None:  # straight ahead at the current speed, as the harness's failed decision
            v = max(dyn[0] if dyn else (speed_fd or 0.0), 0.0)
            dt = self.policy.plan_dt
            plan = np.array([[v * dt * k, 0.0, 0.0] for k in range(1, 11)])
        dt = self.policy.plan_dt
        t, xs, ys, yaws = sample_plan(np.array([x, y]), yaw, plan, dt)
        if now + int(round(t[-1] * 1e6)) < query or len(t) < 2:
            s.counters["fallback"] += 1
            v = max(dyn[0] if dyn else 1.0, 1.0)
            t = np.arange(0, max(4.0, (query - now) / 1e6) + 1e-9, 0.1)
            xs, ys, yaws = x + math.cos(yaw) * v * t, y + math.sin(yaw) * v * t, np.full_like(t, yaw)
        z = float(pose.pose.vec.z)
        traj = common_pb2.Trajectory()
        for ti, xi, yi, yawi in zip(t, xs, ys, yaws):
            traj.poses.append(common_pb2.PoseAtTime(
                timestamp_us=now + int(round(float(ti) * 1e6)),
                pose=common_pb2.Pose(vec=common_pb2.Vec3(x=float(xi), y=float(yi), z=z), quat=_quat(float(yawi)))))
        if self.log is not None:
            with self.lock:
                self.log.write(json.dumps(record) + "\n")
                self.log.flush()
        return egodriver_pb2.DriveResponse(trajectory=traj)


def main():
    logging.basicConfig(level=os.environ.get("ALPASIM_DRIVER_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    torch.set_num_threads(max(1, int(os.environ.get("TORCH_NUM_THREADS", "4"))))
    host = os.environ.get("ALPASIM_DRIVER_HOST", "0.0.0.0")
    port = int(os.environ.get("ALPASIM_DRIVER_PORT", "6789"))
    service = ArgusDriver()
    server = grpc.server(ThreadPoolExecutor(max_workers=int(os.environ.get("ALPASIM_DRIVER_GRPC_WORKERS", "8"))),
                         options=[("grpc.max_receive_message_length", 64 << 20)])
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(service, server)
    if server.add_insecure_port(f"{host}:{port}") == 0:
        raise RuntimeError(f"failed to bind {host}:{port}")

    def stop(signum, frame):
        LOGGER.info("signal %s: stopping", signum)
        server.stop(grace=0.0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    server.start()
    LOGGER.info("Argus driver listening on %s:%d", host, port)
    threading.Thread(target=service.load, daemon=True).start()
    server.wait_for_termination()


if __name__ == "__main__":
    main()
