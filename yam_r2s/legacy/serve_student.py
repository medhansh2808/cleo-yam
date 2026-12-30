"""One-episode KARMA inference server for the fixed four-bottle student."""

import argparse
import base64
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import json_numpy
import numpy as np
import torch
from openpi_control.inference import DEFAULT_CONTRACT, decode_wire_frame
from openpi_control.safety import joint_limits

from yam_r2s.legacy.skill_views import anchors
from yam_r2s.legacy.video import ROLES
from yam_r2s.legacy.yambox import Student, shadow
from yam_r2s.reconstruction.capture import inverse_maps, stationary
from yam_r2s.reconstruction.recording import RIG, SIDES, Stop, state_array
from yam_r2s.simulation.packing import Waypoints

KEYS = ("top_cam", "left_cam", "right_cam")
CHUNK = 6


def check_start(q, expected):
    if np.max(abs(q[:, :6] - expected[:, :6])) > 0.08 or np.min(q[:, 6]) < 0.90:
        raise ValueError("Measured start differs from training pose or jaws are closed")


class Plan(Waypoints):
    """Generate bounded joint targets from the student's four phase decisions."""

    def __init__(self, layout, start):
        self.q = start.copy()
        self.initial = start.copy()
        self.bases = np.asarray(layout["base_xyz_m"])
        self.limits = joint_limits(RIG)
        yaw = layout["bin_yaw_rad"]
        self.rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        self.pick = np.zeros(4)
        self.phase = 0
        self.pending = []
        for i in range(2):
            lo, hi = self.arm_limits(i)
            if np.any(start[i, :6] < lo) or np.any(start[i, :6] > hi):
                raise ValueError("Measured start outside KARMA URDF limits")

    def arm_limits(self, i):
        return self.limits[SIDES[i]]

    def _move(self, goal, steps, hold=4):
        delta = goal - self.q
        # Smoothstep peak slope is 1.5. Stretch longer moves to bound each step.
        count = max(
            round(steps * 1.5),
            int(np.ceil(1.5 * np.max(abs(delta[:, :6])) / 0.07)),
            int(np.ceil(1.5 * np.max(abs(delta[:, 6])) / 0.10)),
        )
        for tick in range(1, count + round(hold * 1.5) + 1):
            t = min(tick / count, 1.0)
            self.pending.append(self.q + delta * t * t * (3 - 2 * t))
        self.q = goal

    def generate(self, xy, action):
        i = self.phase // 2
        if self.phase % 2:
            dest = self.carry(i, action, xy, self.rotation)
            self.release(i, *dest, self.initial)
        else:
            self.pick = action.copy()
            dx, dy, h, jaw = self.approach(i, action, *xy)
            self._waypoint(i, xy[0] + dx, xy[1] + dy, h + 0.20, jaw, 20)
        # Complete a chunk at rest rather than mixing two phase observations.
        self.pending.extend([self.q.copy() for _ in range(-len(self.pending) % CHUNK)])
        self.phase += 1


def profile_maps(profile, expected):
    """Reproject the wire image onto the trained pinhole grid."""
    width, height = profile.width, profile.height
    k = np.array([[profile.fx, 0, profile.ppx], [0, profile.fy, profile.ppy], [0, 0, 1.0]])
    coeffs = tuple(profile.coeffs)
    target = np.array(expected["K"])
    if any(coeffs):
        if str(profile.model) == "distortion.inverse_brown_conrady":
            inverse_maps((width, height), tuple(k.ravel()), coeffs)
        elif str(profile.model) != "distortion.brown_conrady":
            raise ValueError("Unsupported camera distortion")
    maps = cv2.initUndistortRectifyMap(
        k, np.array(coeffs), None, target, tuple(expected["shape"][::-1]), cv2.CV_32FC1
    )
    x, y = maps
    if ((x < 0) | (y < 0) | (x > width - 1) | (y > height - 1)).mean() > 0.05:
        raise ValueError("Camera does not cover the trained field of view")
    return maps


def camera_maps(stop, layout):
    import pyrealsense2 as rs

    devices = {d.get_info(rs.camera_info.serial_number): d for d in rs.context().query_devices()}
    maps = {}
    for role in ROLES:
        serial = stop.profiles[role]["serial"]
        if serial not in devices:
            raise ValueError(f"Missing {role} camera {serial}")
        maps[role] = {}
        for sensor in devices[serial].query_sensors():
            for stream in sensor.get_stream_profiles():
                if stream.stream_type() != rs.stream.color or stream.fps() != 30:
                    continue
                intr = stream.as_video_stream_profile().get_intrinsics()
                shape = (intr.height, intr.width)
                if shape in ((480, 640), (480, 848)) and shape not in maps[role]:
                    maps[role][shape] = profile_maps(intr, layout["profiles"][role])
        if (480, 848) not in maps[role]:
            raise ValueError(f"Missing 848x480 30 Hz profile for {role}")
    return maps


def unpack(value):
    if "__numpy__" not in value:
        return value
    if value["dtype"] not in ("|u1", "<f4", "<f8"):
        raise ValueError("Invalid array type")
    return np.frombuffer(
        base64.b64decode(value["__numpy__"], validate=True), dtype=value["dtype"]
    ).reshape(value["shape"])


class Episode:
    def __init__(self, student, folder, reference, maps):
        self.student = student
        self.folder = folder
        self.reference = reference
        self.maps = maps
        self.plan = None
        self.last = None
        self.timestamp = None
        self.n = 0
        self.fault = None
        self.started = time.monotonic()

    def image_check(self, top, phase):
        # Reject empty or displaced scenes by comparison with a depth-checked stop.
        for index in [0, 1, 2] if phase == 0 else [phase]:
            roi = self.student.windows[index]
            a = top[roi].astype(float)
            b = self.reference.frames["top"][0].rgb[roi].astype(float)
            if index % 2:
                # The carton interior can contain the first bottle.
                a, b = a[-60:], b[-60:]
            if np.mean(abs(a - b)) > (25 if index % 2 else 18):
                raise ValueError(f"Scene changed at phase {index}")

    def act(self, m):
        if m["normalization_tag"] != DEFAULT_CONTRACT.norm_tag or np.shape(m["state"]) != (14,):
            raise ValueError("Wrong KARMA state contract")
        stamp = float(m["timestamp"])
        if not np.isfinite(stamp) or abs(time.time() - stamp) > 1:
            raise ValueError("Stale request")
        if self.timestamp is not None and not 0 < stamp - self.timestamp < 2:
            raise ValueError("Out-of-order or interrupted stream")
        q = state_array(m["state"].reshape(2, 7))
        frames = []
        for key, role in zip(KEYS, ROLES, strict=True):
            frame = decode_wire_frame(m[key])
            if frame.shape[:2] not in self.maps[role]:
                raise ValueError(f"Unexpected {role} resolution {frame.shape}")
            frames.append(cv2.remap(frame, *self.maps[role][frame.shape[:2]], cv2.INTER_LINEAR))
        if self.plan is None:
            if time.monotonic() - self.started > 300:
                raise ValueError("Start check expired")
            check_start(q, np.asarray(self.student.layout["q"]))
            if self.reference.q is not None:
                check_start(q, self.reference.q)
            for role, image in zip(ROLES[1:], frames[1:], strict=True):
                ref = self.reference.frames[role][0].rgb
                if np.mean(abs(image.astype(float) - ref)) > 30:
                    raise ValueError(f"{role} differs from start reference")
            self.plan = Plan(self.student.layout, q)
            self.last = q.copy()
        plan = self.plan
        if np.max(abs(q[:, :6] - self.last[:, :6])) > 0.23:
            raise ValueError("Joint tracking error")
        # With no prior state publisher, observe three consecutive measured poses
        # before generating a reach. Only return the first measured pose meanwhile.
        waiting = self.reference.q is None and self.n < 3
        if waiting and np.max(abs(q - plan.initial)) > 0.015:
            raise ValueError("Unstable measured start")
        decision = None
        if not waiting and not plan.pending and plan.phase < 4:
            phase = plan.phase
            self.image_check(frames[0], phase)
            xy, a = self.student.predict(frames, q, phase, plan.pick)
            if np.max(abs(xy - anchors(self.student.layout)[phase])) > 0.015:
                raise ValueError("Target outside trained workspace")
            if phase % 2 and q[phase // 2, 6] <= plan.q[phase // 2, 6] + 0.02:
                raise ValueError("No gripper opening evidence for a held bottle")
            plan.generate(xy, a)
            decision = dict(phase=phase, xy=xy.tolist(), parameters=a.tolist())
        if plan.pending:
            chunk = np.stack(plan.pending[:CHUNK])
            del plan.pending[:CHUNK]
        else:
            chunk = np.repeat(self.last[None], CHUNK, axis=0)
        self.last = chunk[-1]
        self.timestamp = stamp
        actions = chunk.reshape(CHUNK, 14)
        for key in KEYS:
            if m[key].ndim == 1:
                (self.folder / f"{self.n:04d}_{key}.jpg").write_bytes(m[key].tobytes())
        with (self.folder / "log.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        n=self.n,
                        timestamp=stamp,
                        q=q.tolist(),
                        decision=decision,
                        sent=actions.tolist(),
                    ),
                    allow_nan=False,
                ),
                file=f,
            )
        self.n += 1
        return actions


def server_for(episode, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, payload):
            data = json_numpy.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/act":
                return self.send_error(404)
            ready = (
                not episode.fault
                and episode.plan is None
                and time.monotonic() - episode.started <= 300
            )
            self.reply(
                200 if ready else 409,
                dict(
                    status="ok" if ready else "unavailable",
                    policy="cleo-yam-student",
                    norm_tag=DEFAULT_CONTRACT.norm_tag,
                    state_dim=14,
                    num_cameras=3,
                    fault=episode.fault,
                    requests=episode.n,
                ),
            )

        def do_POST(self):
            if self.path == "/hold":
                episode.fault = "Operator stop"
                return self.reply(200, dict(status="latched"))
            if self.path != "/act":
                return self.send_error(404)
            if episode.fault:
                return self.reply(409, dict(error=episode.fault))
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 5000000:
                    raise ValueError("Invalid request size")
                m = json.loads(self.rfile.read(size), object_hook=unpack)
                actions = episode.act(m)
                self.reply(200, dict(actions=actions))
            except Exception as exc:
                episode.fault = str(exc)
                print("Latched failure", episode.fault, flush=True)
                self.reply(409, dict(error=episode.fault))

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path, help="Measured stationary capture directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--state-from-rollout", action="store_true")
    parser.add_argument("--port", type=int, default=8202)
    args = parser.parse_args()
    torch.set_num_threads(1)
    student = Student(args.checkpoint)
    if not 0 <= time.time() - (args.reference / "stop.json").stat().st_mtime <= 600:
        raise ValueError("Acquire a new stationary reference for this episode")
    stop = Stop.load(args.reference, require_state=not args.state_from_rollout)
    if stop.source != "recorded":
        raise ValueError("Need a real camera reference")
    result = shadow(student, stop)
    if stop.q is None:
        if not args.state_from_rollout or not stop.telemetry.get("sequential"):
            raise ValueError("Expected a stationary camera check")
        result["issues"].remove("No measured arm state")
        print("Joint checks deferred to KARMA. Rollout can energize before checks.")
    else:
        measured = stationary(stop.telemetry["samples"], stop.frames)
        np.testing.assert_allclose(measured, stop.q, rtol=0, atol=1e-6)
        check_start(stop.q, np.asarray(student.layout["q"]))
        Plan(student.layout, stop.q)
    if result["issues"]:
        raise ValueError(result["issues"])
    for name, row in result["overhead"].items():
        if row["distance_from_fitted_layout_mm"] > 15:
            raise ValueError(f"{name} prediction outside training region")
    maps = camera_maps(stop, student.layout)
    args.output.mkdir(parents=True, exist_ok=False)
    with server_for(Episode(student, args.output, stop, maps), args.port) as server:
        print(f"KARMA student ready on {server.server_address}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
