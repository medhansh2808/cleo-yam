"""Opt-in RealSense acquisition with passive KARMA state subscriptions."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache

import cv2
import numpy as np
import zmq
from openpi_control import cameras
from openpi_control.native import _Subscriber
from openpi_control.protocol import JOINT_STRUCT

from yam_r2s.reconstruction.recording import RIG, ROLES, SIDES, Frame, Stop


@lru_cache(maxsize=6)
def inverse_maps(size, matrix, coefficients):
    """Accept a pinhole remap only after checking it against SDK deprojection."""
    import pyrealsense2 as rs

    k = np.array(matrix).reshape(3, 3)
    intr = rs.intrinsics()
    intr.width, intr.height = size
    intr.fx, intr.fy = k[0, 0], k[1, 1]
    intr.ppx, intr.ppy = k[0, 2], k[1, 2]
    intr.model = rs.distortion.inverse_brown_conrady
    intr.coeffs = list(coefficients)
    maps = cv2.initUndistortRectifyMap(k, np.array(coefficients), None, k, size, cv2.CV_32FC1)
    for y in np.linspace(0, size[1] - 1, 17, dtype=int):
        for x in np.linspace(0, size[0] - 1, 21, dtype=int):
            pixel = [float(grid[y, x]) for grid in maps]
            ray = rs.rs2_deproject_pixel_to_point(intr, pixel, 1.0)
            error = np.linalg.norm((k @ ray)[:2] - [x, y])
            if not np.isfinite(error) or error > 0.1:
                raise ValueError("Wrist rectification disagrees with RealSense SDK")
    return maps


def rectify(rgb, depth, k, model, coeffs):
    if not np.any(coeffs):
        return rgb, depth
    if model == "distortion.inverse_brown_conrady":
        maps = inverse_maps(rgb.shape[1::-1], tuple(k.ravel()), tuple(coeffs))
    elif model == "distortion.brown_conrady":
        maps = cv2.initUndistortRectifyMap(
            k, np.asarray(coeffs, float), None, k, rgb.shape[1::-1], cv2.CV_32FC1
        )
    else:
        raise ValueError(f"Unsupported nonzero distortion {model}, cannot assume pinhole")
    return (cv2.remap(rgb, *maps, cv2.INTER_LINEAR), cv2.remap(depth, *maps, cv2.INTER_NEAREST))


class FrameSkew(ValueError):
    """The two sensor timestamps differ by more than the allowed interval."""


def static_burst(stream, count):
    """Wait for a consecutive burst of fresh pairs on a stationary camera."""
    frames = []
    last_error = None
    for _ in range(count + 60):
        try:
            frame = read_frame(*stream)
        except FrameSkew as exc:
            last_error = str(exc)
            frames.clear()
            continue
        if frames and any(
            frame.metadata[key]["number"] <= frames[-1].metadata[key]["number"]
            for key in ("color", "depth")
        ):
            last_error = f"{stream[2]} repeated or out-of-order frames"
            frames.clear()
            continue
        frames.append(frame)
        if len(frames) == count:
            return frames
    raise ValueError(
        f"Could not collect {count} consecutive RGB-D pairs. Last rejection: {last_error}"
    )


def read_frame(pipe, align, serial):
    raw = pipe.wait_for_frames(5000)
    host = time.monotonic_ns()
    pair = align.process(raw)
    color, depth = pair.get_color_frame(), pair.get_depth_frame()
    if not color or not depth:
        raise ValueError("Incomplete aligned frameset")
    intr = color.profile.as_video_stream_profile().get_intrinsics()
    k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
    scale = depth.get_units()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid depth scale")
    rgb = np.asanyarray(color.get_data()).copy()
    z = np.asanyarray(depth.get_data()).astype(np.float32) * scale
    rgb, z = rectify(rgb, z, k, str(intr.model), intr.coeffs)
    raw_depth = raw.get_depth_frame().profile
    depth_intr = raw_depth.as_video_stream_profile().get_intrinsics()
    extr = raw_depth.get_extrinsics_to(raw.get_color_frame().profile)
    meta = dict(
        scale_m=scale,
        distortion=str(intr.model),
        coeffs=intr.coeffs,
        depth_intrinsics=dict(
            fx=depth_intr.fx,
            fy=depth_intr.fy,
            ppx=depth_intr.ppx,
            ppy=depth_intr.ppy,
            width=depth_intr.width,
            height=depth_intr.height,
            model=str(depth_intr.model),
            coeffs=depth_intr.coeffs,
        ),
        depth_to_color=dict(rotation_column_major=extr.rotation, translation_m=extr.translation),
    )
    for key, f in (("color", raw.get_color_frame()), ("depth", raw.get_depth_frame())):
        meta[key] = dict(
            ms=f.get_timestamp(),
            domain=str(f.get_frame_timestamp_domain()),
            number=f.get_frame_number(),
        )
    if (
        meta["color"]["domain"] == meta["depth"]["domain"]
        and abs(meta["color"]["ms"] - meta["depth"]["ms"]) > 35
    ):
        skew = abs(meta["color"]["ms"] - meta["depth"]["ms"])
        raise FrameSkew(
            f"{serial} RGB/depth skew {skew:.2f} ms exceeds 35 ms ({meta['color']['domain']})"
        )
    return Frame(rgb, z, k, serial, host, meta)


def sample(sub):
    payload, _ = sub.recv_latest()
    if payload is None:
        return None
    values = JOINT_STRUCT.unpack(payload)
    ages = np.array(values[50:57])
    if (
        values[61] != 7
        or not np.isfinite(values[:7] + values[10:17] + values[50:57]).all()
        or ages.min() < 0
        or ages.max() > 50
    ):
        raise ValueError("Need fresh six-joint and gripper telemetry with known ages")
    return dict(
        host_ns=time.monotonic_ns(),
        sequence=values[60],
        q=values[:7],
        velocity=values[10:17],
        age_ms=ages,
    )


def stationary(samples, frames):
    times = np.array([[f.host_ns for f in frames[role]] for role in ROLES])
    if np.ptp(times, axis=0).max() > 80_000_000:
        raise ValueError("Camera receipt skew exceeds 80 ms")
    q = []
    for side in SIDES:
        rows = samples[side]
        t = np.array([s["host_ns"] for s in rows], dtype=np.int64)
        ages = np.asarray([s["age_ms"] for s in rows], float)
        if (
            ages.shape != (len(rows), 7)
            or not np.isfinite(ages).all()
            or np.any((ages < 0) | (ages > 50))
        ):
            raise ValueError(f"{side} requires per-joint ages within 50 ms")
        if (
            len(t) < 3
            or t[0] > times.min()
            or t[-1] < times.max()
            or np.diff(t).min() <= 0
            or np.diff(t).max() > 100_000_000
            or np.any(np.diff([s["sequence"] for s in rows]) <= 0)
        ):
            raise ValueError(f"{side} needs continuous state across the camera burst")
        values = np.array([s["q"] for s in rows])
        if (
            values.shape != (len(rows), 7)
            or not np.isfinite(values).all()
            or np.any((values[:, 6] < 0) | (values[:, 6] > 1))
        ):
            raise ValueError(f"Bad {side} joint sample")
        if np.ptp(values[:, :6], axis=0).max() > 0.003 or np.ptp(values[:, 6]) > 0.02:
            raise ValueError(f"{side} moved during stop")
        q.append(np.median(values, axis=0))
    return np.array(q)


def capture(kind, serials, topics, count=6, *, skill_profile=False):
    import pyrealsense2 as rs

    if set(serials) != set(ROLES) or len(set(serials.values())) != 3 or count < 1:
        raise ValueError("Supply three distinct ASIC serials and a positive burst size")
    if topics is not None and (
        set(topics) != set(SIDES)
        or len(set(topics.values())) != 2
        or not all(t.endswith(".state") for t in topics.values())
    ):
        raise ValueError("Supply two distinct KARMA .state topics")
    with ExitStack() as stack:
        subs = {}
        for side in topics or {}:
            sub = _Subscriber(zmq.Context.instance(), topics[side])
            stack.callback(sub.close)
            subs[side] = sub

        def open_camera(cam, resources):
            serial = (
                serials[cam.name]
                if skill_profile
                else cameras.sdk_serial_for_asic(serials[cam.name])
            )
            width, height = (640, 480) if skill_profile else (cam.width, cam.height)
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, cam.fps)
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, cam.fps)
            pipe.start(cfg)
            resources.callback(pipe.stop)
            return (pipe, rs.align(rs.stream.color), serial)

        def warmup(stream):
            for _ in range(30):
                stream[0].wait_for_frames(5000)

        def burst(stream):
            frames = [read_frame(*stream) for _ in range(count)]
            for key in ("color", "depth"):
                if np.any(np.diff([f.metadata[key]["number"] for f in frames]) <= 0):
                    raise ValueError(f"Repeated or out-of-order {key} frames")
            return frames

        if skill_profile and topics is None:
            # Sequential USB capture is suitable only for a stationary camera check.
            frames = {}
            for cam in RIG.cameras:
                with ExitStack() as resources:
                    stream = open_camera(cam, resources)
                    warmup(stream)
                    print(f"Checking {cam.name} [{stream[2]}]", flush=True)
                    frames[cam.name] = static_burst(stream, count)
            return Stop(kind, "recorded", None, frames, dict(sdk=serials, sequential=True))

        streams = {cam.name: open_camera(cam, stack) for cam in RIG.cameras}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
        list(pool.map(warmup, streams.values()))
        identity = {"sdk" if skill_profile else "asic": serials}
        if topics is None:
            frames = dict(zip(streams, pool.map(burst, streams.values()), strict=True))
            return Stop(kind, "recorded", None, frames, identity)
        rows = {side: [] for side in SIDES}

        def poll():
            for side, sub in subs.items():
                s = sample(sub)
                if s:
                    rows[side].append(s)
            time.sleep(0.002)

        deadline = time.monotonic() + 2
        while min(map(len, rows.values())) < 2:
            poll()
            if time.monotonic() > deadline:
                raise TimeoutError("Missing KARMA state, no controller will be started")
        pending = {role: pool.submit(burst, stream) for role, stream in streams.items()}
        while any(not f.done() for f in pending.values()):
            poll()
        frames = {role: f.result() for role, f in pending.items()}
        deadline = time.monotonic() + 0.05
        while time.monotonic() < deadline:
            poll()
        q = stationary(rows, frames)
        return Stop(kind, "recorded", q, frames, dict(samples=rows, topics=topics, **identity))


def bind(folder, log, out):
    """Pair an unbound camera burst with same-host measured telemetry in a new directory."""
    raw = Stop.load(folder, require_state=False)
    if raw.q is not None:
        raise ValueError("Stop already contains state")
    times = [f.host_ns for batch in raw.frames.values() for f in batch]
    data = json.loads(log.read_text())
    samples = {
        s: [
            row
            for row in data[s]
            if min(times) - 100_000_000 <= row["host_ns"] <= max(times) + 100_000_000
        ]
        for s in SIDES
    }
    q = stationary(samples, raw.frames)
    Stop(
        raw.kind,
        raw.source,
        q,
        raw.frames,
        dict(**raw.telemetry, samples=samples, parents=[str(folder), str(log)]),
    ).save(out)
