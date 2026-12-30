"""Exercise actual librealsense alignment with software sensors only."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyrealsense2 as rs
import pytest
from openpi_control.protocol import JOINT_STRUCT

from yam_r2s.reconstruction.capture import read_frame, rectify, sample, stationary
from yam_r2s.reconstruction.recording import ROLES, SIDES, Stop


def software_frame():
    device = rs.software_device()
    sync = rs.syncer(10)
    sensors = []
    streams = []
    width, height = 64, 48
    for index, (stream, fmt, bpp) in enumerate(
        [(rs.stream.depth, rs.format.z16, 2), (rs.stream.color, rs.format.rgb8, 3)]
    ):
        sensor = device.add_sensor(str(stream))
        mode = rs.video_stream()
        mode.type, mode.fmt, mode.uid, mode.index = stream, fmt, index + 1, 0
        mode.width, mode.height, mode.bpp, mode.fps = width, height, bpp, 30
        intr = rs.intrinsics()
        intr.width, intr.height = width, height
        intr.fx, intr.fy, intr.ppx, intr.ppy = 50.0, 51.0, 32.0, 24.0
        mode.intrinsics = intr
        if index == 0:
            sensor.add_read_only_option(rs.option.depth_units, 0.0001)
        profile = sensor.add_video_stream(mode)
        streams.append(profile)
        sensors.append(sensor)
    extr = rs.extrinsics()
    extr.rotation = np.eye(3).ravel().tolist()
    extr.translation = [0.01, 0, 0]
    streams[0].register_extrinsics_to(streams[1], extr)
    for sensor, profile in zip(sensors, streams, strict=True):
        sensor.open(profile)
        sensor.start(sync)
    try:
        z = np.zeros((height, width), np.uint16)
        z[12:36, 16:48] = 2500
        rgb = np.full((height, width, 3), [240, 2, 10], np.uint8)
        for i in range(1, 5):
            for index, arr in enumerate([z, rgb]):
                frame = rs.software_video_frame()
                frame.pixels = arr
                frame.bpp = 2 + index
                frame.stride = width * frame.bpp
                frame.timestamp = i * 33.0
                frame.domain = rs.timestamp_domain.hardware_clock
                frame.frame_number = i
                frame.profile = streams[index].as_video_stream_profile()
                if not index:
                    frame.depth_units = 0.0001
                sensors[index].on_video_frame(frame)
        while pair := sync.poll_for_frames():
            if pair.get_depth_frame() and pair.get_color_frame():
                pipe = SimpleNamespace(wait_for_frames=lambda _: pair)
                return read_frame(pipe, rs.align(rs.stream.color), "software")
        raise AssertionError("No software frameset")
    finally:
        for sensor in sensors:
            sensor.stop()
            sensor.close()


def test_sdk_and_stop_roundtrip(tmp_path):
    frame = software_frame()
    np.testing.assert_array_equal(frame.rgb[0, 0], [240, 2, 10])
    assert frame.K[1, 1] == 51
    assert frame.depth[24, 32] == pytest.approx(0.25)
    assert frame.depth[24, 16] == 0 and frame.depth[24, 49] > 0
    assert frame.metadata["depth"]["ms"] > 0
    assert frame.metadata["depth_to_color"]["translation_m"][0] == pytest.approx(0.01)

    stops = {r: [replace(frame, serial=r)] for r in ROLES}
    path = tmp_path / "stop"
    Stop("scene", "synthetic", np.zeros((2, 7)), stops, {}).save(path)
    replay = Stop.load(path)
    np.testing.assert_array_equal(replay.frames["top"][0].depth, frame.depth)
    with pytest.raises(FileExistsError):
        replay.save(path)
    with pytest.raises(ValueError, match="Unsupported"):
        rectify(frame.rgb, frame.depth, frame.K, "other", [0.1] * 5)


def test_passive_telemetry():
    def state(age):
        buf = JOINT_STRUCT.pack(*([0.0] * 50 + [age] * 10), 42, 7, 0, 0.0)
        return sample(SimpleNamespace(recv_latest=lambda: (buf, 0)))

    with pytest.raises(ValueError, match="fresh"):
        state(51)
    rows = [dict(state(2), host_ns=i * 10000000, sequence=i) for i in range(4)]
    frames = {r: [SimpleNamespace(host_ns=15000000)] for r in ROLES}
    samples = dict.fromkeys(SIDES, rows)
    assert stationary(samples, frames).shape == (2, 7)
    rows[-1]["q"] = [0.05] * 7
    with pytest.raises(ValueError, match="moved"):
        stationary(samples, frames)
    frames["top"][0].host_ns += 90000000
    with pytest.raises(ValueError, match="skew"):
        stationary(samples, frames)


def test_camera_only_and_bind(monkeypatch, tmp_path):
    from yam_r2s.reconstruction import capture
    from yam_r2s.reconstruction.recording import write_json

    frame = software_frame()
    closed = []

    class Pipeline:
        def start(self, config):
            pass

        def wait_for_frames(self, timeout):
            pass

        def stop(self):
            closed.append(self)

    def no_subscriber(*args):
        pytest.fail("Unexpected state connection")

    def read(pipe, align, serial):
        return replace(frame, serial=serial, host_ns=200_000_000)

    monkeypatch.setattr(capture, "_Subscriber", no_subscriber)
    monkeypatch.setattr(rs, "pipeline", Pipeline)
    monkeypatch.setattr(capture.cameras, "sdk_serial_for_asic", str)
    monkeypatch.setattr(capture, "read_frame", read)
    raw = capture.capture("fit", dict(zip(ROLES, ["1", "2", "3"], strict=True)), None, 1)
    assert len(closed) == 3
    raw.save(tmp_path / "raw")
    with pytest.raises(ValueError, match="requires measured"):
        Stop.load(tmp_path / "raw")
    log = tmp_path / "state.json"
    rows = [
        dict(host_ns=i * 10_000_000, sequence=i, q=[0.5] * 7, age_ms=[1] * 7) for i in range(18, 23)
    ]
    write_json(log, dict.fromkeys(SIDES, rows))
    capture.bind(tmp_path / "raw", log, tmp_path / "bound")
    bound = Stop.load(tmp_path / "bound")
    np.testing.assert_allclose(bound.q, 0.5)
    assert len(bound.telemetry["samples"]["left"]) == 5


def test_passive_burst_closes_resources(monkeypatch):
    import time

    from yam_r2s.reconstruction import capture

    closed = []
    frame = software_frame()

    class FakeSubscriber:
        def __init__(self, context, topic):
            self.topic = topic
            self.sequence = 0

        def recv_latest(self):
            self.sequence += 1
            q = [0.1] * 6 + [0.8]
            return JOINT_STRUCT.pack(*q, *([0.0] * 43 + [3.0] * 10), self.sequence, 7, 0, 0.0), 0

        def close(self):
            closed.append(self.topic)

    class Pipe:
        def start(self, config):
            pass

        def wait_for_frames(self, timeout):
            pass

        def stop(self):
            closed.append("camera")

    def read(pipe, align, serial):
        time.sleep(0.005)
        return replace(frame, serial=serial, host_ns=time.monotonic_ns())

    monkeypatch.setattr(capture, "_Subscriber", FakeSubscriber)
    monkeypatch.setattr(rs, "pipeline", Pipe)
    monkeypatch.setattr(capture.cameras, "sdk_serial_for_asic", str)
    monkeypatch.setattr(capture, "read_frame", read)
    topics = {s: f"test.{s}.state" for s in SIDES}
    serials = dict(zip(ROLES, ["1", "2", "3"], strict=True))
    stop = capture.capture("fit", serials, topics, 1)
    np.testing.assert_allclose(stop.q[:, 6], 0.8)
    assert closed.count("camera") == 3 and set(topics.values()).issubset(closed)
    # The same frame number twice is rejected, including on the camera-only path.
    with pytest.raises(ValueError, match="Repeated"):
        capture.capture("scene", serials, None, 2)
    assert closed.count("camera") == 6


def test_static_burst_discards_skew_and_stops_on_persistent_skew(monkeypatch):
    from yam_r2s.reconstruction import capture

    def pair(n):
        return SimpleNamespace(metadata={key: {"number": n} for key in ("color", "depth")})

    pairs = iter([pair(1), None, pair(3), pair(3), pair(4), pair(5)])

    def receive(*args):
        frame = next(pairs, None)
        if frame is None:
            raise capture.FrameSkew("camera123 RGB/depth skew 43 ms")
        return frame

    monkeypatch.setattr(capture, "read_frame", receive)
    stream = (None, None, "camera123")
    frames = capture.static_burst(stream, 2)
    assert [f.metadata["color"]["number"] for f in frames] == [4, 5]
    with pytest.raises(ValueError, match="camera123 RGB/depth skew 43 ms"):
        capture.static_burst(stream, 2)
