"""KARMA HTTP rehearsal in MuJoCo and passive first-pick diagnostics on YAMBOX."""

import argparse
import json
import threading
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import json_numpy
import numpy as np
import requests
import torch
from openpi_control.inference import (
    DEFAULT_CONTRACT,
    BimanualObservation,
    MolmoActClient,
    decode_wire_frame,
)
from openpi_control.protocol import topics_for

from yam_r2s.legacy.check_recording import inspect
from yam_r2s.legacy.skill_policy import SkillPolicy
from yam_r2s.legacy.skill_views import SIZE, SkillViews, anchors, crop_windows, top_crop
from yam_r2s.legacy.video import ROLES, preview, videos
from yam_r2s.reconstruction.capture import capture
from yam_r2s.reconstruction.recording import SIDES, Stop, state_array, write_json
from yam_r2s.simulation.packing import Packing
from yam_r2s.training.checkpoints import load


class Student:
    def __init__(self, path):
        saved = load(path)
        if saved["spec"] != "cleo.skill/v1":
            raise ValueError("Expected a three-camera student checkpoint")
        self.layout = saved["config"]["layout"]
        self.policy = SkillPolicy()
        self.policy.load_state_dict(saved["model"])
        self.policy.eval()
        self.windows = crop_windows(self.layout)
        print(f"Loaded student round {saved['round']}", flush=True)

    @torch.inference_mode()
    def predict(self, frames, state, phase, previous):
        q = state_array(np.asarray(state).reshape(2, 7))
        for role, frame in zip(ROLES, frames, strict=True):
            shape = self.layout["profiles"][role]["shape"]
            if frame.shape != (*shape, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Invalid {role} frame, expected {shape} RGB8")
        top, left, right = frames
        rgb = np.stack(
            [
                top_crop(top, self.windows[phase]),
                cv2.resize(left, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                cv2.resize(right, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
            ]
        )
        proprio = np.r_[q.ravel(), previous if phase % 2 else np.zeros(4)].astype(np.float32)
        offset, action = self.policy.predict(
            torch.from_numpy(rgb).permute(0, 3, 1, 2)[None],
            torch.from_numpy(proprio[None]),
            torch.tensor([phase]),
        )
        xy = anchors(self.layout)[phase] + offset[0].numpy()
        if not np.isfinite(xy).all() or not torch.isfinite(action).all():
            raise ValueError("Invalid prediction")
        return xy, action[0].numpy()


class KarmaTiming(Packing):
    """Preserve waypoint durations at 30 Hz on the 500 Hz physics clock."""

    def _move(self, goal, steps, hold=4):
        super()._move(goal, round(steps * 1.5), round(hold * 1.5))

    def _advance(self, q):
        ticks = 1 / (30 * self.env.model.opt.timestep)
        substeps = round((self.steps + 1) * ticks) - round(self.steps * ticks)
        self.env.step(q, substeps=substeps)


@contextmanager
def rehearsal_client(student, simulation, *, log=None):
    """One private loopback client per trial. The planner and scorer run in MuJoCo."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, payload):
            body = json_numpy.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/act":
                return self.send_error(404)
            self.reply(
                200,
                dict(
                    status="ok",
                    norm_tag=DEFAULT_CONTRACT.norm_tag,
                    state_dim=14,
                    num_cameras=3,
                    mode="simulation",
                ),
            )

        def do_POST(self):
            if self.path != "/act" or (simulation.done and not len(self.server.pending)):
                return self.send_error(409)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 5000000:
                    raise ValueError("Unexpected payload size")
                m = json_numpy.loads(self.rfile.read(size).decode())
                if m["normalization_tag"] != DEFAULT_CONTRACT.norm_tag:
                    raise ValueError("Unexpected KARMA contract")
                if np.shape(m["state"]) != (14,):
                    raise ValueError("Expected 14 state values")
                keys = ("top_cam", "left_cam", "right_cam")
                frames = [decode_wire_frame(m[k]) for k in keys]
                state_array(np.asarray(m["state"]).reshape(2, 7))
                decision = not len(self.server.pending)
                if decision:
                    self.server.phase = simulation.phase
                    xy, action = student.predict(
                        frames, m["state"], simulation.phase, simulation.pick
                    )
                    start = len(simulation.trace)
                    _, _, self.server.result = simulation.step(action, observed_xy=xy)
                    self.server.pending = np.asarray(simulation.trace[start:]).reshape(-1, 14)
                chunk = self.server.pending[:6] if log is not None else self.server.pending
                if not len(chunk):
                    raise ValueError(f"No motion generated: {self.server.result}")
                self.server.pending = self.server.pending[len(chunk) :]
                if log is not None:
                    n = self.server.n
                    for key in keys:
                        (log / f"{n:04d}_{key}.jpg").write_bytes(m[key].tobytes())
                    with (log / "log.jsonl").open("a") as f:
                        print(
                            json_numpy.dumps(
                                dict(
                                    n=n,
                                    timestamp=m["timestamp"],
                                    phase=self.server.phase,
                                    decision=decision,
                                    q=m["state"].tolist(),
                                    sent=chunk.tolist(),
                                )
                            ),
                            file=f,
                        )
                    self.server.n += 1
            except Exception as exc:
                return self.reply(400, dict(error=str(exc)))
            self.reply(200, dict(actions=chunk))

    with HTTPServer(("127.0.0.1", 0), Handler) as server, requests.Session() as session:
        server.pending = []
        server.n = 0
        if log is not None:
            log.mkdir(parents=True, exist_ok=False)
        session.trust_env = False
        client = MolmoActClient(
            f"http://127.0.0.1:{server.server_port}",
            session=session,
            timeout_s=60,
            jpeg_quality=95,
            enable_cuda_graph=False,
        )
        thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.02))
        thread.start()
        try:
            client.health()
            yield client, server
        finally:
            server.shutdown()
            thread.join()


def rehearse(student, count, video_dir=None, request_dir=None):
    # Independent plant consumes only the HTTP response. Require physical replay parity.
    timing = KarmaTiming if request_dir else Packing
    hz = 30 if request_dir else 20
    planner = timing(student.layout)
    plant = timing(student.layout)
    views = SkillViews(plant)
    trials = []
    try:
        for trial in range(count):
            seed = (8 << 110) + trial
            planner.reset(seed, 0.012, record=True)
            plant.reset(seed, 0.012)
            latencies = []

            def render():
                frames = []
                for role in ROLES:
                    views.renderer.update_scene(plant.env.data, role, scene_option=views.opts)
                    frames.append(views.renderer.render().copy())
                return frames

            name = f"trial-{trial:03d}"
            recording = videos(video_dir / name, fps=hz) if video_dir else nullcontext()
            log = request_dir / name if request_dir else None
            with (
                recording as append,
                rehearsal_client(student, planner, log=log) as (client, server),
            ):
                while not planner.done or len(server.pending):
                    decision = not len(server.pending)
                    phase = planner.phase if decision else server.phase
                    frames = render()
                    obs = BimanualObservation(*frames, plant.env.observe()["q"].ravel())
                    actions = client.infer(obs, "pack both bottles")
                    latencies.append(client.last_latency["round_trip_s"])
                    for step, row in enumerate(actions):
                        if append:
                            if step == 0:
                                frames = [
                                    decode_wire_frame(client.last_wire_frames[r]) for r in ROLES
                                ]
                            else:
                                frames = render()
                            append(
                                frames,
                                sim_time_s=plant.env.data.time,
                                phase=phase,
                                decision=decision and step == 0,
                                q=plant.env.observe()["q"].ravel().tolist(),
                                target=row.tolist(),
                            )
                        plant._advance(row.reshape(2, 7))
                        plant.steps += 1
                    if len(server.pending):
                        continue
                    np.testing.assert_allclose(
                        plant.env.data.qpos, planner.env.data.qpos, atol=1e-8, rtol=0
                    )
                result = dict(trial=trial, **server.result)
                result["request_seconds" if log else "phase_seconds"] = latencies
                if log:
                    result["requests"] = len(latencies)
                    result["max_response_s"] = max(latencies)
                print(
                    json.dumps({k: v for k, v in result.items() if k != "request_seconds"}),
                    flush=True,
                )
                trials.append(result)
    finally:
        views.renderer.close()
    return dict(
        mode="simulation",
        control_hz=hz,
        episodes=count,
        successes=sum(t["success"] for t in trials),
        trials=trials,
    )


def shadow(student, stop):
    for role in ROLES:
        profile = stop.profiles[role]
        expected = student.layout["profiles"][role]
        if profile["shape"] != expected["shape"] or not np.allclose(
            profile["K"], expected["K"], atol=0.01, rtol=0
        ):
            raise ValueError(f"{role} differs from the training camera profile")
    frames = [stop.frames[role][0] for role in ROLES]
    top = frames[0]
    detection = inspect(student.policy, student.layout, top.rgb, top.depth)
    issues = []
    for name in ("maroon", "orange"):
        if detection[name]["status"] != "tall_object":
            issues.append(f"{name}: {detection[name]['status']}")
    if stop.q is None:
        issues.append("No measured arm state")
    result = dict(
        mode="static shadow",
        overhead=detection,
        issues=issues,
        wrist_distortion=[f.metadata.get("distortion") for f in frames[1:]],
    )
    if not issues:
        xy, skill = student.predict([f.rgb for f in frames], stop.q, 0, None)
        result.update(
            first_pick_xy_m=xy,
            first_pick_parameters=skill,
            measured_minus_sim_start=stop.q - np.asarray(student.layout["q"]),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", type=int, metavar="TRIALS")
    mode.add_argument("--cameras", nargs=3, metavar=("TOP", "LEFT", "RIGHT"))
    mode.add_argument("--recording", type=Path)
    parser.add_argument("--session", help="Existing KARMA state publishers only")
    parser.add_argument("--video", action="store_true", help="Record all rehearsal views")
    parser.add_argument(
        "--preview-seconds", type=int, help="Passive simultaneous RGB camera recording"
    )
    parser.add_argument(
        "--karma-timing", action="store_true", help="Rehearse 30 Hz chunks and log wire JPEGs"
    )
    args = parser.parse_args()
    if args.karma_timing and not args.rehearse:
        parser.error("--karma-timing requires --rehearse")
    if args.video and not args.rehearse:
        parser.error("--video requires --rehearse")
    if args.preview_seconds is not None and (
        not args.cameras or args.session or args.preview_seconds < 1
    ):
        parser.error("Use --preview-seconds with --cameras alone and a positive duration")
    if args.session and not args.cameras:
        parser.error("Use --session with --cameras")
    if args.rehearse is not None and args.rehearse < 1:
        parser.error("Expected a positive rehearsal count")
    torch.set_num_threads(1)
    student = Student(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.preview_seconds:
        result = preview(student, args.cameras, args.output / "videos", args.preview_seconds)
        print(json.dumps(result))
    elif args.rehearse:
        result = rehearse(
            student,
            args.rehearse,
            args.output / "videos" if args.video else None,
            args.output / "requests" if args.karma_timing else None,
        )
        print(f"Simulation successes {result['successes']}/{args.rehearse}")
    else:
        if args.cameras:
            topics = {s: topics_for(args.session, s).state for s in SIDES} if args.session else None
            stop = capture(
                "scene",
                dict(zip(ROLES, args.cameras, strict=True)),
                topics,
                count=3,
                skill_profile=True,
            )
            stop.save(args.output / "capture")
        else:
            stop = Stop.load(args.recording, require_state=False)
        result = shadow(student, stop)
        print(json.dumps(result, default=lambda a: a.tolist(), indent=2))
    write_json(args.output / "report.json", result)


if __name__ == "__main__":
    main()
