"""Reproduce the Twitter batch at 1080p from verified MuJoCo control traces."""

import argparse
import copy
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mujoco as mj
import numpy as np
import torch

from .pack05_views import Pair, station_layout
from .train_adaptive import restore


def rollout(task, policy, seed):
    task.begin(seed, "lab")
    initial = copy.copy(task.env.data)
    ticks = []

    def record(env):
        ticks.append((env.data.ctrl.copy(), env.data.qpos.copy()))

    while not task.done:
        obs = task.observe_policy()
        action = policy.act(torch.from_numpy(obs["state"])[None]).tanh()[0].numpy()
        _, result = task.step_policy(action, obs["pose"], on_tick=record)
    return result, initial, ticks


def frames(model, data, ticks):
    if not np.isclose(model.opt.timestep, 0.002):
        raise ValueError("Expected 500 Hz physics")
    model.vis.global_.offwidth = 1920
    model.vis.global_.offheight = 1080
    model.vis.quality.offsamples = 4
    model.vis.quality.shadowsize = 2048
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.26, 0, 0.16]
    camera.distance, camera.azimuth, camera.elevation = 1.42, 150, -39
    with mj.Renderer(model, height=1080, width=1920) as renderer:
        for ctrl, expected in ticks:
            data.ctrl[:] = ctrl
            # Sample the nearest physics tick to 25 ms, then the 50 ms endpoint.
            # Run midpoint FK on a copy so it cannot affect solver warm starts.
            mj.mj_step(model, data, nstep=12)
            mid = copy.copy(data)
            mj.mj_forward(model, mid)
            mj.mj_step(model, data, nstep=13)
            mj.mj_forward(model, data)
            np.testing.assert_allclose(data.qpos, expected, rtol=0, atol=1e-9)
            for state in (mid, data):
                renderer.update_scene(state, camera, scene_option=options)
                yield renderer.render()


def encode(model, data, ticks, path):
    with TemporaryDirectory(dir=path.parent) as temp:
        dest = Path(temp) / "render.mp4"
        args = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            "40",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for frame in frames(model, data, ticks):
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
        cap = cv2.VideoCapture(str(dest))
        try:
            if not cap.read()[0] or [round(cap.get(i)) for i in (3, 4, 5, 7)] != [
                1920,
                1080,
                40,
                len(ticks) * 2,
            ]:
                raise RuntimeError("Invalid encoded video")
        finally:
            cap.release()
        dest.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/twitter-1080p"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    policy, ckpt = restore(Path("runs/pack04/best.pt"), "cpu")
    cfg = ckpt["config"]
    if cfg["role"] != "teacher" or not cfg.get("pack04"):
        raise ValueError("Expected Pack04 teacher")
    task = Pair(station_layout(cfg["layout"]))
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    for seed in range(2026123000, 2026123100):
        result, data, ticks = rollout(task, policy, seed)
        if not result["success"]:
            continue
        count += 1
        path = args.output / f"rollout-{count:02d}.mp4"
        log = path.with_suffix(".json")
        info = dict(
            seed=seed, steps=len(ticks), update=ckpt["update"], positions=task.start.tolist()
        )
        if not (path.exists() and log.exists() and json.loads(log.read_text()) == info):
            print(f"Rendering {count}/15, seed {seed}", flush=True)
            encode(task.env.model, data, ticks, path)
            log.write_text(json.dumps(info, indent=2))
        print("Verified", path, flush=True)
        if count == 15:
            return
    raise RuntimeError(f"Only {count} successes")


if __name__ == "__main__":
    main()
