"""Record a deterministic PPO episode through the same physics and scorer as training."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import torch

from yam_r2s.simulation.domains import DOMAINS
from yam_r2s.simulation.packing import Packing
from yam_r2s.training.ppo import Teacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--seed", type=int, help="Replay one layout seed from an evaluation report")
    parser.add_argument("--camera", choices=["top", "left_wrist", "right_wrist"], default="top")
    parser.add_argument("--domain", choices=DOMAINS)
    args = parser.parse_args()
    if args.video.exists():
        raise FileExistsError(args.video)
    torch.set_num_threads(1)
    snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if snapshot["spec"] != "cleo.ppo/v1":
        raise ValueError("Unsupported checkpoint")
    cfg = snapshot["config"]
    conditioned = cfg.get("domain", "fixed") == "mixed"
    domain = args.domain or cfg.get("domain", "fixed")
    task = Packing(cfg["layout"], domain, conditioned)
    model = Teacher(conditioned)
    model.load_state_dict(snapshot["model"])
    model.eval()
    jitter = cfg["jitter"] if args.seed is not None else 0.0
    state = task.reset(args.seed or 0, jitter, record=True)
    with torch.inference_mode():
        while state is not None:
            dist, _ = model(torch.from_numpy(state[None]))
            state, _, info = task.step(dist.mean.tanh().numpy()[0])
    print(json.dumps(info, indent=2))
    # Replay joint commands rather than writing simulated object poses.
    trace = task.trace
    final = task.env.data.qpos.copy()
    task.reset(args.seed or 0, jitter)
    env = task.env
    opts = mj.MjvOption()
    opts.geomgroup[3] = 0
    opts.sitegroup[:] = 0
    w, h = map(int, env.model.cam_resolution[env.model.camera(args.camera).id])
    args.video.parent.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
    if not video.isOpened():
        raise OSError("Could not open video output. Use a new .mp4 file.")
    try:
        with mj.Renderer(env.model, height=h, width=w) as renderer:
            for q in trace:
                env.step(q)
                renderer.update_scene(env.data, args.camera, scene_option=opts)
                video.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
    finally:
        video.release()
    np.testing.assert_allclose(env.data.qpos, final, rtol=0, atol=1e-8)
    print(f"Replayed {len(trace)} control steps into {args.video}")


if __name__ == "__main__":
    main()
