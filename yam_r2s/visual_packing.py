"""Fixed-scene RGB localization and distillation of teacher motion parameters."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import torch

from .packing import Packing
from .ppo import Teacher


class Vision:
    def __init__(self, layout):
        self.pose = np.asarray(layout["top_pose"])
        self.k = np.asarray(layout["profiles"]["top"]["K"])
        self.points = np.array(
            [
                [*layout["bottle_xy_m"][1], 0.2855],
                [*layout["bottle_xy_m"][2], 0.2605],
                [*layout["bin_xy_m"], 0.1305],
            ]
        )
        # Track the carton front rim to avoid occlusion from placed bottles.
        yaw = layout["bin_yaw_rad"]
        self.rim = -0.1265 * np.array([np.cos(yaw), np.sin(yaw)])
        self.points[2, :2] += self.rim
        optical = (self.points - self.pose[:3, 3]) @ self.pose[:3, :3]
        uv = optical @ self.k.T
        self.uv = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
        self.templates = None

    def calibrate(self, rgb):
        self.templates = [rgb[y - 9 : y + 9, x - 15 : x + 15].copy() for x, y in self.uv]

    def locate(self, rgb, index):
        x, y = self.uv[index]
        left, top = max(0, x - 32), max(0, y - 24)
        patch = rgb[top : y + 24, left : x + 32]
        scores = cv2.matchTemplate(patch, self.templates[index], cv2.TM_SQDIFF_NORMED)
        _, _, (u, v), _ = cv2.minMaxLoc(scores)
        pixel = np.array([u + left + 15, v + top + 9, 1])
        ray = self.pose[:3, :3] @ np.linalg.solve(self.k, pixel)
        center = self.pose[:3, 3]
        point = center + ray * ((self.points[index, 2] - center[2]) / ray[2])
        return point[:2] - self.rim if index == 2 else point[:2]


@torch.inference_mode()
def distill(snapshot, count, device):
    cfg = snapshot["config"]
    teacher = Teacher(cfg.get("domain") == "mixed").to(device)
    teacher.load_state_dict(snapshot["model"])
    teacher.eval()
    task = Packing(cfg["layout"], conditioned=cfg.get("domain") == "mixed")
    samples = []
    for i in range(4 * count):
        state = task.reset((5 << 100) + i, 0.012)
        actions = []
        while state is not None:
            dist, _ = teacher(torch.from_numpy(state[None]).to(device))
            actions.append(dist.mean.tanh().cpu().numpy()[0])
            state, _, result = task.step(actions[-1])
        if result["success"]:
            samples.append(actions)
        if len(samples) == count:
            # Per-phase L1 imitation. The median is its exact empirical minimizer.
            return torch.quantile(
                torch.tensor(np.asarray(samples), device=device), 0.5, dim=0
            ).tolist()
    raise RuntimeError(f"Only {len(samples)} successful teacher episodes")


def evaluate(layout, actions, count, video_dir=None, test_set=0):
    task = Packing(layout)
    env = task.env
    vision = Vision(layout)
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    height, width = layout["profiles"]["top"]["shape"]
    successes = 0
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=False)
    with mj.Renderer(env.model, height=height, width=width) as renderer:

        def rgb():
            renderer.update_scene(env.data, "top", scene_option=options)
            return renderer.render()

        task.reset(0, 0)
        vision.calibrate(rgb())
        for i in range(count):
            seed = (6 << 100) + (test_set << 40) + i
            task.reset(seed, 0.012, record=video_dir is not None and i < 3)
            for phase, action in enumerate(actions):
                xy = vision.locate(rgb(), 2 if phase % 2 else phase // 2)
                _, _, result = task.step(action, observed_xy=xy)
                if result is not None:
                    break
            if task.trace is not None:
                trace = task.trace
                final = env.data.qpos.copy()
                task.reset(seed, 0.012)
                path = video_dir / f"trial-{i:03d}.mp4"
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (width, height)
                )
                if not writer.isOpened():
                    writer.release()
                    raise OSError(f"Could not open {path}")
                try:
                    for control in trace:
                        env.step(control)
                        writer.write(cv2.cvtColor(rgb(), cv2.COLOR_RGB2BGR))
                finally:
                    writer.release()
                np.testing.assert_allclose(env.data.qpos, final, atol=1e-8, rtol=0)
            successes += result["success"]
            print(json.dumps(dict(trial=i, **result)), flush=True)
    print(json.dumps(dict(successes=successes, episodes=count)), flush=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("distill")
    fit.add_argument("teacher", type=Path)
    fit.add_argument("out", type=Path)
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit.add_argument("--episodes", type=int, default=12)
    test = sub.add_parser("eval")
    test.add_argument("student", type=Path)
    test.add_argument("--test-set", type=int, default=0)
    test.add_argument("--video-dir", type=Path)
    test.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()
    if args.episodes < 1 or getattr(args, "test_set", 0) < 0:
        parser.error("Expected positive episode count")
    if args.mode == "distill":
        snapshot = torch.load(args.teacher, map_location="cpu", weights_only=True)
        actions = distill(snapshot, args.episodes, args.device)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(dict(layout=snapshot["config"]["layout"], actions=actions), f, indent=2)
    else:
        student = json.loads(args.student.read_text())
        evaluate(
            student["layout"], student["actions"], args.episodes, args.video_dir, args.test_set
        )


if __name__ == "__main__":
    main()
