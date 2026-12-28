"""Fixed-scene visual behavior cloning and closed-loop simulation evaluation."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .bottles import PairGoal
from .packing import TARGETS, Packing
from .ppo import Teacher
from .station import OPEN

CAMERAS = ("top", "left_wrist", "right_wrist")
CHUNK = 5
SIZE = 80
HORIZON = 440


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(9, 32, 5, 2),
            nn.ReLU(),
            nn.Conv2d(32, 48, 3, 2),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3, 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(1024 + 15, 256), nn.ReLU(), nn.Linear(256, CHUNK * 14))

    def forward(self, rgb, q):
        return self.head(torch.cat((self.vision(rgb.float() / 255), q), dim=1))


def pixels(renderer, env, options):
    views = []
    for camera in CAMERAS:
        renderer.update_scene(env.data, camera, scene_option=options)
        views.append(cv2.resize(renderer.render(), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    return np.concatenate(views, axis=2).transpose(2, 0, 1)


def state(env):
    obs = env.observe()
    return np.r_[obs["q"].ravel(), obs["time_s"] / (HORIZON / 20)].astype(np.float32)


def renderer_options():
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    return options


@torch.inference_mode()
def collect(checkpoint, out, count):
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = snapshot["config"]
    conditioned = cfg.get("domain") == "mixed"
    teacher = Teacher(conditioned)
    teacher.load_state_dict(snapshot["model"])
    teacher.eval()
    task = Packing(cfg["layout"], domain="fixed", conditioned=conditioned)
    env = task.env
    out.mkdir(parents=True, exist_ok=False)
    (out / "layout.json").write_text(json.dumps(cfg["layout"]))
    (out / "teacher.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(checkpoint),
                update=snapshot["update"],
                domain="fixed",
                jitter_m=0.012,
                cameras=CAMERAS,
            )
        )
    )
    accepted = 0
    options = renderer_options()
    with mj.Renderer(env.model, height=240, width=320) as renderer:
        for trial in range(count * 4):
            seed = (3 << 100) + trial
            obs = task.reset(seed, 0.012, record=True)
            while obs is not None:
                dist, _ = teacher(torch.from_numpy(obs[None]))
                obs, _, info = task.step(dist.mean.tanh().numpy()[0])
            if not info["success"]:
                continue
            trace = task.trace
            final = env.data.qpos.copy()
            task.reset(seed, 0.012)
            rgb, q, actions = [], [], []
            for index, action in enumerate(trace):
                if index % CHUNK == 0:
                    rgb.append(pixels(renderer, env, options))
                    q.append(state(env))
                    indices = np.minimum(np.arange(index, index + CHUNK), len(trace) - 1)
                    actions.append(np.asarray(trace)[indices].reshape(-1))
                env.step(action)
            np.testing.assert_allclose(final, env.data.qpos, atol=1e-8, rtol=0)
            np.savez(
                out / f"{accepted:04d}.npz",
                rgb=rgb,
                q=q,
                action=np.asarray(actions, dtype=np.float32),
                trial=trial,
            )
            accepted += 1
            print(f"Accepted {accepted}/{count} from {trial + 1} attempts", flush=True)
            if accepted == count:
                return
    raise RuntimeError(f"Teacher produced only {accepted}/{count} successful fixed-scene episodes")


def train(data, out, device, epochs):
    files = sorted(data.glob("*.npz"))
    if len(files) < 2:
        raise ValueError("Need at least two complete episodes")
    # Split by episode so adjacent frames never leak across splits.
    split = np.random.default_rng(42).permutation(len(files))
    num_val = max(1, len(split) // 10)

    def loader(indices, shuffle):
        arrays = [[], [], []]
        for index in indices:
            with np.load(files[index], allow_pickle=False) as episode:
                for values, key in zip(arrays, ("rgb", "q", "action"), strict=True):
                    values.append(episode[key])
        tensors = [torch.from_numpy(np.concatenate(values)) for values in arrays]
        return DataLoader(
            TensorDataset(*tensors), batch_size=64, shuffle=shuffle, pin_memory=device == "cuda"
        )

    batches = loader(split[num_val:], True)
    validation = loader(split[:num_val], False)
    torch.manual_seed(42)
    model = Student().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for images, q, actions in batches:
            prediction = model(images.to(device), q.to(device))
            loss = nn.functional.mse_loss(prediction, actions.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            errors = sum(
                nn.functional.mse_loss(
                    model(images.to(device), q.to(device)), actions.to(device), reduction="sum"
                ).item()
                for images, q, actions in validation
            )
        mse = errors / (len(validation.dataset) * CHUNK * 14)
        print(f"Epoch {epoch + 1}/{epochs} validation MSE {mse:.6f}", flush=True)
        if mse < best:
            best = mse
            temp = out.with_suffix(".tmp")
            torch.save(
                dict(
                    spec="cleo.student/v1",
                    model=model.state_dict(),
                    layout=json.loads((data / "layout.json").read_text()),
                    val_mse=mse,
                ),
                temp,
            )
            temp.replace(out)


@contextmanager
def video_writer(path, camera, renderer, env, options):
    if path is None:
        yield lambda: None
        return
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not open {path}")

    def frame():
        renderer.update_scene(env.data, camera, scene_option=options)
        writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))

    try:
        yield frame
    finally:
        writer.release()


@torch.inference_mode()
def evaluate(checkpoint, device, count, video_dir=None, videos=3, camera="top"):
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Student().to(device)
    model.load_state_dict(snapshot["model"])
    model.eval()
    task = Packing(snapshot["layout"], domain="fixed")
    env = task.env
    options = renderer_options()
    lo, hi = env.model.actuator_ctrlrange.T.copy().reshape(2, 2, 7)
    lo[:, 6] /= OPEN
    hi[:, 6] /= OPEN
    successes = 0
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=False)
    with mj.Renderer(env.model, height=240, width=320) as renderer:
        for trial in range(count):
            task.reset((4 << 100) + trial, 0.012)
            goal = PairGoal(TARGETS)
            start = env.data.xpos[task.ids][[0, 3]].copy()
            lifted = np.zeros(2, dtype=bool)
            path = video_dir / f"trial-{trial:03d}.mp4" if video_dir and trial < videos else None
            with video_writer(path, camera, renderer, env, options) as frame:
                frame()
                for _ in range(HORIZON // CHUNK):
                    rgb = torch.from_numpy(pixels(renderer, env, options)[None]).to(device)
                    q = torch.from_numpy(state(env)[None]).to(device)
                    actions = model(rgb, q).cpu().numpy().reshape(CHUNK, 2, 7)
                    for action in actions:
                        env.step(np.clip(action, lo, hi))
                        lifted |= env.data.xpos[task.ids[1:3], 2] > 0.135
                        result = goal.update(env)
                        frame()
                    if env.data.warning.number.any() or env.data.qpos[18::7].min() < -0.04:
                        break
            others = task.ids[0], task.ids[3]
            untouched = (np.linalg.norm(env.data.xpos[list(others)] - start, axis=1) <= 0.05).all()
            upright = (env.data.xmat[list(others), 8] >= 0.95).all()
            success = bool(result["success"] and lifted.all() and untouched and upright)
            successes += success
            print(
                json.dumps(
                    dict(
                        trial=trial,
                        success=success,
                        lifted=lifted.tolist(),
                        placed=result["placed"],
                        video=str(path) if path else None,
                    )
                ),
                flush=True,
            )
    print(json.dumps(dict(successes=successes, episodes=count, rate=successes / count)))


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--episodes", type=int, default=100)
    t = commands.add_parser("train")
    t.add_argument("data", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--epochs", type=int, default=40)
    e = commands.add_parser("eval")
    e.add_argument("checkpoint", type=Path)
    e.add_argument("--episodes", type=int, default=30)
    e.add_argument("--video-dir", type=Path)
    e.add_argument("--videos", type=int, default=3)
    e.add_argument("--camera", choices=CAMERAS, default="top")
    for cmd in (t, e):
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.checkpoint, args.out, args.episodes)
    elif args.command == "train":
        train(args.data, args.out, args.device, args.epochs)
    else:
        if args.episodes < 1 or args.videos < 0:
            parser.error("Expected positive episodes and nonnegative videos")
        evaluate(
            args.checkpoint, args.device, args.episodes, args.video_dir, args.videos, args.camera
        )


if __name__ == "__main__":
    main()
