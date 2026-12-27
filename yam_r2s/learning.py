"""Simulation-only interfaces. No trainer, controller or hardware connection."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from openpi_control.record import to_dataset_gripper

from .recording import ROLES, write_json
from .station import Env, Physics
from .vision import render


class Teacher(Protocol):
    """May use privileged simulator state, including poses and contacts."""

    def __call__(self, observation: dict) -> np.ndarray: ...


class Policy(Protocol):
    """Only sees native joint state and requested sensor arrays."""

    def __call__(self, q: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray: ...


def policy_teacher(policy: Policy) -> Teacher:
    def act(obs):
        return policy(obs["q"], obs["images"])

    return act


def rollout(env: Env, teacher: Teacher, steps: int, roles=(), substeps=25):
    """Return T+1 snapshots and T absolute actions, with no automatic success labels."""
    if steps < 1 or not set(roles) <= set(ROLES):
        raise ValueError("Expected positive horizon and known cameras")
    env.reset()
    history = []
    actions = []
    for i in range(steps + 1):
        obs = env.observe()
        images = {}
        for role in roles:
            view = render(env, role)
            images[f"rgb_{role}"] = view.rgb
            images[f"depth_{role}"] = view.depth
        history.append({**obs, **images})
        if i < steps:
            action = np.asarray(
                teacher({**env.observe(), "images": {k: v.copy() for k, v in images.items()}}),
                float,
            ).copy()
            env.step(action, substeps)
            actions.append(action)
    return dict(
        action=np.stack(actions), **{k: np.stack([o[k] for o in history]) for k in history[0]}
    )


def save_demo(folder: Path, roll: dict, scene: str, teacher: str, split: str):
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / "trajectory.npz", **roll)
    write_json(
        folder / "demo.json",
        dict(
            spec="yam.demo/v1",
            source="simulation",
            scene=scene,
            teacher=teacher,
            split=split,
            steps=len(roll["action"]),
            action="left,right x (six absolute rad, native opening fraction)",
        ),
    )


def transitions(folder: Path):
    """Policy-visible (observation, action, next observation) in KARMA dataset convention."""
    meta = json.loads((folder / "demo.json").read_text())
    if meta["spec"] != "yam.demo/v1":
        raise ValueError("Unsupported demonstration")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        arrays = dict(data)
    n = meta["steps"]
    if (
        len(arrays["action"]) != n
        or any(len(v) != n + 1 for k, v in arrays.items() if k != "action")
        or not np.all(np.diff(arrays["time_s"]) > 0)
    ):
        raise ValueError("Misaligned trajectory")

    def dataset(q):
        values = q.copy()
        for row in values:
            row[6] = to_dataset_gripper(float(row[6]))
        return values.ravel()

    def obs(i):
        images = {k: v[i] for k, v in arrays.items() if k.startswith(("rgb_", "depth_"))}
        return dict(time_s=arrays["time_s"][i], state=dataset(arrays["q"][i]), **images)

    for i in range(n):
        yield obs(i), dataset(arrays["action"][i]), obs(i + 1)


def tracking_error(factory: Callable[[Physics], Env], params: Physics, reference: dict):
    """Replay fixed commands against one candidate model for future system identification."""
    env = factory(params)
    q, t, u = (np.asarray(reference[k]) for k in ("q", "time_s", "action"))
    if (
        len(u) < 1
        or q.shape != (len(u) + 1, 2, 7)
        or t.shape != (len(q),)
        or not np.isfinite(q).all()
        or not np.allclose(q[0], env.initial)
    ):
        raise ValueError("Need matching initial state and T+1 reference observations")
    ticks = np.diff(t) / env.model.opt.timestep
    if not np.allclose(ticks, ticks.round()) or np.any(ticks < 1):
        raise ValueError("Reference intervals must be positive multiples of the physics step")
    predicted = np.stack([env.step(a, int(round(dt)))["q"] for a, dt in zip(u, ticks, strict=True)])
    rmse = np.sqrt(np.mean((predicted - q[1:]) ** 2, axis=0))
    return dict(joint_rmse_rad=rmse[:, :6], opening_rmse_fraction=rmse[:, 6])
