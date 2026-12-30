"""Batched on-policy rollouts. Each worker owns one simulation and its cameras."""

from collections import Counter

import numpy as np
import torch

from yam_r2s.simulation.adaptive_env import SCALE, STAGES
from yam_r2s.simulation.adaptive_views import HEIGHT
from yam_r2s.training.adaptive_policy import HIDDEN, Student, finish_gae


@torch.no_grad()
def collect(
    model, exchange, cases, workers, mode="eval", teacher=None, variant="policy", mean_actions=None
):
    """BC executes teacher commands. DAgger relabels states visited by the student."""
    device = model.log_std.device
    model.eval()
    vision = isinstance(model, Student)
    if vision and mode != "eval" and teacher is None:
        raise ValueError("Student training needs a teacher")
    episodes, results = [], []
    for start in range(0, len(cases), workers):
        group = cases[start : start + workers]
        active = list(range(len(group)))
        rows = [[] for _ in group]
        returns = np.zeros(len(group))
        errors = [[] for _ in group]
        trace = [[] for _ in group]
        initial_pose = None
        hidden = np.zeros((len(group), HIDDEN), np.float32)
        obs = exchange(
            active, "reset", [(s, d, vision, mode != "eval" or d == "camera") for s, d in group]
        )
        while active:

            def stack(key, observations=obs):
                return torch.as_tensor(np.stack([o[key] for o in observations]), device=device)

            if vision and mode != "eval":
                labels = teacher.act(stack("state")).tanh().cpu().numpy()
            if vision:
                frames = stack("rgb")
                if variant.startswith("shuffle") and len(obs) > 1:
                    area = (
                        slice(HEIGHT, None) if variant == "shuffle-wrists" else slice(None, HEIGHT)
                    )
                    frames[:, area] = frames[:, area].roll(1, 0)
                mu, pose, _, h = model.act(
                    frames[:, None],
                    stack("proprio")[:, None],
                    torch.as_tensor(hidden[active], device=device),
                )
                mu = mu[:, 0]
                # Track the student's recurrent state during demonstrations as
                # well, even though only teacher commands drive the simulator.
                poses = stack("pose").cpu().numpy() if mode == "bc" else pose[:, 0].cpu().numpy()
                if hasattr(model, "detector") and mode != "bc":
                    # Reference the unobstructed observation throughout the static
                    # pick. The recurrent motion corrections still see live cameras.
                    if initial_pose is None:
                        initial_pose = poses.copy()
                    poses = initial_pose[active]
            else:
                poses = stack("pose").cpu().numpy()
                mu = model.act(stack("state"))
            if mode == "rl":
                dist = model.distribution(mu)
                raw = dist.sample()
                logp = dist.log_prob(raw).sum(1).cpu().numpy()
                values = model.value(stack("critic")).cpu().numpy()
                actions = raw.tanh().cpu().numpy()
                raw = raw.cpu().numpy()
            elif mode == "bc":
                actions = labels
            else:
                actions = mu.tanh().cpu().numpy()
            phases = [
                np.argmax(o["proprio"][30:32]) * len(STAGES)
                + np.argmax(o["proprio"][32 : 32 + len(STAGES)])
                for o in obs
            ]
            if variant == "zero":
                actions = np.zeros_like(actions)
            elif variant == "mean":
                actions = mean_actions[phases]
            steps = exchange(active, "step", list(zip(actions, poses, strict=True)))
            following, states = [], []
            for j, (after, reward, info) in enumerate(steps):
                i = active[j]
                o = obs[j]
                returns[i] += reward
                if mode == "eval":
                    trace[i].append([int(phases[j]), *actions[j].tolist()])
                    if vision:
                        delta = (poses[j] - o["pose"]) * SCALE
                        offset = 2 * (phases[j] // len(STAGES))
                        if phases[j] % len(STAGES) < 2:
                            errors[i].append(np.linalg.norm(delta[offset : offset + 2]) * 1000)
                else:
                    row = dict(reward=reward)
                    if vision:
                        row.update(
                            rgb=o["rgb"],
                            proprio=o["proprio"],
                            pose=o["pose"],
                            aux=o["aux"],
                            hidden=hidden[i].copy(),
                            expert=labels[j],
                        )
                    else:
                        row["state"] = o["state"]
                    if mode == "rl":
                        row.update(critic=o["critic"], raw=raw[j], logp=logp[j], value=values[j])
                    rows[i].append(row)
                if after is not None:
                    following.append(i)
                    states.append(after)
                else:
                    info["reward"] = float(returns[i])
                    if mode == "rl":
                        finish_gae(rows[i])
                    if mode == "eval":
                        info["actions"] = trace[i]
                        if errors[i]:
                            info["approach_error_mm"] = float(np.mean(errors[i]))
                    episodes.append(rows[i])
                    results.append(info)
            if vision:
                hidden[active] = h.cpu().numpy()
            active, obs = following, states
    return episodes, results


def summarize(trials):
    out = dict(
        episodes=len(trials),
        successes=sum(r["success"] for r in trials),
        mean_return=float(np.mean([r["reward"] for r in trials])),
        outcomes=dict(Counter(r["reason"] for r in trials)),
        decisions=sum(r["decisions"] for r in trials),
        both_lifted=float(np.mean([all(r["lifted"]) for r in trials])),
        disturbed=float(np.mean([r["disturbed"] for r in trials])),
        retries=sum(sum(r["retried"]) for r in trials),
        mean_peak_force=float(np.mean([r["peak_force"] for r in trials])),
        domains=dict(Counter(r["domain"] for r in trials)),
    )
    out["success_rate"] = out["successes"] / len(trials)
    errors = [r["approach_error_mm"] for r in trials if "approach_error_mm" in r]
    if errors:
        out["approach_error_mm"] = float(np.mean(errors))
    return out
