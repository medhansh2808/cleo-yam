"""Learn object offsets and bounded per-phase motion parameters from RGB and robot state."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from yam_r2s.legacy.skill_views import XY_SCALE, anchors
from yam_r2s.training.ppo import summarize


class SkillPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        # Retain the spatial feature grid for sub-crop localization.
        layers = []
        channels = 3
        for width in (24, 32, 48, 64):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, stride=2, padding=1),
                    nn.GroupNorm(4, width),
                    nn.SiLU(),
                ]
            )
            channels = width
        self.encoder = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * 6 * 6, 128), nn.SiLU())
        self.position = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 4 * 2))
        self.motion = nn.Sequential(nn.Linear(3 * 128 + 18, 128), nn.SiLU(), nn.Linear(128, 4 * 4))
        self.register_buffer("center", torch.zeros(4, 4))
        self.register_buffer("scale", torch.ones(4, 4))

    def localize(self, top, phase):
        """Overhead-only XY head for static recordings without robot telemetry."""
        features = self.encoder(top.float() / 255.0 - 0.5)
        i = torch.arange(len(phase), device=phase.device)
        xy = self.position(features).view(-1, 4, 2)[i, phase]
        return xy.clamp(-1.5, 1.5) * XY_SCALE

    def forward(self, rgb, proprio, phase):
        features = self.encoder(rgb.flatten(0, 1).float() / 255.0 - 0.5).reshape(-1, 3, 128)
        i = torch.arange(len(phase), device=phase.device)
        xy = self.position(features[:, 0]).view(-1, 4, 2)[i, phase]
        context = torch.cat([features.flatten(1), proprio], 1)
        normalized = self.motion(context).view(-1, 4, 4)[i, phase]
        return xy, normalized

    def predict(self, rgb, proprio, phase):
        xy, normalized = self(rgb, proprio, phase)
        action = self.center[phase] + self.scale[phase] * normalized
        return xy.clamp(-1.5, 1.5) * XY_SCALE, action.clamp(-1, 1)


def batch(rows, device):
    return tuple(torch.as_tensor(np.stack(col), device=device) for col in zip(*rows, strict=True))


@torch.inference_mode()
def rollout(exchange, layout, seeds, device, *, policy=None, teacher=None):
    """One batch. Only expert demonstrations use privileged execution.

    With both networks present the student acts and the teacher labels each visited
    decision independently. Test rollouts need no teacher or privileged input to act.
    """
    if policy is None and teacher is None:
        raise ValueError("Need a controller")
    active = list(range(len(seeds)))
    states = exchange(active, "reset", [(seed, 0.012) for seed in seeds])
    samples = [[] for _ in seeds]
    diagnostics = [[] for _ in seeds]
    results = [None] * len(seeds)
    returns = [0.0] * len(seeds)
    nominal = anchors(layout)
    for phase in range(4):
        views = exchange(active, "skill_views", [None] * len(active))
        if teacher is not None:
            dist, _ = teacher(torch.as_tensor(np.stack(states), device=device))
            expert = dist.mean.tanh().cpu().numpy()
            for i, (rgb, q, target), a in zip(active, views, expert, strict=True):
                offset = ((target - nominal[phase]) / XY_SCALE).astype(np.float32)
                samples[i].append((rgb, q, phase, offset, a))
        if policy is None:
            steps = exchange(active, "step", expert)
        else:
            inputs = batch([(rgb, q, phase) for rgb, q, _ in views], device)
            delta, actions = policy.predict(*inputs)
            xy = nominal[phase] + delta.cpu().numpy()
            commands = list(zip(actions.cpu().numpy(), xy, strict=True))
            steps = exchange(active, "student_step", commands)
            for i, (_, _, target), (action, estimate) in zip(active, views, commands, strict=True):
                diagnostics[i].append(
                    dict(
                        xy_m=estimate.tolist(),
                        action=action.tolist(),
                        error_mm=float(np.linalg.norm(target - estimate) * 1000),
                    )
                )
        following, states = [], []
        for i, (state, reward, info) in zip(active, steps, strict=True):
            returns[i] += reward
            if info is None:
                following.append(i)
                states.append(state)
            else:
                results[i] = dict(
                    **info, seed=seeds[i], reward=returns[i], decisions=diagnostics[i]
                )
        active = following
        if not active:
            break
    if active:
        raise RuntimeError("Unfinished packing episode")
    return samples, results


def summary(trials):
    scores = summarize(trials)
    for parity, name in enumerate(("bottle", "carton")):
        errors = [d["error_mm"] for t in trials for d in t["decisions"][parity::2]]
        if errors:
            scores[name + "_mae_mm"] = float(np.mean(errors))
    return scores


def fit(policy, optimizer, data, epochs, batch_size, initialize):
    device = policy.center.device
    if initialize:
        # Only combine the small phase and action columns, on the host.
        phase = torch.cat([shard.tensors[2] for shard in data.datasets])
        actions = torch.cat([shard.tensors[4] for shard in data.datasets])
        for p in range(4):
            a = actions[phase == p]
            policy.center[p] = a.mean(0)
            policy.scale[p] = a.std(0, unbiased=False).clamp(min=0.05)
    batches = DataLoader(
        data, batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda"
    )
    policy.train()
    for epoch in range(epochs):
        losses = torch.zeros(2, device=device)
        for rows in batches:
            rgb, q, phase, xy, actions, weight = (t.to(device, non_blocking=True) for t in rows)
            targets = (actions - policy.center[phase]) / policy.scale[phase]
            # Global exposure per camera. Preserve object identity and relative colors.
            gain = torch.empty(len(phase), 3, 1, 1, 1, device=device).uniform_(0.88, 1.12)
            images = (rgb.float() * gain).clamp(0, 255)
            pred_xy, pred_a = policy(images, q, phase)
            errors = torch.stack(
                [(pred_xy - xy).square().mean(1), (pred_a - targets).square().mean(1)]
            )
            loss = ((4 * errors[0] + errors[1]) * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses += errors.detach().sum(1)
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            pos, act = (losses / len(data)).sqrt().tolist()
            print(
                f"Epoch {epoch + 1}/{epochs} train XY RMSE {pos * XY_SCALE * 1000:.2f} mm "
                f"normalized action RMSE {act:.4f}",
                flush=True,
            )
    policy.eval()
