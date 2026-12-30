"""Asymmetric actor-critics. Only the value function receives simulator dynamics."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

from yam_r2s.simulation.adaptive_env import ACTIONS, CONTEXT, OBJECT, PRIVILEGED, PROPRIO
from yam_r2s.simulation.adaptive_views import HEIGHT, WIDTH
from yam_r2s.training.ppo import advantages

WINDOW = 6
HIDDEN = 256


def mlp(inputs, outputs, width=192):
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, outputs),
    )


class Policy(nn.Module):
    def __init__(self, exploration):
        super().__init__()
        self.critic = mlp(PRIVILEGED, 1)
        self.log_std = nn.Parameter(torch.tensor(exploration).log())
        self.motion = nn.Linear(HIDDEN, ACTIONS)
        nn.init.orthogonal_(self.motion.weight, gain=0.01)
        nn.init.zeros_(self.motion.bias)

    def distribution(self, mean):
        return Normal(mean, self.log_std.clamp(-4.0, -0.4).exp())

    def value(self, critic):
        return self.critic(critic).squeeze(-1)


class Teacher(Policy):
    def __init__(self):
        super().__init__([0.24, 0.28, 0.18, 0.18, 0.22, 0.22, 0.42])
        self.object = nn.Sequential(nn.Linear(OBJECT, 64), nn.SiLU(), nn.Linear(64, 64))
        self.attend = nn.MultiheadAttention(64, 4, batch_first=True)
        self.fusion = mlp(PROPRIO + CONTEXT + 4 * 64, HIDDEN)

    def act(self, state):
        objects = self.object(state[:, PROPRIO:-CONTEXT].reshape(-1, 5, OBJECT))
        context, _ = self.attend(objects[:, :1], objects, objects, need_weights=False)
        features = torch.cat(
            (
                state[:, :PROPRIO],
                state[:, -CONTEXT:],
                objects[:, 0],
                objects[:, 1],
                objects[:, 4],
                context[:, 0],
            ),
            dim=1,
        )
        return self.motion(self.fusion(features))


def encoder(grid):
    layers = []
    channels = 3
    for n, w in enumerate((16, 32, 48, 64, 96)):
        layers.extend(
            [
                nn.Conv2d(channels, w, 5 if n == 0 else 3, stride=2, padding=2 if n == 0 else 1),
                nn.GroupNorm(4, w),
                nn.SiLU(),
            ]
        )
        channels = w
    layers.extend(
        [
            nn.Conv2d(channels, 16, 1),
            nn.AdaptiveAvgPool2d(grid),
            nn.Flatten(),
            nn.Linear(16 * grid[0] * grid[1], 160),
            nn.SiLU(),
        ]
    )
    return nn.Sequential(*layers)


class Student(Policy):
    def __init__(self):
        super().__init__([0.07, 0.07, 0.06, 0.06, 0.06, 0.08, 0.12])
        self.overhead = encoder((8, 10))
        self.wrist = encoder((4, 5))
        self.pose = nn.Linear(160, 7)
        self.memory = nn.GRU(3 * 160 + PROPRIO, HIDDEN, batch_first=True)
        self.aux = nn.Linear(HIDDEN, 4)

    def freeze_localization(self):
        # Pose enters the controller deterministically. Keep that part of the
        # behaviour distribution unchanged for likelihood-ratio updates.
        for layer in (self.overhead, self.pose):
            layer.requires_grad_(False)

    def act(self, rgb, proprio, hidden):
        """B x T inputs and a B x H recurrent state. Never consumes labels."""
        b, t = proprio.shape[:2]
        frames = rgb.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0 - 0.5
        top = self.overhead(frames[:, :, :HEIGHT])
        wrists = torch.cat(frames[:, :, HEIGHT:].split(WIDTH // 2, dim=3))
        left, right = self.wrist(wrists).chunk(2)
        visual = torch.cat([top, left, right], 1).reshape(b, t, -1)
        seq, h = self.memory(torch.cat((visual, proprio), -1), hidden.unsqueeze(0))
        return self.motion(seq), self.pose(top).reshape(b, t, 7), self.aux(seq), h[0]


def chunks(episodes, recurrent):
    """Contiguous truncated BPTT windows, never spanning episode boundaries."""
    result = []
    length = WINDOW if recurrent else 1
    for rows in episodes:
        for start in range(0, len(rows), length):
            window = rows[start : start + length]
            item = {}
            if recurrent:
                item["initial"] = window[0]["hidden"]
            item["valid"] = np.arange(length) < len(window)
            for key in window[0]:
                if key not in ("hidden", "reward"):
                    seq = [row[key] for row in window]
                    item[key] = np.stack(seq + [seq[-1]] * (length - len(seq)))
            result.append(item)
    return result


def finish_gae(rows):
    # Discount per policy decision, not per old pick/transfer macro-action.
    values = np.array([row["value"] for row in rows])
    gae = advantages([row["reward"] for row in rows], values, gamma=0.995, lam=0.965)
    for row, adv in zip(rows, gae, strict=True):
        row["advantage"] = adv
        row["return"] = adv + row["value"]


def tensors(samples, device):
    return {
        k: torch.as_tensor(np.stack([s[k] for s in samples]), device=device) for k in samples[0]
    }


def loss_terms(model, data, mode, anchor):
    valid = data["valid"]
    student = isinstance(model, Student)
    stats = {}
    if student:
        pred, pose, aux, _ = model.act(data["rgb"], data["proprio"], data["initial"])
        mu = pred[valid]
        imitation = F.smooth_l1_loss(mu.tanh(), data["expert"][valid], beta=0.08)
        target = data["aux"][valid]
        velocity = F.smooth_l1_loss(aux[valid][:, :3], target[:, :3])
        grasp = F.binary_cross_entropy_with_logits(aux[valid][:, 3], target[:, 3])
        # In metres/radians a unit normalized error would miss the entire workspace.
        delta = pose[valid] - data["pose"][valid]
        position = F.smooth_l1_loss(delta[:, :6], torch.zeros_like(delta[:, :6]), beta=0.025)
        angle = F.smooth_l1_loss(delta[:, 6], torch.zeros_like(delta[:, 6]), beta=0.065)
        stats.update(
            imitation=imitation, position=position, yaw=angle, velocity=velocity, grasp=grasp
        )
        if target.shape[-1] == 8:
            wrist = F.smooth_l1_loss(aux[valid][:, 4:], target[:, 4:], beta=0.05)
            stats["wrist_xy"] = wrist
            if mode != "rl":
                return imitation + 0.3 * wrist + 0.2 * velocity + 0.05 * grasp, stats
        if mode != "rl":
            return 6 * position + angle + imitation + 0.2 * velocity + 0.05 * grasp, stats
    else:
        mu = model.act(data["state"][valid])
    policy = model.distribution(mu)
    diff = policy.log_prob(data["raw"][valid]).sum(-1) - data["logp"][valid]
    ratio = diff.exp()
    adv = data["advantage"][valid]
    actor = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
    value = F.mse_loss(model.value(data["critic"][valid]), data["return"][valid])
    entropy = policy.entropy().sum(-1).mean()
    kl = (ratio - 1 - diff).mean()
    stats.update(actor=actor, value=value, entropy=entropy, kl=kl)
    loss = actor + 0.5 * value - 0.001 * entropy
    if student:
        loss = loss + anchor * imitation + 0.05 * velocity + 0.02 * grasp
    return loss, stats


def optimize(model, optimizer, samples, mode, epochs, batch_size, anchor=0.2):
    if mode == "rl":
        a = np.concatenate([s["advantage"][s["valid"]] for s in samples])
        for sample in samples:
            sample["advantage"] = (sample["advantage"] - a.mean()) / (a.std() + 1e-8)
    history = []
    device = model.log_std.device
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(samples)).split(batch_size):
            data = tensors([samples[i] for i in indices.tolist()], device)
            loss, stats = loss_terms(model, data, mode, anchor)
            if history and "kl" in stats and stats["kl"].item() > 0.04:
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append({k: v.detach() for k, v in stats.items()})
        else:
            continue
        break
    return {k: torch.stack([s[k] for s in history]).mean().item() for k in history[0]}
