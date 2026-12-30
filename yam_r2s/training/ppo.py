"""Clipped PPO on finite, variable-length episodes of parameterized actions."""

from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from yam_r2s.simulation.domains import EXTRA
from yam_r2s.simulation.packing import N_ACTIONS, N_FEATURES, N_PHASES


def mlp(outputs, conditioned):
    return nn.Sequential(
        nn.Linear(N_FEATURES + (EXTRA if conditioned else 0), 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, outputs),
    )


class Teacher(nn.Module):
    def __init__(self, conditioned=False):
        super().__init__()
        self.actor = mlp(N_PHASES * N_ACTIONS, conditioned)
        self.critic = mlp(N_PHASES, conditioned)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((N_PHASES, N_ACTIONS), -0.65))

    def forward(self, obs):
        phase = obs[:, :N_PHASES]
        mu = (self.actor(obs).reshape(-1, N_PHASES, N_ACTIONS) * phase.unsqueeze(2)).sum(1)
        # Store the latent Normal action. The same invertible tanh maps both policies
        # to bounded skill parameters, so its Jacobian cancels in the PPO ratio.
        scale = torch.exp(phase @ self.log_std.clamp(-3, 0.2))
        return Normal(mu, scale), (self.critic(obs) * phase).sum(1)


def advantages(rewards, values, gamma=0.99, lam=0.95):
    """GAE for one complete episode. Never bootstrap across a reset."""
    out = np.zeros(len(rewards), dtype=np.float32)
    v_next = adv = 0.0
    for t in reversed(range(len(rewards))):
        adv = rewards[t] + gamma * v_next - values[t] + gamma * lam * adv
        out[t] = adv
        v_next = values[t]
    return out


@torch.no_grad()
def collect(model, exchange, count, seeds, jitter, deterministic=False):
    device = next(model.parameters()).device
    episodes = []
    transitions = []
    for start in range(0, len(seeds), count):
        group = seeds[start : start + count]
        active = list(range(len(group)))
        rows = [[] for _ in group]
        states = exchange(active, "reset", [(seed, jitter) for seed in group])
        while active:
            obs = torch.as_tensor(np.stack(states), device=device)
            policy, values = model(obs)
            raw = policy.mean if deterministic else policy.sample()
            logp = policy.log_prob(raw).sum(1).cpu().numpy()
            values = values.cpu().numpy()
            actions = raw.tanh().cpu().numpy()
            raw = raw.cpu().numpy()
            results = exchange(active, "step", actions)
            remaining = []
            following = []
            for j, (i, (state, reward, info)) in enumerate(zip(active, results, strict=True)):
                rows[i].append((states[j], raw[j], logp[j], values[j], reward, actions[j]))
                if info is None:
                    remaining.append(i)
                    following.append(state)
                    continue
                trajectory = rows[i]
                rewards = [r[4] for r in trajectory]
                gae = advantages(rewards, [r[3] for r in trajectory])
                for row, adv in zip(trajectory, gae, strict=True):
                    transitions.append((*row[:3], adv, row[3] + adv))
                episodes.append(
                    dict(
                        **info,
                        seed=group[i],
                        reward=sum(rewards),
                        actions=[r[5].tolist() for r in trajectory],
                    )
                )
            active, states = remaining, following
    batch = [
        torch.as_tensor(np.stack(col), dtype=torch.float32, device=device)
        for col in zip(*transitions, strict=True)
    ]
    return batch, episodes


def summarize(episodes):
    n = len(episodes)
    wins = sum(r["success"] for r in episodes)
    result = dict(
        episodes=n,
        successes=wins,
        success_rate=wins / n,
        mean_return=sum(r["reward"] for r in episodes) / n,
        both_lifted=sum(all(r["lifted"]) for r in episodes) / n,
        control_steps=sum(r["steps"] for r in episodes),
        outcomes=dict(Counter(r["reason"] for r in episodes)),
    )

    if "case" in episodes[0]:
        # Count instances, including when the two target shapes coincide.
        groups = {}
        for row in episodes:
            for i, slot in enumerate(("maroon", "orange")):
                family = row["case"]["bottles"][slot]["family"]
                g = groups.setdefault(family, dict(instances=0, lifted=0, placed=0))
                g["instances"] += 1
                g["lifted"] += int(row["lifted"][i])
                g["placed"] += int(slot in row["placed"])
        result["by_shape"] = groups
    return result


def optimize(model, optimizer, batch, epochs=8):
    obs, actions, old_logp, adv, targets = batch
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    stats = []
    for _ in range(epochs):
        for idx in torch.randperm(len(obs), device=obs.device).split(128):
            policy, v = model(obs[idx])
            diff = policy.log_prob(actions[idx]).sum(1) - old_logp[idx]
            ratio = diff.exp()
            approx_kl = (ratio - 1 - diff).mean()
            if approx_kl.item() > 0.04 and stats:
                break
            surrogate = torch.min(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
            actor = -surrogate.mean()
            critic = (v - targets[idx]).square().mean()
            entropy = policy.entropy().sum(1).mean()
            loss = actor + 0.5 * critic - 0.002 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            stats.append(torch.stack([actor, critic, entropy, approx_kl]).detach())
        else:
            continue
        break
    return dict(
        zip(
            ["actor_loss", "value_mse", "latent_entropy", "approx_kl"],
            torch.stack(stats).mean(0).tolist(),
            strict=True,
        )
    )
