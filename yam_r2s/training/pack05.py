"""Pack05 heatmaps, explicit absence and wrist-guided recurrent corrections."""

import numpy as np
import torch
from torch import nn

from yam_r2s.simulation.adaptive_env import CENTER, PROPRIO, SCALE
from yam_r2s.simulation.adaptive_views import HEIGHT, WIDTH
from yam_r2s.training.adaptive_policy import HIDDEN, Student


class Detector(nn.Module):
    def __init__(self, layout):
        super().__init__()
        layers = []
        c = 3
        for width, stride, dilation in [
            (16, 2, 1),
            (32, 2, 1),
            (48, 1, 1),
            (48, 1, 2),
            (48, 1, 4),
            (48, 1, 4),
            (32, 1, 2),
        ]:
            layers.extend(
                [
                    nn.Conv2d(c, width, 3, stride, dilation, dilation=dilation),
                    nn.GroupNorm(4, width),
                    nn.SiLU(),
                ]
            )
            c = width
        self.net = nn.Sequential(*layers, nn.Conv2d(c, 3, 1))
        # Each heatmap cell projects through the nominal pinhole onto a horizontal
        # plane through the upright bottle body or carton interior.
        y, x = np.mgrid[:60, :80]
        uv = np.stack([8 * x + 3.5, 8 * y + 3.5, np.ones_like(x)], axis=-1).reshape(-1, 3)
        t = np.asarray(layout["top_pose"])
        rays = uv @ np.linalg.inv(layout["profiles"]["top"]["K"]).T @ t[:3, :3].T
        z = np.array([0.125, 0.125, 0.065])[:, None, None]
        grid = t[:2, 3] + rays[:, :2] * (z - t[2, 3]) / rays[:, 2:]
        for name, value in dict(
            grid=grid, center=CENTER, scale=SCALE, yaw=layout["bin_yaw_rad"]
        ).items():
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        self.absent = nn.Parameter(torch.full((3,), 9.0))

    def forward(self, top):
        # Inputs are normalized RGB [-0.5, 0.5]. Refuse blank/stuck frames
        # before the controller can treat an arbitrary heatmap as geometry.
        if not torch.isfinite(top).all() or (top.std(dim=(-2, -1)).amax(1) < 0.015).any():
            raise ValueError("Invalid or flat overhead frame")
        return self.raw(top)

    def raw(self, top):
        """Ungated logits for detector diagnostics only."""
        logits = self.net(top).flatten(2)
        scores = torch.cat((logits, self.absent[None, :, None].expand(len(top), -1, -1)), 2)
        prob = logits.softmax(2)
        xy = (prob[:, :, :, None] * self.grid).sum(2)
        pose = (
            torch.cat((xy.flatten(1), self.yaw.expand(len(top), 1)), 1) - self.center
        ) / self.scale
        return pose, 1 - scores.softmax(2)[:, :, -1], scores

    def loss(self, top, pose, present):
        pred, _, scores = self(top)
        xy = (pose * self.scale + self.center)[:, :6].reshape(-1, 3, 2)
        dist = (self.grid - xy[:, :, None]).square().sum(-1)
        target = (-dist / (2 * 0.009**2)).softmax(2) * present[:, :, None]
        target = torch.cat([target, (~present)[:, :, None]], 2)
        ce = -(scores.log_softmax(-1) * target).sum(-1).mean()
        error = (pred[:, :6] - pose[:, :6]).reshape(-1, 3, 2)
        return ce + 2 * (error.abs() * present[:, :, None]).mean()


class VisualStudent(Student):
    def __init__(self, layout):
        super().__init__()
        del self.pose
        self.detector = Detector(layout)
        self.detector.requires_grad_(False)
        self.offset = nn.Linear(160, 2)
        self.memory = nn.GRU(480 + PROPRIO + 4 + 7 + 3, HIDDEN, batch_first=True)

    def freeze_localization(self):
        self.detector.requires_grad_(False)

    def act(self, rgb, proprio, hidden):
        b, t = proprio.shape[:2]
        frames = rgb.flatten(0, 1).permute(0, 3, 1, 2).float() / 255 - 0.5
        top = frames[:, :, :HEIGHT]
        pose, visible, _ = self.detector(top)
        wrists = torch.cat(frames[:, :, HEIGHT:].split(WIDTH // 2, dim=3))
        left, right = self.wrist(wrists).chunk(2)
        offset = torch.cat((self.offset(left), self.offset(right)), 1)
        features = torch.cat((self.overhead(top), left, right, offset, pose, visible), 1).reshape(
            b, t, -1
        )
        seq, h = self.memory(torch.cat((features, proprio), -1), hidden.unsqueeze(0))
        aux = torch.cat((self.aux(seq), offset.reshape(b, t, 4)), 2)
        return self.motion(seq), pose.reshape(b, t, 7), aux, h[0]
