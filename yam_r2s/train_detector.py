"""Static perception training, with no physics commands or arm interfaces."""

import argparse
from pathlib import Path

import numpy as np
import torch

from yam_r2s.simulation.adaptive_env import SCALE
from yam_r2s.simulation.pack05_views import CaptureObjects, Pair, PhotoViews, station_layout
from yam_r2s.training.checkpoints import load, save
from yam_r2s.training.pack05 import Detector


def examples(layout, n, seed, *, photos=False):
    crops = CaptureObjects(layout) if photos else None
    task = Pair(layout)
    task.pretraining = True
    rows = []
    view = None
    try:
        for i in range(n):
            task.begin(seed + i, "lab")
            if i % 32 == 0:
                if view:
                    view.renderer.close()
                view = PhotoViews(task, True)
            # Render negative examples without altering the physics model.
            model = task.env.model
            groups = model.geom_group.copy()
            flags = np.ones(3, dtype=bool)
            if i % 8 < 3:
                flags[i % 8] = False
            elif i % 8 == 3:
                flags[:] = False
            use_photo = photos and (i // 8) % 3 == 0
            for j, name in enumerate(("maroon", "orange", "carton")):
                if use_photo or not flags[j]:
                    model.geom_group[model.geom_bodyid == model.body(name).id] = 3
            try:
                top = view.capture(task, top_only=True)
            finally:
                model.geom_group[:] = groups
            if use_photo:
                top = crops.paste(top, task, flags)
            rows.append((top, task.observe_policy()["pose"], flags))
    finally:
        if view:
            view.renderer.close()
    return [torch.from_numpy(np.stack(a)) for a in zip(*rows, strict=True)]


def batch(data, indices, device):
    x, y, v = [a[indices].to(device) for a in data]
    return x.permute(0, 3, 1, 2).float() / 255 - 0.5, y, v


@torch.no_grad()
def evaluate(model, data, device):
    errors = []
    scores = []
    for ids in torch.arange(len(data[0])).split(16):
        x, y, v = batch(data, ids, device)
        pose, p, _ = model(x)
        delta = (pose - y) * torch.as_tensor(SCALE, device=device)
        errors.extend(delta[:, :6].reshape(-1, 3, 2).norm(dim=-1)[v].cpu().tolist())
        scores.extend(((p > 0.5) == v).cpu().flatten().tolist())
    return np.percentile(errors, [50, 95]) * 1000, np.mean(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--samples", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--validation", type=int, default=256)
    a = p.parse_args()
    if min(a.samples, a.validation) < 8 or a.epochs < 1:
        p.error("Need at least 8 images and one epoch")
    a.run.mkdir(exist_ok=True, parents=True)
    expert = load(a.teacher)
    if not expert["config"].get("pack04") or expert["config"]["role"] != "teacher":
        raise ValueError("Expected the trained Pack04 teacher")
    layout = station_layout(expert["config"]["layout"])
    path = a.run / "perception.pt"
    if (a.run / "perception.done").exists() and path.exists():
        if load(path)["layout"] != layout:
            raise ValueError("Calibration changed. Use a fresh RUN_DIR.")
        return
    torch.manual_seed(50)
    net = Detector(layout).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    best = float("inf")
    print("Rendering perception training set", a.samples, flush=True)
    train = examples(layout, a.samples, 1 << 90, photos=True)
    val = examples(layout, a.validation, 2 << 90)
    for epoch in range(a.epochs):
        for ids in torch.randperm(a.samples).split(16):
            x, y, v = batch(train, ids, a.device)
            loss = net.loss(x, y, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        (median, p95), accuracy = evaluate(net, val, a.device)
        print(
            f"Detector epoch {epoch + 1} median {median:.2f} mm "
            f"p95 {p95:.2f} mm presence {accuracy:.3f}",
            flush=True,
        )
        score = p95 + 200 * (1 - accuracy)
        if score < best:
            save(
                path,
                dict(
                    layout=layout,
                    model=net.state_dict(),
                    epoch=epoch + 1,
                    p95_mm=float(p95),
                    presence=float(accuracy),
                ),
            )
            best = score
    (a.run / "perception.done").touch()


if __name__ == "__main__":
    main()
