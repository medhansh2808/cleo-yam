"""Independent object shifts in paired static RGB images, without rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from yam_r2s.simulation.pack05_views import Pair, PhotoViews
from yam_r2s.training.checkpoints import load
from yam_r2s.training.pack05 import Detector


class ShiftPair(Pair):
    # Apply displacements only during scene reset. No action replay or qpos edits.
    def _jitter(self, seed, jitter):
        if self.selected is not None:
            self.start[self.selected, 1] += 0.030


@torch.no_grad()
def probe(path):
    saved = load(path)
    model = Detector(saved["layout"])
    model.load_state_dict(saved["model"])
    model.eval()
    task = ShiftPair(saved["layout"])
    images = []
    for row in (None, 1, 2, 4):
        task.selected = row
        task.begin(9, "lab")
        view = PhotoViews(task, False)
        try:
            images.append(view.capture(task, top_only=True))
        finally:
            view.renderer.close()
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255 - 0.5
    pose, p, _ = model(x)
    shifted = ((pose[1:] - pose[:1]) * model.scale * 1000)[:, :6].reshape(3, 3, 2)
    black = torch.full_like(x[:1], -0.5)
    try:
        model(black)
    except ValueError as exc:
        if "flat overhead" not in str(exc):
            raise
    else:
        raise RuntimeError("Blank frame accepted")
    report = dict(
        order=["maroon", "orange", "carton"],
        actual_dy_mm=30,
        predicted_dy_mm=shifted[:, :, 1].tolist(),
        presence=p.tolist(),
        black_frame_rejected=True,
        raw_black_frame_presence=model.raw(black)[1][0].tolist(),
    )
    print(json.dumps(report))
    (path.parent / "probe.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    torch.set_num_threads(2)
    probe(parser.parse_args().detector)
