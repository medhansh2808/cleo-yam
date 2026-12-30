"""Camera-free diagnostics for detector checkpoints on saved overhead captures."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from yam_r2s.training.checkpoints import load
from yam_r2s.training.pack05 import Detector


def aligned_top(image, profile, layout):
    """Only accept 848 RGB when the intrinsics verify an exact centred 640 crop."""
    if image is None or image.shape not in ((480, 640, 3), (480, 848, 3)):
        raise ValueError("Unsupported overhead frame")
    h, w = image.shape[:2]
    if (profile["height"], profile["width"]) != (h, w) or any(profile["coefficients"]):
        raise ValueError("Expected matching rectified overhead profile")
    left = (w - 640) // 2
    k = np.array(
        [[profile["fx"], 0, profile["cx"] - left], [0, profile["fy"], profile["cy"]], [0, 0, 1]]
    )
    if not np.allclose(k, layout["profiles"]["top"]["K"], atol=0.01, rtol=0):
        raise ValueError("Overhead crop intrinsics mismatch")
    return image[:, left : left + 640], k


@torch.inference_mode()
def check(path, folders, out):
    ckpt = load(path)
    layout = ckpt["layout"]
    detector = Detector(layout)
    detector.load_state_dict(ckpt["model"])
    detector.eval()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for folder in folders:
        profile = json.loads((folder / "top/intrinsics.json").read_text())
        image, k = aligned_top(cv2.imread(str(folder / "top/rgb.png")), profile, layout)
        rgb = cv2.cvtColor(
            cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255 - 0.5
        pose, p, _ = detector(x[None])
        xy = (pose[0] * detector.scale + detector.center)[:6].reshape(3, 2).numpy()
        observations = {}
        t = np.asarray(layout["top_pose"])
        for i, name in enumerate(("maroon", "orange", "carton")):
            prob = p[0, i].item()
            entry = {"presence": prob, "xy_m": None}
            if prob >= 0.5:
                entry["xy_m"] = xy[i].tolist()
                if "previous_xy_m" in layout:
                    ref = [*layout["bottle_xy_m"][1:3], layout["bin_xy_m"]][i]
                    entry["delta_from_dec30_layout_mm"] = ((xy[i] - ref) * 1000).tolist()
                uv = k @ t[:3, :3].T @ (np.r_[xy[i], (0.125, 0.125, 0.065)[i]] - t[:3, 3])
                pixel = tuple(np.rint(uv[:2] / uv[2]).astype(int))
                cv2.drawMarker(image, pixel, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            observations[name] = entry
            cv2.putText(
                image,
                f"{name} {prob:.2f}",
                (8, 410 + 22 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
        results[folder.name] = observations
        cv2.imwrite(str(out / (folder.name + ".jpg")), image)
    report = json.dumps(results, indent=2)
    print(report)
    (out / "predictions.json").write_text(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/pack05-photos"))
    args = parser.parse_args()
    check(args.detector, args.folders, args.out)
