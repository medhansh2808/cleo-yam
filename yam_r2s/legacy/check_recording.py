"""Offline perception diagnostic for the December 640x480 bottle captures. No arm I/O."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from yam_r2s.legacy.skill_policy import SkillPolicy
from yam_r2s.legacy.skill_views import anchors, crop_windows, top_crop
from yam_r2s.reconstruction.bottle_fit import read
from yam_r2s.training.checkpoints import load

# Same inferred wrist assignment as the original fit.
FOLDERS = {"top": "top", "left_wrist": "wrist_2", "right_wrist": "wrist_1"}


def recording(folder, layout):
    serials = {}
    wrist_distortion = {}
    for role, name in FOLDERS.items():
        meta, depth, bgr = read(folder, name)
        expected = layout["profiles"][role]
        k = [[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]]
        if list(depth.shape) != expected["shape"] or not np.allclose(
            k, expected["K"], atol=1e-4, rtol=0
        ):
            raise ValueError(f"{folder}: {role} intrinsics differ from training")
        serials[role] = meta["serial"]
        if role == "top":
            if any(meta["coefficients"]):
                raise ValueError("Overhead projection requires rectified pixels")
            top = bgr[:, :, ::-1].copy(), depth
        elif any(meta["coefficients"]):
            wrist_distortion[role] = meta["distortion"]
    if len(set(serials.values())) != 3:
        raise ValueError("Repeated camera serial")
    return top, serials, wrist_distortion


def support(points, xy):
    # Coarse evidence of a tall object near a predicted cap. Cannot verify identity.
    nearby = points[np.linalg.norm(points[:, :2] - xy, axis=1) < 0.055]
    high = int(np.count_nonzero((nearby[:, 2] > 0.20) & (nearby[:, 2] < 0.33)))
    status = (
        "insufficient_depth"
        if len(nearby) < 100
        else ("tall_object" if high >= 100 else "no_tall_object_support")
    )
    return dict(status=status, valid_points=len(nearby), tall_points=high)


@torch.inference_mode()
def inspect(policy, layout, rgb, depth):
    # Static scene probes only. No previous pick, arm poses or actions are synthesized.
    crops = np.stack([top_crop(rgb, window) for window in crop_windows(layout)])
    deltas = policy.localize(torch.from_numpy(crops).permute(0, 3, 1, 2), torch.arange(4)).numpy()
    if not np.isfinite(deltas).all():
        raise ValueError("Non-finite network output")
    t = np.asarray(layout["top_pose"])
    k = np.asarray(layout["profiles"]["top"]["K"])
    v, u = np.nonzero(depth > 0)
    rays = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(k).T
    points = (rays * depth[v, u, None]) @ t[:3, :3].T + t[:3, 3]
    result = {}
    for phase, name in enumerate(("maroon", "carton_first", "orange", "carton_second")):
        delta = deltas[phase]
        xy = anchors(layout)[phase] + delta
        row = dict(
            raw_xy_m=xy.tolist(), distance_from_fitted_layout_mm=float(np.linalg.norm(delta) * 1000)
        )
        if phase % 2 == 0:
            row.update(support(points, xy))
        result[name] = row
    return result


def check(checkpoint, scene, empty):
    saved = load(checkpoint)
    if saved["spec"] != "cleo.skill/v1":
        raise ValueError("Expected three-camera student best.pt")
    layout = saved["config"]["layout"]
    policy = SkillPolicy()
    policy.load_state_dict(saved["model"])
    policy.eval()
    full, ids, distortion = recording(scene, layout)
    background, other_ids, other_distortion = recording(empty, layout)
    if ids != other_ids or distortion != other_distortion:
        raise ValueError("Camera setup changed between recordings")
    present = inspect(policy, layout, *full)
    absent = inspect(policy, layout, *background)
    contrast = all(
        present[name]["status"] == "tall_object"
        and absent[name]["status"] == "no_tall_object_support"
        for name in ("maroon", "orange")
    )
    return dict(
        scope="offline overhead XY only, static scenes, no motion or measured joints",
        round=saved["round"],
        wrist_distortion=distortion,
        depth_contrast_detected=contrast,
        scene=present,
        empty=absent,
        limitations=[
            "XY distances compare to fitted priors, not independent measurements",
            "Position head always predicts XY, even for missing objects",
            "Depth support does not identify a bottle or validate a grasp",
            "Wrist assignment inferred, wrist policy inputs and actions untested",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("empty", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = check(args.checkpoint, args.scene, args.empty)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["depth_contrast_detected"]:
        raise SystemExit("Expected tall-object depth evidence only in the bottle recording")


if __name__ == "__main__":
    main()
