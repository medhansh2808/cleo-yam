"""MuJoCo optical rendering and per-view depth, silhouette and image diagnostics."""

from dataclasses import dataclass

import cv2
import mujoco as mj
import numpy as np


@dataclass
class Render:
    rgb: np.ndarray
    depth: np.ndarray
    geom: np.ndarray


def render(env, role):
    m = env.model
    w, h = m.cam_resolution[m.camera(role).id]
    opts = mj.MjvOption()
    opts.geomgroup[3] = 0
    opts.sitegroup[:] = 0
    with mj.Renderer(m, height=int(h), width=int(w)) as renderer:
        renderer.update_scene(env.data, role, scene_option=opts)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.enable_segmentation_rendering()
        ids = renderer.render()[:, :, 0]
    depth[ids < 0] = 0
    return Render(rgb, depth, ids)


def edge_distances(a, b):
    def edges(rgb):
        return cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 50, 120) > 0

    x, y = edges(a), edges(b)
    if not x.any() or not y.any():
        return None

    def distance(src, dst):
        return cv2.distanceTransform((~dst).astype(np.uint8), cv2.DIST_L2, 5)[src].mean()

    return float((distance(x, y) + distance(y, x)) / 2)


def compare(frame, sim, T, table, object_mask, robot_mask):
    """Compare the entire frame and the object region. Missing support is reported separately."""
    a, b = frame.depth, sim.depth
    valid = (a > 0) & (b > 0)
    if not valid.any():
        raise ValueError("No common valid depth pixels")
    diff = (b - a)[valid]
    # Independent measured foreground from height above the fitted tabletop.
    local = np.linalg.inv(table["T"]) @ T
    v, u = np.indices(a.shape)
    rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(frame.K).T
    points = (rays * a[:, :, None]) @ local[:3, :3].T + local[:3, 3]
    half = np.asarray(table["size"]) / 2
    roi = (np.abs(points[:, :, :2]) < half[:2]).all(axis=-1) & (a > 0) & ~robot_mask
    foreground = roi & (points[:, :, 2] > half[2] + 0.012)
    pred = object_mask & (a > 0) & ~robot_mask
    union = foreground | pred
    obj_valid = union & valid
    rgb_diff = np.abs(frame.rgb.astype(float) - sim.rgb)
    metrics = dict(
        valid_depth_pixels=int(valid.sum()),
        input_valid_fraction=float((a > 0).mean()),
        depth_support_iou=float(valid.sum() / ((a > 0) | (b > 0)).sum()),
        depth_mae_m=float(np.abs(diff).mean()),
        depth_rmse_m=float(np.sqrt(np.mean(diff**2))),
        depth_bias_m=float(diff.mean()),
        depth_p95_m=float(np.percentile(abs(diff), 95)),
        rgb_mae_255=float(rgb_diff.mean()),
        edge_chamfer_px=edge_distances(frame.rgb, sim.rgb),
        object_union_pixels=int(union.sum()),
        object_iou=float((foreground & pred).sum() / union.sum()) if union.any() else None,
        object_depth_mae_m=float(np.abs(b - a)[obj_valid].mean()) if obj_valid.any() else None,
    )
    error = np.zeros_like(frame.rgb)
    error[valid, 0] = np.clip((b - a)[valid] * 5000, 0, 255)
    error[valid, 2] = np.clip((a - b)[valid] * 5000, 0, 255)
    error[(a > 0) ^ (b > 0)] = [255, 255, 0]
    overlay = cv2.addWeighted(frame.rgb, 0.5, sim.rgb, 0.5, 0)
    return metrics, np.hstack([frame.rgb, sim.rgb, overlay, error])
